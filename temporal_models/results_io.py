"""
results_io.py -- write one run's results as a few aggregated files, read them back, and convert
runs saved in the old layout (one CSV per model x seed x condition x log).

Layout of results/temporal_models/<tag>/ (written by run_experiment through write_run):
    config.json      grid, every config_train setting, run info            (run_experiment)
    results.csv      one row per model x condition x seed: every metric from metrics.score_run
                     (MAE per window and per day, Dec-Feb MAE and accuracy, updates, alarms, delays)
                     plus the pre-training epoch count
    summary.md       mean +- SD over seeds per model x condition; triggered - matched budget paired
                     by seed; KSWIN alarm dates per seed
    monthly.csv      per model x condition x month: MAE, MAE per day and accuracy, mean and SD over seeds
    events.csv       every alarm and every update: model, seed, condition, t, date, kind, details
    daily.csv.gz     every daily log in one file (model, seed, condition + run_stream's columns);
                     with events.csv it rebuilds the per-run logs (read_run)
    figures/forecast.png, figures/monthly_mae.png, figures/updates.png

Pre-trained weights are written only with run_experiment --save-weights, to weights/ (git-ignored).

    python temporal_models/results_io.py --convert results/temporal_models/<tag> [...]   # old -> new
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import config_train as cfg
import data_io
import metrics
import plots

CONDITION_ORDER = ["static", "monthly", "constant", "triggered", "matched_budget"]
SUMMARY_METRICS = ("mae_per_day", "mae_dec_feb_per_day", "acc", "acc_dec_feb", "n_updates")
FILES = ["results.csv", "summary.md", "monthly.csv", "events.csv", "daily.csv.gz",
         "figures/forecast.png", "figures/monthly_mae.png", "figures/updates.png"]


# ----------------------------------------------------------------------------- write
def _events(runs):
    rows = []
    for r in runs:
        key = {"model": r["model"], "seed": r["seed"], "condition": r["condition"]}
        al, up = r["logs"].get("alarms"), r["logs"].get("updates")
        if al is not None and len(al):
            rows.append(al.assign(**key, kind="alarm"))
        if up is not None and len(up):
            rows.append(up.assign(**key, kind="update"))
    cols = ["model", "seed", "condition", "t", "kind"]
    if not rows:
        return pd.DataFrame(columns=cols)
    e = pd.concat(rows, ignore_index=True)
    return e[cols + [c for c in e.columns if c not in cols]]


def _daily(runs):
    return pd.concat([r["logs"]["daily"].assign(model=r["model"], seed=r["seed"], condition=r["condition"])
                      for r in runs], ignore_index=True)


def _monthly(runs, ds):
    days = ds["target"]["last"] - ds["target"]["first"] + 1
    m = pd.concat([metrics.monthly_table(r["logs"]["daily"], ds)
                   .assign(model=r["model"], condition=r["condition"], seed=r["seed"]) for r in runs])
    m["mae_per_day"] = m["mae"] / days
    g = m.groupby(["model", "condition", "month"], sort=False)
    out = g[["mae", "mae_per_day", "acc", "mean_actual"]].agg(["mean", "std"])
    out.columns = [f"{a}_{'sd' if b == 'std' else b}" for a, b in out.columns]
    out.insert(0, "n_seeds", g.size())
    return out.reset_index().drop(columns="mean_actual_sd")


def _order(df):
    """Rows in model order as run, conditions in the fixed order."""
    models = list(dict.fromkeys(df["model"]))
    return df.assign(_m=df["model"].map(models.index), _c=df["condition"].map(CONDITION_ORDER.index)) \
             .sort_values(["_m", "_c"], kind="stable").drop(columns=["_m", "_c"])


def _md_table(df):
    head = "| " + " | ".join(df.columns) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "".join("| " + " | ".join(str(v) for v in row) + " |\n" for row in df.itertuples(index=False))


def _detector_text(settings):
    kind = settings.get("DETECTOR", "kswin")           # runs before Week 7 had no DETECTOR: KSWIN
    return f"detector {kind} {settings.get('CUSUM') if kind == 'cusum' else settings.get('KSWIN')}"


def _summary_md(results, events, ds, settings=None, tag=""):
    lines = [f"# Run {tag}".rstrip(), ""]
    if settings:
        mdl = settings.get("MODEL", {})
        # Older saved config snapshots omitted DATASET_VERSION and used the original v2 dataset.
        lines += [f"Target `{ds['target']['name']}` (days t+{ds['target']['first']}..t+{ds['target']['last']}), "
                  f"dataset {settings.get('DATASET_VERSION', 'v2')}; {mdl.get('units')} units, dropout "
                  f"{mdl.get('dropout')}; {_detector_text(settings)}; window {settings.get('WINDOW_N')}, "
                  f"{settings.get('FINETUNE_EPOCHS')} epochs at LR {settings.get('FINETUNE_LR')}; "
                  f"episode {settings.get('EPISODE')}.", ""]
    n_seeds = results.groupby(["model", "condition"]).size().max()
    lines += [f"## Mean ± SD over {n_seeds} seeds", "",
              "MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).", ""]
    g = results.groupby(["model", "condition"], sort=False)
    tab = []
    for (m, c), d in g:
        row = {"model": m, "condition": c}
        for k in SUMMARY_METRICS:
            p = 0 if k.startswith("n_") else (1 if k.startswith("acc") else 2)
            sd = d[k].std()
            row[k] = f"{d[k].mean():.{p}f}" + ("" if np.isnan(sd) else f" ± {sd:.{p}f}")
        tab.append(row)
    lines += [_md_table(_order(pd.DataFrame(tab))), ""]

    conds = set(results["condition"])
    if {"triggered", "matched_budget"} <= conds:
        p = results.pivot_table(index=["model", "seed"], columns="condition", values="mae_per_day")
        diff = (p["triggered"] - p["matched_budget"]).groupby(level=0, sort=False)
        rows = [{"model": m, "mean": f"{d.mean():+.2f}", "SD": f"{d.std():.2f}" if len(d) > 1 else "",
                 "seeds where triggered wins": f"{int((d < 0).sum())} of {len(d)}"} for m, d in diff]
        lines += ["## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)", "",
                  _md_table(pd.DataFrame(rows)), ""]

    al = events[(events["kind"] == "alarm") & (events["condition"] == "triggered")]
    if len(al):
        dates = ds["slot_date"]
        rows = pd.DataFrame([{"model": m, "seed": s, "alarms": ", ".join(dates[int(t)] for t in sorted(d["t"]))}
                             for (m, s), d in al.groupby(["model", "seed"], sort=False)])
        if rows.groupby("seed")["alarms"].nunique().max() == 1:     # same monitor for every model
            rows = rows.drop_duplicates("seed").assign(model="all models")
        lines += ["## Drift alarms (triggered run; MM-DD)", "", _md_table(rows[["seed", "model", "alarms"]]), ""]
    return "\n".join(lines)


def write_run(out, runs, ds, pretrain_info=None, settings=None, quiet=False):
    """
    runs = list of {"model", "condition", "seed", "logs"} (logs as from stream.run_stream),
    pretrain_info = {(model, seed): {"best_epoch": ...}} -> the files listed in the module docstring.
    Returns the results table.
    """
    out = Path(out)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    per_run, _ = metrics.summarize(runs, ds)
    if pretrain_info:
        per_run["pretrain_epochs"] = [pretrain_info.get((m, s), {}).get("best_epoch", np.nan)
                                      for m, s in zip(per_run["model"], per_run["seed"])]
    per_run = _order(per_run)
    per_run.to_csv(out / "results.csv", index=False)

    events = _events(runs)
    if len(events):
        events.insert(4, "date", ds["slot_date"][events["t"].to_numpy(int)])
    events.to_csv(out / "events.csv", index=False)
    daily = _daily(runs)
    daily.to_csv(out / "daily.csv.gz", index=False, compression="gzip")
    monthly = _monthly(runs, ds)
    monthly.to_csv(out / "monthly.csv", index=False)
    (out / "summary.md").write_text(_summary_md(per_run, events, ds, settings, out.name))

    plots.forecast_grid(daily, ds, out / "figures" / "forecast.png")
    plots.monthly_mae_grid(monthly, out / "figures" / "monthly_mae.png")
    plots.update_timeline(events, daily, ds, out / "figures" / "updates.png")
    if not quiet:
        print((out / "summary.md").read_text(), flush=True)
        print(f"saved to {out}", flush=True)
    return per_run


# ----------------------------------------------------------------------------- read
def read_run(out):
    """A run folder in the new layout -> list of {"model", "condition", "seed", "logs"}."""
    out = Path(out)
    daily = pd.read_csv(out / "daily.csv.gz")
    events = pd.read_csv(out / "events.csv")
    runs = []
    for (m, s, c), d in daily.groupby(["model", "seed", "condition"], sort=False):
        e = events[(events["model"] == m) & (events["seed"] == s) & (events["condition"] == c)]
        logs = {"daily": d.drop(columns=["model", "seed", "condition"]).reset_index(drop=True)}
        for kind, part in (("alarm", "alarms"), ("update", "updates")):
            x = e[e["kind"] == kind].drop(columns=["model", "seed", "condition", "kind", "date"])
            logs[part] = x.dropna(axis=1, how="all").reset_index(drop=True)
        if len(logs["updates"]) == 0:
            logs["updates"] = pd.DataFrame(columns=["t", "trained", "seconds"])
        if len(logs["alarms"]) == 0:
            logs["alarms"] = pd.DataFrame(columns=["t"])
        runs.append({"model": m, "condition": c, "seed": int(s), "logs": logs})
    return runs


# ----------------------------------------------------------------------------- convert old runs
OLD_FILES = ["per_run.csv", "summary.csv", "summary_table.md", "monthly.csv"]


def _old_runs(folder, grid):
    conds = list(grid["conditions"]) + (["matched_budget"] if grid.get("matched_budget") else [])
    runs = []
    for m in grid["models"]:
        for s in grid["seeds"]:
            for c in conds:
                name = f"{m}_s{s}_{c}"
                if not (folder / "logs" / f"{name}_daily.csv").exists():
                    continue
                logs = {p: pd.read_csv(folder / "logs" / f"{name}_{p}.csv") for p in ("daily", "updates", "alarms")}
                runs.append({"model": m, "condition": c, "seed": s, "logs": logs})
    return runs


def convert_old_run(folder, archive=None):
    """
    Old layout -> new layout, in place. Re-scores every run from its logs on the dataset named in
    its config.json and checks that MAE, RMSE, update and alarm counts equal the old per_run.csv
    before anything is deleted. Weights move to `archive` (git-ignored) instead of being deleted.
    Returns (n_runs, max MAE difference).
    """
    folder = Path(folder)
    conf = json.loads((folder / "config.json").read_text())
    ds = data_io.load_dataset(Path(conf["settings"]["DATASET_DIR"]))
    runs = _old_runs(folder, conf["grid"])
    assert runs, f"{folder}: no logs found"
    per_run = write_run(folder, runs, ds, settings=conf["settings"], quiet=True)

    old = pd.read_csv(folder / "per_run.csv").set_index(["model", "condition", "seed"])
    new = per_run.set_index(["model", "condition", "seed"]).loc[old.index]
    worst = 0.0
    for k in ("mae", "rmse", "n_updates", "n_alarms"):
        if k in old:
            diff = np.nanmax(np.abs(new[k].to_numpy(float) - old[k].to_numpy(float)))
            assert diff < 1e-6, f"{folder.name}: {k} differs from the old per_run.csv by {diff}"
            worst = max(worst, diff if k == "mae" else worst)
    assert len(new) == len(old) == len(runs), f"{folder.name}: {len(runs)} runs, old table {len(old)}"
    # the daily file must rebuild every log exactly
    back = {(r["model"], r["condition"], r["seed"]): r["logs"]["daily"] for r in read_run(folder)}
    for r in runs:
        a, b = r["logs"]["daily"], back[(r["model"], r["condition"], r["seed"])]
        assert np.allclose(a["forecast"], b["forecast"]) and (a["t"].to_numpy() == b["t"].to_numpy()).all(), \
            f"{folder.name}: daily.csv.gz does not rebuild {r['model']} s{r['seed']} {r['condition']}"

    # weights: keep the pre-training epochs in results.csv, move the files out of the run
    wdir = folder / "weights"
    if wdir.exists():
        info = {}
        for j in wdir.glob("*_pretrain.json"):
            m, s = j.name[: -len("_pretrain.json")].rsplit("_s", 1)
            info[(m, int(s))] = json.loads(j.read_text())
        if info:
            per_run["pretrain_epochs"] = [info.get((m, s), {}).get("best_epoch", np.nan)
                                          for m, s in zip(per_run["model"], per_run["seed"])]
            per_run.to_csv(folder / "results.csv", index=False)
        if archive is not None:
            dest = Path(archive) / folder.name
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(wdir), str(dest))
    # old files go last, after every check passed
    shutil.rmtree(folder / "logs")
    for f in (folder / "figures").glob("*.png"):
        if f"figures/{f.name}" not in FILES:
            f.unlink()
    for f in OLD_FILES:
        if f != "monthly.csv":                    # monthly.csv was rewritten in the new format
            (folder / f).unlink(missing_ok=True)
    return len(runs), worst


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="convert old-layout runs to the aggregated layout")
    ap.add_argument("--convert", nargs="+", type=Path, required=True, help="run folders in the old layout")
    ap.add_argument("--archive", type=Path, default=cfg.OUT_DIR / "_weights_archive",
                    help="where old weights are moved (git-ignored)")
    a = ap.parse_args()
    for f in a.convert:
        if not (f / "logs").exists():
            print(f"skip {f}: no logs/ (already converted?)")
            continue
        n, worst = convert_old_run(f, a.archive)
        print(f"converted {f.name}: {n} runs re-scored, MAE identical to per_run.csv (max diff {worst:.1e})",
              flush=True)
    sys.exit(0)
