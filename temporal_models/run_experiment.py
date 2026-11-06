"""
run_experiment.py -- run the whole grid: models x seeds x conditions, then score and plot.

For each model and seed:
    1. pre-train once (pretrain.pretrain) and save the weights
    2. for each condition: fresh copy of those weights + new optimizer, KSWIN warmed up on summer,
       a new policy, run_stream; save the three logs
    3. matched budget (if on): a periodic run with the triggered run's update count
Then: per-run and summary tables (metrics.summarize), monthly tables, and the figures.

    python temporal_models/run_experiment.py --checkpoint          # Nov 8: lstm, seed 0, 4 conditions
    python temporal_models/run_experiment.py                       # full grid from config_train
    python temporal_models/run_experiment.py --models lstm --seeds 0 1 --tag lstm_2seeds

Output: results/temporal_models/<tag>/
    config.json            every setting in config_train, plus run info (date, git commit, versions)
    weights/               <model>_s<seed>.weights.h5 and <model>_s<seed>_pretrain.json
    logs/                  <model>_s<seed>_<condition>_{daily,updates,alarms}.csv
    per_run.csv, summary.csv, summary_table.md, monthly.csv
    figures/               forecast_vs_actual_<model>_s<seed>.png, monthly_mae_<model>.png,
                           cost_vs_accuracy_<model>.png
"""
import argparse
import datetime as dt
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import keras

import config_train as cfg
import data_io
import drift
import metrics
import models
import plots
import pretrain
import stream


def settings_snapshot():
    """Every UPPER_CASE setting in config_train, JSON-safe."""
    def clean(v):
        if isinstance(v, Path):
            return str(v)
        if isinstance(v, dict):
            return {k: clean(x) for k, x in v.items()}
        if isinstance(v, (list, tuple)):
            return [clean(x) for x in v]
        return v
    return {k: clean(getattr(cfg, k)) for k in dir(cfg) if k.isupper()}


def run_info():
    try:
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=cfg.REPO,
                                capture_output=True, text=True).stdout.strip()
    except OSError:
        commit = ""
    return {"started": dt.datetime.now().isoformat(timespec="seconds"), "git_commit": commit,
            "python": sys.version.split()[0], "keras": keras.__version__, "numpy": np.__version__}


def save_logs(logs, folder, name):
    for part in ("daily", "updates", "alarms"):
        logs[part].to_csv(folder / f"{name}_{part}.csv", index=False)


def load_logs(folder, name):
    return {part: pd.read_csv(folder / f"{name}_{part}.csv") for part in ("daily", "updates", "alarms")}


def finetune_settings(condition):
    """Epochs, learning rate and window for one condition: the defaults, then cfg.FINETUNE_BY_CONDITION."""
    return {"epochs": cfg.FINETUNE_EPOCHS, "lr": cfg.FINETUNE_LR, "window_n": cfg.WINDOW_N,
            **cfg.FINETUNE_BY_CONDITION.get(condition, {})}


def stream_one(ds, weights, model_name, seed, condition, n_updates=None):
    """One condition from the saved weights -> (logs, seconds)."""
    ft = finetune_settings(condition)
    keras.utils.set_random_seed(seed)
    model = models.fresh_copy(weights, model_name, ds["pretrain"]["X"].shape[1:], lr=ft["lr"])
    detector, _ = drift.make_detector(ds, seed)
    policy = drift.make_policy(condition, ds, n_updates=n_updates)
    t0 = time.time()
    logs = stream.run_stream(model, ds, policy, detector, epochs=ft["epochs"], window_n=ft["window_n"])
    return logs, time.time() - t0


def check_runs(by_condition, model_name, seed):
    """The conditions of one model and seed must start equal and see the same alarms."""
    first = {c: logs["daily"]["forecast"].iloc[0] for c, logs in by_condition.items()}
    assert np.ptp(list(first.values())) < 1e-4, \
        f"{model_name} seed {seed}: conditions start from different forecasts {first}"
    if cfg.MONITOR != "error":       # the error monitor depends on the model, so alarms may differ
        alarms = {c: tuple(logs["alarms"]["t"]) for c, logs in by_condition.items()}
        assert len(set(alarms.values())) == 1, f"{model_name} seed {seed}: alarm days differ {alarms}"
    if "static" in by_condition:
        assert by_condition["static"]["updates"].empty, "static fine-tuned"


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", action="store_true", help="the Nov 8 subset in cfg.CHECKPOINT")
    ap.add_argument("--models", nargs="+", choices=list(models.BUILDERS))
    ap.add_argument("--seeds", nargs="+", type=int)
    ap.add_argument("--conditions", nargs="+", choices=cfg.CONDITIONS)
    ap.add_argument("--matched-budget", dest="matched", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--tag", help="output folder name (default: 'checkpoint' or a timestamp)")
    ap.add_argument("--out", type=Path, default=cfg.OUT_DIR)
    ap.add_argument("--reuse-weights", action="store_true", help="load saved pre-trained weights if present")
    a = ap.parse_args(argv)

    base = cfg.CHECKPOINT if a.checkpoint else {"models": cfg.MODELS, "seeds": cfg.SEEDS,
                                                "conditions": cfg.CONDITIONS, "matched_budget": cfg.RUN_MATCHED_BUDGET}
    model_names = a.models or base["models"]
    seeds = a.seeds if a.seeds is not None else base["seeds"]
    conditions = a.conditions or base["conditions"]
    matched = base["matched_budget"] if a.matched is None else a.matched
    matched = matched and "triggered" in conditions
    tag = a.tag or ("checkpoint" if a.checkpoint else dt.datetime.now().strftime("%Y%m%d_%H%M"))

    out = a.out / tag
    (out / "weights").mkdir(parents=True, exist_ok=True)
    (out / "logs").mkdir(exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    grid = {"models": model_names, "seeds": seeds, "conditions": conditions, "matched_budget": matched}
    (out / "config.json").write_text(json.dumps({"grid": grid, "settings": settings_snapshot(),
                                                 "run": run_info()}, indent=2))
    print(f"output: {out}\ngrid: {grid}\n", flush=True)

    ds = data_io.load_dataset()
    pre = data_io.pretrain_set(ds)
    runs = []

    for model_name in model_names:
        for seed in seeds:
            name = f"{model_name}_s{seed}"
            weights = out / "weights" / f"{name}.weights.h5"
            if a.reuse_weights and weights.exists():
                print(f"[{name}] pre-train: reusing {weights.name}", flush=True)
            else:
                t0 = time.time()
                _, info = pretrain.pretrain(models.builder(model_name), pre, seed, weights)
                info_out = {"best_epoch": info["best_epoch"], "seconds": info["seconds"],
                            "search_val_loss": info["search_history"]["val_loss"],
                            "refit_loss": info["refit_history"]["loss"]}
                (out / "weights" / f"{name}_pretrain.json").write_text(json.dumps(info_out, indent=1))
                print(f"[{name}] pre-train: best epoch {info['best_epoch']}, {time.time() - t0:.0f}s", flush=True)

            by_condition = {}
            todo = list(conditions) + (["matched_budget"] if matched else [])
            for condition in todo:
                n = None
                if condition == "matched_budget":
                    n = int(by_condition["triggered"]["updates"]["trained"].sum())
                logs, sec = stream_one(ds, weights, model_name, seed, condition, n_updates=n)
                save_logs(logs, out / "logs", f"{name}_{condition}")
                by_condition[condition] = logs
                runs.append({"model": model_name, "condition": condition, "seed": seed, "logs": logs})
                n_tr = int(logs["updates"]["trained"].sum()) if len(logs["updates"]) else 0
                mae = logs["daily"]["abs_error"].mean()
                print(f"[{name}] {condition:15s} MAE {mae:5.2f}  updates {n_tr:3d}  "
                      f"alarms {len(logs['alarms'])}  {sec:5.1f}s", flush=True)
            check_runs(by_condition, model_name, seed)

            plots.forecast_vs_actual(by_condition, ds, out / "figures" / f"forecast_vs_actual_{name}.png",
                                     title=f"{model_name}, seed {seed}")

    score(runs, ds, out, model_names)
    return out


def score(runs, ds, out, model_names):
    """Tables and summary figures from a list of runs."""
    per_run, summary = metrics.summarize(runs, ds)
    per_run.to_csv(out / "per_run.csv", index=False)
    summary.to_csv(out / "summary.csv", index=False)
    table = metrics.format_summary(summary)
    (out / "summary_table.md").write_text(table.to_markdown(index=False) if _has_tabulate()
                                          else table.to_string(index=False))
    monthly = pd.concat([metrics.monthly_table(r["logs"]["daily"], ds)
                         .assign(model=r["model"], condition=r["condition"], seed=r["seed"]) for r in runs])
    monthly.to_csv(out / "monthly.csv", index=False)
    for m in model_names:
        plots.monthly_mae(runs, ds, out / "figures" / f"monthly_mae_{m}.png", model=m)
        plots.cost_vs_accuracy(summary, out / "figures" / f"cost_vs_accuracy_{m}.png", model=m)
    print("\n" + table.to_string(index=False), flush=True)
    print(f"\nsaved to {out}", flush=True)


def _has_tabulate():
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


if __name__ == "__main__":
    main()
