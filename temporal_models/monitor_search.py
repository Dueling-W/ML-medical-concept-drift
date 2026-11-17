"""
monitor_search.py -- drift detection search over several monitored streams and two detectors (Week 7).

Extends kswin_search.py (kept as the Week 6 record): on dataset v4 the P&I rise is gradual, so KSWIN on
the P&I count alone alarms mostly in February. Here each stream in config MONITOR_SEARCH["streams"] gets
its own detector (KSWIN or CUSUM, any setting from the grid), and a combination of up to "max_streams"
streams alarms whenever any of its detectors does. Scored on detection only, never on stream MAE.

    real stream   "runs" runs per setting. KSWIN run r on stream i uses seed r + 1000 * i (P&I alone with
                  seed r matches kswin_search); CUSUM is deterministic, so its runs are identical.
    null streams  "runs" no-drift streams: the days of ALL streams are shuffled with one permutation per
                  run (summer and stream together), so streams stay aligned day by day.
    controls      MONITOR_SEARCH["controls"] (patient temperature) are scored alone and never chosen:
                  a setting that alarms on the control's real stream is suspect.
    scores        onset_summary / null_rates / choose from kswin_search (yours), plus dec_jan_rate (an
                  alarm in Dec 1 - Jan 31, after the rise), median first on-time alarm date, offset_rate
                  (alarm from the expected fall-off month on), alarms per run.

Every (stream, setting) is run once; combinations are unions of those alarm lists, so pairs are cheap.

    python temporal_models/monitor_search.py                    # full search, all CPU cores (~15 min)
    python temporal_models/monitor_search.py --runs 10 --limit 3   # quick try: 3 settings per detector

Output: results/temporal_models/monitor_search/<tag>/
    config.json   search settings, every config_train setting, run info
    summary.csv   one row per stream combination x settings (controls flagged), best first
    chosen.csv    rows passing the rule (controls excluded), best first
    best.csv      best passing row per stream combination (or the best failing one, flagged)

Tests: python temporal_models/tests/test_monitor_search.py
"""
import os
os.environ["TF_ENABLE_ONEDNN_OPTS"] = "0"

import argparse
import datetime as dt
import itertools
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

import config_train as cfg
import data_io
import drift
from kswin_search import choose, null_rates, onset_summary, window_days

SEED_STRIDE = 1000


# ----------------------------------------------------------------------------- inputs
def stream_values(ds, streams=None):
    """
    Dataset -> (origins, {stream: values}): the value each stream's detector reads on each pool day
    (summer, gap and stream origins, in order): X channel `ch` at timestep L-1-lag of origin t, i.e.
    the value of day t - lag as known on day t. Values stay in the dataset's input scale (both
    detectors are unchanged by an affine rescale).
    """
    streams = streams or cfg.MONITOR_STREAMS
    pool, channels = ds["pool"], list(ds["meta"]["channels"])
    L = pool["X"].shape[1]
    out = {}
    for name, (ch, lag) in streams.items():
        if ch not in channels:
            raise ValueError(f"stream {name!r}: channel {ch!r} not in the dataset ({channels})")
        if not 0 <= lag < L:
            raise ValueError(f"stream {name!r}: lag {lag} outside 0..{L - 1}")
        out[name] = pool["X"][:, L - 1 - lag, channels.index(ch)].astype(float)
    origins = np.asarray(pool["origin"], dtype=int)
    assert np.array_equal(origins, np.arange(origins[0], origins[0] + len(origins))), "pool origins not consecutive"
    return origins, out


def null_permutation(n, run):
    """Run index -> the day permutation used for every stream in that null run."""
    return np.random.default_rng(10_000 + run).permutation(n)


# ----------------------------------------------------------------------------- detectors
def detector_settings(grids=None):
    """{"kswin": grid, "cusum": grid} -> list of (kind, params); KSWIN needs window >= 2 * stat."""
    grids = grids or cfg.MONITOR_SEARCH["detectors"]
    out = []
    for kind, grid in grids.items():
        keys = list(grid)
        for combo in itertools.product(*(grid[k] for k in keys)):
            params = dict(zip(keys, combo))
            if kind == "kswin" and params["window_size"] < 2 * params["stat_size"]:
                continue
            out.append((kind, params))
    return out


def setting_label(kind, params):
    if kind == "kswin":
        return f"kswin {params['window_size']}/{params['stat_size']}/{params['alpha']:g}"
    if kind == "cusum":
        return f"cusum k{params['k']:g} h{params['h']:g} r{params['rearm_days']}"
    raise ValueError(kind)


def run_detector(kind, params, values, origins, first_stream, seed):
    """One detector on one series -> its alarm days in the stream. Pre-stream values warm it up."""
    det = drift.DETECTORS[kind](**params, seed=seed)
    warm = origins < first_stream
    det.warm_up(values[warm])
    return [int(t) for t, v in zip(origins[~warm], values[~warm]) if det.update(v)]


def stream_runs(task, ctx):
    """(stream, kind, params) -> {"real": [alarms per run], "null": [alarms per run]}."""
    name, kind, params = task
    i = list(cfg.MONITOR_STREAMS).index(name)
    values, origins, first = ctx["values"][name], ctx["origins"], ctx["first_stream"]
    real, null = [], []
    for r in range(ctx["runs"]):
        if kind == "cusum" and r > 0:
            real.append(real[0])                       # deterministic
        else:
            real.append(run_detector(kind, params, values, origins, first, r + SEED_STRIDE * i))
        perm = null_permutation(len(values), r)
        null.append(run_detector(kind, params, values[perm], origins, first, r + SEED_STRIDE * i))
    return {"real": real, "null": null}


# ----------------------------------------------------------------------------- scoring
def union(*alarm_lists):
    """Alarm lists of the same run from several streams -> one sorted list (a day counts once)."""
    return sorted(set().union(*alarm_lists))


def score(real, null, ctx):
    """Alarm lists per run (real, null) -> the score columns of one row."""
    on = onset_summary(real, ctx["onset"], ctx["end"])
    delay = on["median_delay_days"]
    first_date = (str(ctx["dates"][ctx["onset"] + int(round(delay))])
                  if delay == delay and ctx["onset"] + int(round(delay)) < len(ctx["dates"]) else "")
    lo, hi = ctx["dec_jan"]
    return {**on, "median_first_alarm": first_date,
            "dec_jan_rate": float(np.mean([any(lo <= t <= hi for t in a) for a in real])),
            **null_rates(null),
            "offset_rate": float(np.mean([any(t >= ctx["offset_start"] for t in a) for a in real])),
            "alarms_per_run": float(np.mean([len(a) for a in real]))}


def combinations(streams, n_settings, max_streams):
    """-> list of tuples ((stream, setting index), ...): every stream set up to max_streams, every setting each."""
    out = []
    for size in range(1, max_streams + 1):
        for names in itertools.combinations(streams, size):
            for idx in itertools.product(range(n_settings), repeat=size):
                out.append(tuple(zip(names, idx)))
    return out


_CTX = None


def _init_worker(ctx):
    global _CTX
    _CTX = ctx


def _stream_runs_worker(task):
    return task, stream_runs(task, _CTX)


def _score_worker(combos):
    ctx, rows = _CTX, []
    for combo in combos:
        parts = [ctx["alarms"][(name, j)] for name, j in combo]
        real = [union(*(p["real"][r] for p in parts)) for r in range(ctx["runs"])]
        null = [union(*(p["null"][r] for p in parts)) for r in range(ctx["runs"])]
        row = {"streams": "+".join(name for name, _ in combo)}
        row.update({name: ctx["labels"][j] for name, j in combo})
        rows.append({**row, **score(real, null, ctx)})
    return rows


def context(ds, runs, settings):
    origins, values = stream_values(ds)
    days = ds["stream"]["origin"]
    onset, end = window_days(ds, cfg.MONITOR_SEARCH["onset_window"])
    return {"origins": origins, "values": values, "runs": runs, "first_stream": int(days[0]),
            "onset": onset, "end": end, "dec_jan": window_days(ds, (12, 1)),
            "offset_start": int(days[ds["slot_month"][days] == cfg.EXPECTED_OFFSET_MONTH].min()),
            "dates": np.asarray(ds["slot_date"]), "labels": [setting_label(k, p) for k, p in settings]}


def run_search(ctx, settings, streams, controls, max_streams, processes=None, log=print):
    """Run every (stream, setting), then score every combination -> summary DataFrame, best first."""
    processes = processes or os.cpu_count()
    tasks = [(name, kind, params) for name in list(streams) + list(controls) for kind, params in settings]
    key = {(name, kind, json.dumps(params, sort_keys=True)): (name, j)
           for name in list(streams) + list(controls) for j, (kind, params) in enumerate(settings)}
    t0, ctx["alarms"] = time.time(), {}
    with Pool(processes, initializer=_init_worker, initargs=(ctx,)) as pool:
        for i, (task, res) in enumerate(pool.imap_unordered(_stream_runs_worker, tasks)):
            name, kind, params = task
            ctx["alarms"][key[(name, kind, json.dumps(params, sort_keys=True))]] = res
            if (i + 1) % max(1, len(tasks) // 10) == 0 or i + 1 == len(tasks):
                log(f"  detectors: {i + 1}/{len(tasks)} ({time.time() - t0:.0f} s)")

    combos = combinations(streams, len(settings), max_streams) + combinations(controls, len(settings), 1)
    chunks = [combos[i:i + 500] for i in range(0, len(combos), 500)]
    rows = []
    with Pool(processes, initializer=_init_worker, initargs=(ctx,)) as pool:
        for part in pool.imap(_score_worker, chunks):
            rows.extend(part)
    log(f"  scored {len(combos)} combinations ({time.time() - t0:.0f} s)")
    table = pd.DataFrame(rows)
    for name in list(streams) + list(controls):
        if name not in table:
            table[name] = ""
    table[list(streams) + list(controls)] = table[list(streams) + list(controls)].fillna("")
    table.insert(1, "control", table["streams"].isin(controls))
    return table.sort_values(["control", "median_delay_days", "null_rate", "early_rate"],
                             kind="stable", na_position="last").reset_index(drop=True)


def apply_rule(table, rule):
    """choose() on the non-control rows (controls are never chosen)."""
    return choose(table[~table["control"]], rule["max_null_rate"], rule["min_fire_rate"], rule["max_early_rate"])


def best_per_streams(table, chosen):
    """Best passing row per stream combination; combinations with none passing get their best row, flagged."""
    out = []
    for streams, g in table[~table["control"]].groupby("streams", sort=False):
        c = chosen[chosen["streams"] == streams]
        out.append((c.iloc[0] if len(c) else g.iloc[0]).to_dict() | {"passes": bool(len(c))})
    return pd.DataFrame(out)


def main(argv=None):
    from run_experiment import run_info, settings_snapshot

    S = cfg.MONITOR_SEARCH
    p = argparse.ArgumentParser(description="Multi-stream KSWIN / CUSUM search, scored on detection only")
    p.add_argument("--tag", default=dt.datetime.now().strftime("%Y%m%d_%H%M"))
    p.add_argument("--out", type=Path, default=cfg.OUT_DIR / "monitor_search")
    p.add_argument("--runs", type=int, default=S["runs"])
    p.add_argument("--limit", type=int, help="first N settings of each detector (quick try)")
    p.add_argument("--processes", type=int, default=None)
    a = p.parse_args(argv)

    ds = data_io.load_dataset()
    settings = detector_settings()
    if a.limit:
        settings = [s for kind in S["detectors"] for s in [x for x in settings if x[0] == kind][:a.limit]]
    ctx = context(ds, a.runs, settings)
    rule = {k: S[k] for k in ("max_null_rate", "min_fire_rate", "max_early_rate")}
    out_dir = a.out / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({
        "search": {**S, "n_settings": len(settings), "runs": a.runs, "dataset": str(cfg.DATASET_DIR),
                   "onset_day": ctx["onset"], "window_end": ctx["end"], "streams_def": cfg.MONITOR_STREAMS},
        "settings": settings_snapshot(), "run": run_info()}, indent=2, default=str))
    n_det = (len(S["streams"]) + len(S["controls"])) * len(settings)
    print(f"{cfg.DATASET_DIR}: {len(settings)} settings x {len(S['streams'])} streams (+{len(S['controls'])} control), "
          f"{a.runs} real + {a.runs} null runs each ({n_det} detector runs) -> {out_dir}")
    print(f"On time = an alarm in {ctx['dates'][ctx['onset']]}..{ctx['dates'][ctx['end']]}; "
          f"early = any alarm before {ctx['dates'][ctx['onset']]}")

    table = run_search(ctx, settings, S["streams"], S["controls"], S["max_streams"], a.processes)
    table.to_csv(out_dir / "summary.csv", index=False)
    chosen = apply_rule(table, rule)
    chosen.to_csv(out_dir / "chosen.csv", index=False)
    best = best_per_streams(table, chosen)
    best.to_csv(out_dir / "best.csv", index=False)

    show = ["streams"] + list(S["streams"]) + ["fire_rate", "median_first_alarm", "dec_jan_rate", "early_rate",
                                               "null_rate", "offset_rate", "alarms_per_run"]
    fmt = {"float_format": lambda v: f"{v:.3g}", "index": False}
    print(f"\n{len(chosen)} of {int((~table['control']).sum())} combinations pass (null <= {rule['max_null_rate']}, "
          f"fire >= {rule['min_fire_rate']}, early <= {rule['max_early_rate']}). Best per stream set:")
    print(best[show + ["passes"]].to_string(**fmt))
    ctrl = table[table["control"]]
    print(f"\nControl ({', '.join(S['controls'])}): share of settings with no real-stream alarm "
          f"{(ctrl['alarms_per_run'] == 0).mean():.2f}")
    return table, chosen


if __name__ == "__main__":
    main()
