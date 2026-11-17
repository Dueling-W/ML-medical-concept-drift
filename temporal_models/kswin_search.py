"""
kswin_search.py -- grid search over KSWIN settings, scored on drift detection only (Week 6 Task 2).

KSWIN does not need the model: it only reads the monitor series. So each setting is cheap to
score, and many KSWIN seeds can be run to see how reliably it fires. Stream MAE is never used, so
the forecasting comparison is not tuned on its own test results.

For each setting (monitor, window_size, stat_size, alpha):
    real stream   KSWIN_SEARCH["runs"] KSWIN seeds. Each is warmed up on the summer monitor values
                  (as drift.make_detector does) and then reads the stream; its stream alarm days
                  are kept.
    null streams  the same number of runs on a no-drift stream: the 350 daily counts are shuffled
                  (summer and stream together), the monitor is rebuilt from the shuffled days, and
                  KSWIN runs as above. With no drift, every stream alarm is a false alarm.
    scores        onset_summary on the real runs (early / on time / missed, delay after Dec 1)
                  and null_rates on the null runs; choose applies the selection rule from config.

    python temporal_models/kswin_search.py                      # full grid, all CPU cores
    python temporal_models/kswin_search.py --runs 20 --limit 6  # quick try

Output: results/temporal_models/kswin_search/<tag>/
    config.json   grid, search settings, every config_train setting, run info
    summary.csv   one row per setting, shortest median delay first
    chosen.csv    the settings that pass the selection rule, best first

You write: onset_summary, null_rates, choose.
Given:     daily_series, monitor_series, shuffled, stream_alarms, expand_grid, window_days,
           score_setting, run_search, main.
Tests:     python temporal_models/tests/test_kswin_search.py
"""
import os
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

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




FRESHEST_LAG = 7                         # v2: the count of day t - 7 is the newest complete one on day t


# ----------------------------------------------------------------------------- you write
def onset_summary(alarm_lists, onset_day, window_end):
    """
    One list of stream alarm days per run (real stream) -> dict:
        early_rate         share of runs with any alarm before onset_day (Sep-Nov: a false alarm)
        fire_rate          share of runs with at least one alarm in onset_day..window_end (inclusive)
        miss_rate          share of runs with no alarm in that window (1 - fire_rate)
        median_delay_days  median over the on-time runs of (first alarm in the window - onset_day);
                           NaN if no run fired on time
        n_runs             number of runs

    A run can be both early and on time: in the pipeline, an early alarm starts an episode, and a
    later alarm in the window still starts another one.

    Check by hand (onset 187 = Dec 1, window end 248 = Jan 31):
        [[150, 210], [190], [], [260], [195, 300]]
        early: run 0 (150) -> 0.2; on time: runs 0 (210), 1 (190), 4 (195) -> fire 0.6, miss 0.4
        delays 23, 3, 8 -> median 8.0 (the mean would be 11.3)
        (taking each run's first alarm instead would give fire 0.4 and median 5.5: wrong)
    """

    # each element in alarm_days is a run that is a list of days per run 

    n = len(alarm_lists) # num of runs
    early = 0
    delays = []
    for run in alarm_lists:
        if any(day < onset_day for day in run):
            early += 1

        in_window = [day for day in run if onset_day <= day <= window_end]

        if in_window:
            delays.append(min(in_window) - onset_day) 

    fire_rate = len(delays) / n 
    miss_rate = 1- fire_rate 
    median_delay_days = float(np.median(delays)) if delays else np.nan 

    return {
        "early_rate": early/n,
        "fire_rate": fire_rate, 
        "miss_rate": miss_rate, 
        "median_delay_days": median_delay_days, 
        "n_runs": n
    }
    

def null_rates(alarm_lists):
    """
    One list of stream alarm days per run (no-drift streams) -> dict:
        null_rate            share of runs with at least one alarm
        null_alarms_per_run  mean number of alarms per run

    Check by hand: [[100], [], [120, 130], []] -> null_rate 0.5, null_alarms_per_run 0.75
    """

    n = len(alarm_lists)
    total_alarms, runs = 0, 0
    for run in alarm_lists:
        alarms = len(run)
        if(alarms > 0): runs += 1 # run had at least one alarm 
        total_alarms += alarms

    null_rate = runs/n 
    null_alarms_per_run = total_alarms / n


    return {
        "null_rate": null_rate, 
        "null_alarms_per_run": null_alarms_per_run
    }


def choose(table, max_null_rate, min_fire_rate, max_early_rate):
    """
    Summary table (one row per setting) -> the rows that pass the selection rule, best first:
    null_rate <= max_null_rate and fire_rate >= min_fire_rate (limits inclusive), sorted by
    median_delay_days, then null_rate, then early_rate. Empty table (same columns) if none pass.

    Check by hand (max_null_rate 0.2, min_fire_rate 0.8), rows as
    (name, null_rate, fire_rate, median_delay_days, early_rate):
        (a, 0.10, 0.90, 20, 0.1)   (b, 0.30, 0.95, 10, 0.0)   (c, 0.05, 0.85, 20, 0.0)
        (d, 0.15, 0.70,  5, 0.0)   (e, 0.20, 0.80, 25, 0.2)
        -> b fails null_rate, d fails fire_rate; order c, a (same delay, c has the lower null
           rate), e (0.20 and 0.80 are on the limits, so they pass)

    ADDED 2026-11-17 (monitor_search): a third limit, max_early_rate (required; 1.0 turns it off):
    also require early_rate <= max_early_rate (inclusive).
        same rows, max_early_rate=0.15 -> e fails early_rate (0.2); order c, a
        same rows, max_early_rate=0.2  -> e is on the limit and passes; order c, a, e
    """

    table_filtered = table[(table["null_rate"] <= max_null_rate) & (table["fire_rate"] >= min_fire_rate) & (table["early_rate"] <= max_early_rate)]

    sorted_table = table_filtered.sort_values(
        by=["median_delay_days", "null_rate", "early_rate"],
        ascending=[True, True, True],
        kind="stable",
        na_position="last"  # Keeps NaN median delays at the bottom
    )

    return sorted_table.reset_index(drop=True)  # an empty filter keeps the columns


# ----------------------------------------------------------------------------- given
def daily_series(ds):
    """
    Dataset -> array of complete daily P&I counts for days 0..349, read from X: on origin t, the
    as-of count at lag 7..13 is the final count of day t - lag. The day-t - 7 value equals
    drift.monitor_value(ds, t, "asof", 7).
    """
    pool = ds["pool"]
    L = pool["X"].shape[1]
    out = {}
    for i, t in enumerate(pool["origin"]):
        for lag in range(FRESHEST_LAG, L):
            out[int(t) - lag] = float(data_io.to_counts(pool["X"][i, L - 1 - lag, 0], ds["input_scaler"]))
    days = np.array(sorted(out))
    assert np.array_equal(days, np.arange(days[-1] + 1)), "daily series has gaps"
    return np.array([out[d] for d in days])


def monitor_series(daily, origins, kind):
    """Daily counts, monitor days t -> the value KSWIN reads on each day t."""
    origins = np.asarray(origins)
    if kind == "asof":
        return daily[origins - FRESHEST_LAG]
    if kind == "mean7":
        return np.array([daily[t - FRESHEST_LAG - 6:t - FRESHEST_LAG + 1].mean() for t in origins])
    raise ValueError(f"unknown monitor {kind!r}, expected 'asof' or 'mean7'")


def shuffled(daily, seed):
    """A no-drift copy of the daily counts: same values, random order (summer and stream together)."""
    return np.random.default_rng(10_000 + seed).permutation(daily)


def stream_alarms(values, origins, first_stream, kswin_cfg, seed):
    """
    Monitor values for days `origins` -> list of stream alarm days. Days before first_stream warm
    KSWIN up (their alarms reset its window but are not returned), as in drift.make_detector.
    """
    det = drift.KSWIN(**kswin_cfg, seed=seed)
    return [int(t) for t, v in zip(origins, values) if det.update(v) and t >= first_stream]


def expand_grid(grid):
    """Grid dict -> list of settings, skipping window_size < 2 * stat_size (KSWIN cannot run them)."""
    keys = list(grid)
    settings = [dict(zip(keys, c)) for c in itertools.product(*(grid[k] for k in keys))]
    return [s for s in settings if s["window_size"] >= 2 * s["stat_size"]]


def window_days(ds, months):
    """(first month, last month) -> (first stream day of the first month, last stream day of the last)."""
    days = ds["stream"]["origin"]
    m = ds["slot_month"][days]
    first, last = months
    return int(days[m == first].min()), int(days[m == last].max())


def _context(ds, runs):
    """Everything a worker needs, as plain arrays (cheap to send to other processes)."""
    onset, end = window_days(ds, cfg.KSWIN_SEARCH["onset_window"])
    days = ds["stream"]["origin"]
    return {"daily": daily_series(ds), "origins": ds["pool"]["origin"], "runs": runs,
            "first_stream": int(days[0]), "onset": onset, "end": end,
            "offset_start": int(days[ds["slot_month"][days] == cfg.EXPECTED_OFFSET_MONTH].min())}


def score_setting(setting, ctx):
    """One setting -> one summary row: the setting, onset_summary, null_rates, and two extras."""
    kswin_cfg = {k: setting[k] for k in ("window_size", "stat_size", "alpha")}
    origins = ctx["origins"]
    real_values = monitor_series(ctx["daily"], origins, setting["monitor"])
    real = [stream_alarms(real_values, origins, ctx["first_stream"], kswin_cfg, s)
            for s in range(ctx["runs"])]
    null = [stream_alarms(monitor_series(shuffled(ctx["daily"], s), origins, setting["monitor"]),
                          origins, ctx["first_stream"], kswin_cfg, s)
            for s in range(ctx["runs"])]
    return {**setting,
            **onset_summary(real, ctx["onset"], ctx["end"]),
            **null_rates(null),
            "offset_rate": float(np.mean([any(t >= ctx["offset_start"] for t in a) for a in real])),
            "alarms_per_run": float(np.mean([len(a) for a in real]))}


_CTX = None


def _init_worker(ctx):
    global _CTX
    _CTX = ctx


def _score_in_worker(setting):
    return score_setting(setting, _CTX)


def run_search(settings, ctx, processes=None, log=print):
    """Score every setting (in parallel) -> summary DataFrame, shortest median delay first."""
    processes = processes or os.cpu_count()
    rows, t0 = [], time.time()
    with Pool(processes, initializer=_init_worker, initargs=(ctx,)) as pool:
        for i, row in enumerate(pool.imap_unordered(_score_in_worker, settings)):
            rows.append(row)
            if (i + 1) % max(1, len(settings) // 10) == 0 or i + 1 == len(settings):
                log(f"  {i + 1}/{len(settings)} settings ({time.time() - t0:.0f} s)")
    cols = list(settings[0])
    return (pd.DataFrame(rows).sort_values(["median_delay_days", "null_rate"] + cols, kind="stable")
            .reset_index(drop=True))


def _is_current(table):
    k = cfg.KSWIN
    return ((table["monitor"] == cfg.MONITOR) & (table["window_size"] == k["window_size"])
            & (table["stat_size"] == k["stat_size"]) & np.isclose(table["alpha"], k["alpha"]))


def main(argv=None):
    from run_experiment import run_info, settings_snapshot

    p = argparse.ArgumentParser(description="KSWIN grid search, scored on detection only")
    p.add_argument("--tag", default=dt.datetime.now().strftime("%Y%m%d_%H%M"))
    p.add_argument("--out", type=Path, default=cfg.OUT_DIR / "kswin_search")
    p.add_argument("--runs", type=int, default=cfg.KSWIN_SEARCH["runs"])
    p.add_argument("--limit", type=int, help="score only the first N settings")
    p.add_argument("--processes", type=int, default=None, help="default: all CPU cores")
    a = p.parse_args(argv)

    ds = data_io.load_dataset()
    ctx = _context(ds, a.runs)
    settings = expand_grid(cfg.KSWIN_GRID)[:a.limit]
    out_dir = a.out / a.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rule = {k: cfg.KSWIN_SEARCH[k] for k in ("max_null_rate", "min_fire_rate")}
    rule["max_early_rate"] = cfg.KSWIN_SEARCH.get("max_early_rate", 1.0)    # Week 6 rule had no early limit
    (out_dir / "config.json").write_text(json.dumps({
        "search": {"grid": cfg.KSWIN_GRID, "n_settings": len(settings), "runs": a.runs, **rule,
                   "onset_day": ctx["onset"], "window_end": ctx["end"]},
        "settings": settings_snapshot(), "run": run_info()}, indent=2, default=str))
    print(f"{len(settings)} settings x {a.runs} real + {a.runs} null runs -> {out_dir}")
    print(f"On time = any alarm in the window {ds['slot_date'][ctx['onset']]}..{ds['slot_date'][ctx['end']]}")

    table = run_search(settings, ctx, a.processes)
    table.to_csv(out_dir / "summary.csv", index=False)
    chosen = choose(table, **rule)
    chosen.to_csv(out_dir / "chosen.csv", index=False)

    show = list(settings[0]) + ["fire_rate", "median_delay_days", "early_rate", "null_rate",
                                "offset_rate", "alarms_per_run"]
    fmt = {"float_format": lambda v: f"{v:.3g}", "index": False}
    current = table[_is_current(table)]
    if len(current):
        print("\nCurrent setting (config KSWIN):")
        print(current[show].to_string(**fmt))
    print(f"\n{len(chosen)} of {len(table)} settings pass the rule "
          f"(null rate <= {rule['max_null_rate']}, fire rate >= {rule['min_fire_rate']}). Best 10:")
    print(chosen[show].head(10).to_string(**fmt) if len(chosen) else "  none")
    print(f"\nDelay = days from {ds['slot_date'][ctx['onset']]} to the first on-time alarm. The monitor "
          f"reads day t - {FRESHEST_LAG}, so no alarm can see a rise sooner than {FRESHEST_LAG} days after it.")
    return table, chosen


if __name__ == "__main__":
    main()
