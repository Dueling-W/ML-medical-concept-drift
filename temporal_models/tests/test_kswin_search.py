"""
Tests for kswin_search.py: hand values for onset_summary, null_rates and choose; the given helpers
checked against the pipeline's own detector on the real data; and two sabotage streams (a planted
step must be found, a no-drift Poisson stream must stay mostly quiet).

    python temporal_models/tests/test_kswin_search.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import data_io  # noqa: E402
import drift  # noqa: E402

CURRENT = {"monitor": "asof", "window_size": 60, "stat_size": 14, "alpha": 0.005}


def pipeline_alarms(ds, seed, kswin_cfg):
    """Stream alarm days for the KSWIN path, independent of the active detector setting."""
    det, _ = drift.make_detector(ds, seed, mode="asof", lag=7, kind="kswin", kswin_cfg=kswin_cfg)
    return [int(t) for t in ds["stream"]["origin"] if det.update(drift.monitor_value(ds, t, "asof", 7))]


def run_tests(mod, ds):
    """Runs every test against `mod` (kswin_search, or a reference copy). Returns # failed."""
    results = {"PASS": 0, "FAIL": 0, "TODO": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except NotImplementedError:
            status, msg = "TODO", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    def close(got, want, what, tol=1e-9):
        assert abs(got - want) <= tol, f"{what}: got {got}, expected {want}"

    daily = mod.daily_series(ds)
    origins = ds["pool"]["origin"]
    first_stream = int(ds["stream"]["origin"][0])

    # ------------------------------------------------------------------ onset_summary
    def t_onset_hand():
        s = mod.onset_summary([[150, 210], [190], [], [260], [195, 300]], 187, 248)
        close(s["early_rate"], 0.2, "early_rate (run 0 alarms on day 150)")
        close(s["fire_rate"], 0.6, "fire_rate (runs 0, 1, 4 alarm in 187..248; use any alarm in the window, not the first)")
        close(s["miss_rate"], 0.4, "miss_rate")
        close(s["median_delay_days"], 8.0, "median_delay_days (delays 23, 3, 8: the median, not the mean 11.3)")
        assert s["n_runs"] == 5, f"n_runs {s['n_runs']}"

    def t_onset_edges():
        s = mod.onset_summary([[187], [248], [186], [249]], 187, 248)
        close(s["fire_rate"], 0.5, "fire_rate (187 and 248 are inside the window, 186 and 249 are not)")
        close(s["early_rate"], 0.25, "early_rate (only 186)")
        close(s["median_delay_days"], 30.5, "median_delay_days (delays 0 and 61)")
        e = mod.onset_summary([[], [], [300]], 187, 248)
        assert np.isnan(e["median_delay_days"]), f"no on-time run: median_delay_days {e['median_delay_days']}, expected NaN"
        close(e["fire_rate"], 0.0, "fire_rate with no on-time run")
        close(e["miss_rate"], 1.0, "miss_rate with no on-time run")
        assert all(isinstance(e[k], float) for k in ("early_rate", "fire_rate", "miss_rate", "median_delay_days")), \
            "rates should be plain floats"

    # ------------------------------------------------------------------ null_rates
    def t_null_hand():
        r = mod.null_rates([[100], [], [120, 130], []])
        close(r["null_rate"], 0.5, "null_rate")
        close(r["null_alarms_per_run"], 0.75, "null_alarms_per_run")
        q = mod.null_rates([[], []])
        close(q["null_rate"], 0.0, "null_rate with no alarms")
        close(q["null_alarms_per_run"], 0.0, "null_alarms_per_run with no alarms")

    # ------------------------------------------------------------------ choose
    rows = pd.DataFrame([("a", 0.10, 0.90, 20, 0.1), ("b", 0.30, 0.95, 10, 0.0), ("c", 0.05, 0.85, 20, 0.0),
                         ("d", 0.15, 0.70, 5, 0.0), ("e", 0.20, 0.80, 25, 0.2)],
                        columns=["name", "null_rate", "fire_rate", "median_delay_days", "early_rate"])

    def t_choose_hand():
        c = mod.choose(rows, 0.2, 0.8, 1.0)              # early limit off
        assert list(c["name"]) == ["c", "a", "e"], f"order {list(c['name'])}, expected ['c', 'a', 'e']"
        assert list(c.index) == [0, 1, 2], f"index {list(c.index)}: reset it"
        assert list(rows["name"]) == list("abcde"), "choose changed the input table"

    def t_choose_none():
        c = mod.choose(rows, 0.01, 0.99, 1.0)
        assert len(c) == 0 and list(c.columns) == list(rows.columns), \
            f"no row passes: expected an empty table with the same columns, got {len(c)} rows"

    def t_choose_early():
        c = mod.choose(rows, 0.2, 0.8, max_early_rate=0.15)
        assert list(c["name"]) == ["c", "a"], f"order {list(c['name'])}, expected ['c', 'a'] (e has early 0.2)"
        c = mod.choose(rows, 0.2, 0.8, max_early_rate=0.2)
        assert list(c["name"]) == ["c", "a", "e"], f"order {list(c['name'])}: 0.2 is on the limit and passes"
        c = mod.choose(rows, 0.2, 0.8, 0.0)
        assert list(c["name"]) == ["c"], f"order {list(c['name'])}: with early 0.0 only rows with early 0 pass"

    # ------------------------------------------------------------------ given helpers, real data
    def t_daily_matches_monitor():
        assert len(daily) == 350, f"{len(daily)} days, expected 350 (days 0..349)"
        want = np.array([drift.monitor_value(ds, t, "asof", 7) for t in origins])
        assert np.allclose(mod.monitor_series(daily, origins, "asof"), want), "asof monitor != drift.monitor_value"
        m7 = mod.monitor_series(daily, origins, "mean7")
        i = int(np.where(origins == 89)[0][0])
        close(m7[i], daily[76:83].mean(), "mean7 on day 89 (days 76..82)", tol=1e-9)

    def t_alarms_match_pipeline():
        values = mod.monitor_series(daily, origins, "asof")
        kcfg = {k: CURRENT[k] for k in ("window_size", "stat_size", "alpha")}
        for seed in range(5):
            got = mod.stream_alarms(values, origins, first_stream, kcfg, seed)
            want = pipeline_alarms(ds, seed, kcfg)
            assert got == want, f"seed {seed}: {got}, pipeline {want}"
        assert mod.stream_alarms(values, origins, first_stream, kcfg, 0) == [216, 302], "seed 0 hand value"
        assert mod.stream_alarms(values, origins, first_stream, kcfg, 2) == [], "seed 2 never fires (Week 5)"

    def t_shuffled():
        a, b = mod.shuffled(daily, 3), mod.shuffled(daily, 3)
        assert np.array_equal(a, b), "same seed should give the same shuffle"
        assert np.array_equal(np.sort(a), np.sort(daily)), "a shuffle must keep the same values"
        assert not np.array_equal(a, daily) and not np.array_equal(a, mod.shuffled(daily, 4)), "shuffles should differ"

    def t_grid_and_window():
        g = mod.expand_grid(cfg.KSWIN_GRID)
        assert len(g) == 120, f"{len(g)} settings, expected 120"
        assert all(s["window_size"] >= 2 * s["stat_size"] for s in g), "an invalid setting slipped through"
        assert mod.window_days(ds, (12, 1)) == (187, 248), f"Dec-Jan window {mod.window_days(ds, (12, 1))}"

    def t_warmup_alarms_dropped():
        # a step inside the summer warm-up makes KSWIN alarm there; only stream alarms may be returned
        values = np.where(origins < 50, 20.0, 35.0) + np.random.default_rng(0).normal(0, 1, len(origins))
        kcfg = {"window_size": 30, "stat_size": 7, "alpha": 0.01}
        det = drift.KSWIN(**kcfg, seed=0)
        raw = [int(t) for t, v in zip(origins, values) if det.update(v)]
        assert any(t < first_stream for t in raw), "test setup: expected an alarm during the warm-up"
        got = mod.stream_alarms(values, origins, first_stream, kcfg, 0)
        assert got == [t for t in raw if t >= first_stream], f"got {got}; warm-up alarms must be left out"

    # ------------------------------------------------------------------ sabotage streams (need your functions)
    def ctx_with(daily_override, runs=20):
        ctx = mod._context(ds, runs)
        ctx["daily"] = daily_override
        return ctx

    def t_planted_step():
        rng = np.random.default_rng(0)
        step = rng.poisson(np.where(np.arange(350) < 200, 22.0, 34.0)).astype(float)  # rise on day 200
        row = mod.score_setting(CURRENT, ctx_with(step))
        assert row["fire_rate"] >= 0.9, f"a +12 step on day 200 is found by only {row['fire_rate']:.0%} of runs"
        assert row["early_rate"] <= 0.2, f"early_rate {row['early_rate']:.0%} before the step"
        assert 7 <= row["median_delay_days"] + 187 - 200 <= 35, \
            f"first alarm {row['median_delay_days'] + 187 - 200:.0f} days after the step (monitor lag 7 + test window)"

    def t_no_drift_quiet():
        # The current setting gives a stationary stream at least one false alarm somewhere in Sep-May
        # in about a third of runs, but rarely in the 2-month Dec-Jan window.
        flat = np.random.default_rng(1).poisson(22.0, 350).astype(float)
        row = mod.score_setting(CURRENT, ctx_with(flat))
        assert row["fire_rate"] <= 0.2, f"a stationary stream alarms in Dec-Jan in {row['fire_rate']:.0%} of runs"
        # The null runs must use shuffled days: shuffling removes the step, so they alarm far less
        step = np.random.default_rng(0).poisson(np.where(np.arange(350) < 200, 22.0, 34.0)).astype(float)
        srow = mod.score_setting(CURRENT, ctx_with(step))
        assert srow["null_rate"] <= 0.8 < srow["fire_rate"], \
            f"step stream: null rate {srow['null_rate']:.0%} vs fire rate {srow['fire_rate']:.0%} (is the null shuffled?)"

    def t_run_search():
        settings = mod.expand_grid(cfg.KSWIN_GRID)[:4]
        table = mod.run_search(settings, mod._context(ds, 3), processes=2, log=lambda *_: None)
        assert len(table) == 4, f"{len(table)} rows"
        for col in ("fire_rate", "median_delay_days", "early_rate", "null_rate", "offset_rate", "window_size"):
            assert col in table.columns, f"missing column {col}"

    for name, fn in [
        ("onset_summary: hand values (any alarm in the window)", t_onset_hand),
        ("onset_summary: window edges inclusive, no on-time run", t_onset_edges),
        ("null_rates: hand values", t_null_hand),
        ("choose: filter, order, ties, limits inclusive", t_choose_hand),
        ("choose: none pass -> empty table", t_choose_none),
        ("choose: max_early_rate (added 2026-11-17)", t_choose_early),
        ("daily_series / monitor_series (given): match drift.monitor_value", t_daily_matches_monitor),
        ("stream_alarms (given): same alarms as the pipeline, seeds 0-4", t_alarms_match_pipeline),
        ("shuffled (given): same values, new order, reproducible", t_shuffled),
        ("expand_grid / window_days (given): 120 settings, Dec 1..Jan 31", t_grid_and_window),
        ("stream_alarms (given): warm-up alarms are not returned", t_warmup_alarms_dropped),
        ("sabotage: a planted step is found soon after it", t_planted_step),
        ("sabotage: a no-drift stream stays mostly quiet", t_no_drift_quiet),
        ("run_search (given): 4 settings in 2 processes", t_run_search),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":  # hand values are for the t+7 v2 dataset
    import kswin_search

    sys.exit(run_tests(kswin_search, data_io.load_dataset(cfg.DATASET_ROOTS["v2"] / "all")))
