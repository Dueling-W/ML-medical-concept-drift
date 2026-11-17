"""
Tests for drift.CUSUM and monitor_search.py (both AI-written): CUSUM hand values and behaviour on
simulated streams, the stream inputs against the existing P&I monitor and the dataset's features,
the KSWIN path against kswin_search, scoring by hand, and planted-drift sabotage on the real v4 stream.

    python temporal_models/tests/test_monitor_search.py
"""
import os
import sys
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import config_train as cfg  # noqa: E402
import data_io  # noqa: E402
import drift  # noqa: E402
import kswin_search as ks  # noqa: E402
import monitor_search as ms  # noqa: E402


def run_tests(ds):
    results = {"PASS": 0, "FAIL": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    origins, values = ms.stream_values(ds)
    first = int(ds["stream"]["origin"][0])

    # ------------------------------------------------------------------ CUSUM
    def t_cusum_hand():
        c = drift.CUSUM(k=0.5, h=2, rearm_days=3)
        assert c.warm_up([-1, 1, -1, 1]) == [] and (c.mean, c.sd) == (0.0, 1.0)
        got = [c.update(x) for x in (2, 2)]
        assert got == [False, True] and c.last_dir == "up", f"rise: {got} (up 1.5, then 3.0 > 2)"
        got = [c.update(x) for x in (5, 5, 5)]
        assert got == [False] * 3 and c.mean == 5.0, f"re-reference: {got}, mean {c.mean}"
        got = [c.update(x) for x in (5, 2)]
        assert got == [False, True] and c.last_dir == "down", f"fall: {got} (z = -3 -> down 2.5 > 2)"
        c = drift.CUSUM(k=0.5, h=2, rearm_days=3)
        c.warm_up([8, 12])                                   # mean 10, SD 2
        got = [c.update(14) for _ in range(2)]
        assert got == [False, True], f"SD 2: z = 2 -> up 1.5, then 3.0 > 2; got {got}"

    def t_cusum_errors():
        try:
            drift.CUSUM().update(1.0)
        except RuntimeError:
            pass
        else:
            raise AssertionError("update before warm_up should raise")
        c = drift.CUSUM(k=0.5, h=2, rearm_days=0)
        c.warm_up([-1, 1])
        assert [c.update(3) for _ in range(3)] == [True] * 3, "rearm 0: z = 3 -> up 2.5 > 2 every day, no pause"
        c = drift.CUSUM(k=0.5, h=2, rearm_days=1)
        c.warm_up([-1, 1])
        assert [c.update(3) for _ in range(3)] == [True, False, False], "rearm 1: next value becomes the mean"

    def t_cusum_behaviour():
        rng = np.random.default_rng(0)
        false, false_short, delays = 0, 0, []
        for s in range(200):
            x = rng.normal(0, 1, 380)
            c = drift.CUSUM(k=0.5, h=8)
            c.warm_up(rng.normal(0, 1, 5000))                # reference ~known: theory gives a few % per 300 days
            false += any(c.update(v) for v in x[80:])
            c = drift.CUSUM(k=0.5, h=8)
            c.warm_up(x[:80])                                # 80-day reference, as in the search
            false_short += any(c.update(v) for v in x[80:])
            y = np.r_[x[:200], x[200:] + 1.0]                # +1 SD from day 200
            c = drift.CUSUM(k=0.5, h=8)
            c.warm_up(y[:80])
            hit = [i for i, v in enumerate(y[80:], start=80) if c.update(v)]
            delays.append(next((i - 200 for i in hit if i >= 200), 999))
        assert false / 200 < 0.06, f"no-drift alarm rate {false / 200:.2f} over 300 days (k 0.5, h 8, known mean)"
        assert false_short / 200 < 0.25, f"no-drift alarm rate {false_short / 200:.2f} with an 80-day reference"
        assert np.median(delays) < 25, f"median delay after a 1-SD step {np.median(delays)} days"

    # ------------------------------------------------------------------ inputs
    def t_pi_matches_monitor():
        daily = ks.daily_series(ds)
        want = ks.monitor_series(daily, origins, "asof")
        got = data_io.to_counts(values["pi"], ds["input_scaler"])
        assert np.allclose(got, want), "pi stream != kswin_search's asof monitor (day t - 7)"

    def t_features_match_csv():
        f = pd.read_csv(cfg.DATASET_ROOTS["v4"] / "all_week" / "features.csv")
        for name in ("glucose", "all_cause", "pt_temp"):
            ch = cfg.MONITOR_STREAMS[name][0]
            raw = f[ch].to_numpy(float)[origins]
            r = np.corrcoef(raw, values[name])[0, 1]
            assert r > 0.999999, f"{name}: stream values are not row t of features.csv[{ch}] (corr {r})"

    def t_kswin_matches_old_search():
        daily = ks.daily_series(ds)
        old_vals = ks.monitor_series(daily, origins, "asof")
        kc = {"window_size": 90, "stat_size": 21, "alpha": 0.005}
        for seed in range(5):
            a = ms.run_detector("kswin", kc, values["pi"], origins, first, seed)
            b = ks.stream_alarms(old_vals, origins, first, kc, seed)
            assert a == b, f"seed {seed}: {a} vs kswin_search {b}"

    def t_settings():
        st = ms.detector_settings()
        kinds = [k for k, _ in st]
        assert kinds.count("kswin") == 45 and kinds.count("cusum") == 40, f"{kinds.count('kswin')} / {kinds.count('cusum')}"
        assert ms.setting_label("kswin", {"window_size": 90, "stat_size": 21, "alpha": 0.0005}) == "kswin 90/21/0.0005"
        assert ms.setting_label("cusum", {"k": 0.5, "h": 8, "rearm_days": 28}) == "cusum k0.5 h8 r28"
        assert len(ms.combinations(["a", "b", "c"], 5, 2)) == 3 * 5 + 3 * 25
        assert ms.union([3, 9], [9, 1], []) == [1, 3, 9]

    def t_null_alignment():
        p0, p0b, p1 = ms.null_permutation(50, 0), ms.null_permutation(50, 0), ms.null_permutation(50, 1)
        assert np.array_equal(p0, p0b) and not np.array_equal(p0, p1) and sorted(p0) == list(range(50))

    def t_stream_runs_null():
        params = {"k": 0.5, "h": 6, "rearm_days": 28}
        ctx = ms.context(ds, 3, [("cusum", params)])
        for name in ("pi", "glucose"):
            res = ms.stream_runs((name, "cusum", params), ctx)
            v = values[name]
            for r in range(3):
                want = ms.run_detector("cusum", params, v[ms.null_permutation(len(v), r)], origins, first, 0)
                assert res["null"][r] == want, f"{name} null run {r}: every stream uses run r's permutation"
            assert res["real"] == [ms.run_detector("cusum", params, v, origins, first, 0)] * 3, f"{name} real runs"

    # ------------------------------------------------------------------ scoring
    def t_score_hand():
        ctx = ms.context(ds, 4, ms.detector_settings()[:1])
        on, end = ctx["onset"], ctx["end"]
        lo, hi = ctx["dec_jan"]
        real = [[on - 3, on + 10], [lo + 1], [], [ctx["offset_start"] + 2]]
        row = ms.score(real, [[5], [], [], []], ctx)
        assert row["early_rate"] == 0.25 and row["fire_rate"] == 0.5, row
        assert row["dec_jan_rate"] == 0.25 and row["offset_rate"] == 0.25 and row["null_rate"] == 0.25, row
        assert row["alarms_per_run"] == 1.0, row
        want = ctx["dates"][on + int(round(np.median([10, lo + 1 - on])))]
        assert row["median_first_alarm"] == str(want), f"{row['median_first_alarm']} vs {want}"
        assert on < lo and end == hi, "on-time window Nov 1 - Jan 31 contains Dec 1 - Jan 31"

    # ------------------------------------------------------------------ sabotage on the real stream
    def planted(name, shift_sd, start):
        v = values[name].copy()
        warm = v[origins < first]
        v[origins >= start] += shift_sd * warm.std()
        return v

    def t_planted_step():
        start = int(ds["stream"]["origin"][60])
        v = planted("pt_temp", 1.5, start)                       # control stream + a planted 1.5-SD step
        a = ms.run_detector("cusum", {"k": 0.5, "h": 8, "rearm_days": 28}, v, origins, first, 0)
        assert any(start <= t <= start + 25 for t in a), f"CUSUM missed a 1.5-SD step at {start}: {a}"
        hits = [any(start <= t <= start + 40 for t in ms.run_detector(
            "kswin", {"window_size": 90, "stat_size": 30, "alpha": 0.001}, v, origins, first, s)) for s in range(10)]
        assert np.mean(hits) >= 0.8, f"KSWIN found the step in {np.mean(hits):.1f} of 10 seeds"

    def t_search_small():
        settings = [s for s in ms.detector_settings() if s[0] == "cusum"][:2] + ms.detector_settings()[:1]
        ctx = ms.context(ds, 3, settings)
        t = ms.run_search(ctx, settings, ["pi", "glucose"], ["pt_temp"], 2, processes=2, log=lambda *_: None)
        assert len(t) == 2 * 3 + 9 + 3, f"{len(t)} rows: 6 singles + 9 pairs + 3 control"
        assert t["control"].sum() == 3 and (t.loc[t["control"], "streams"] == "pt_temp").all()
        pair = t[(t["streams"] == "pi+glucose") & (t["pi"] == ms.setting_label(*settings[0]))
                 & (t["glucose"] == ms.setting_label(*settings[1]))].iloc[0]
        a = ctx["alarms"][("pi", 0)]["real"][0]
        b = ctx["alarms"][("glucose", 1)]["real"][0]
        assert pair["alarms_per_run"] == len(ms.union(a, b)), "pair alarms should be the union of its streams"
        chosen = ms.apply_rule(t, {"max_null_rate": 1.0, "min_fire_rate": 0.0, "max_early_rate": 1.0})
        assert not chosen["control"].any() and len(chosen) == 15, "controls are never chosen"

    for name, fn in [
        ("CUSUM: hand values (rise, re-reference, fall)", t_cusum_hand),
        ("CUSUM: update before warm-up raises; rearm 0", t_cusum_errors),
        ("CUSUM: quiet without drift, finds a 1-SD step", t_cusum_behaviour),
        ("stream_values: pi = kswin_search asof monitor", t_pi_matches_monitor),
        ("stream_values: features = row t of features.csv", t_features_match_csv),
        ("run_detector: KSWIN alarms = kswin_search, seeds 0-4", t_kswin_matches_old_search),
        ("detector_settings / labels / combinations / union", t_settings),
        ("null_permutation: reproducible, differs by run", t_null_alignment),
        ("stream_runs: real runs, null uses the run's permutation on every stream", t_stream_runs_null),
        ("score: hand values", t_score_hand),
        ("sabotage: planted step on the control stream", t_planted_step),
        ("run_search: small grid, pairs are unions, controls flagged", t_search_small),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed")
    return results["FAIL"]


if __name__ == "__main__":
    sys.exit(run_tests(data_io.load_dataset(cfg.DATASET_ROOTS["v4"] / "all_week")))
