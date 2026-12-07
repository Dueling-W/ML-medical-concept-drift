"""
Tests for drift.py: toy tests for monitor_value and the four policies, then KSWIN checks.

    python temporal_models/tests/test_drift.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import data_io  # noqa: E402

def run_tests(mod, ds):
    """Toy tests for your parts, against `mod` (this module or a reference copy). Returns # failed."""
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
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""))

    days = [int(t) for t in mod.stream_days(ds)]

    def updates(policy, alarm_days=()):
        return [t for t in days if policy.should_update(t, t in alarm_days)]

    def eq(got, want, what):
        assert got == want, f"{what}: got {got}, expected {want}"

    def t_asof():
        mv = lambda t, lag: mod.monitor_value(ds, t, "asof", lag)
        # hand values for dataset v2 (identification delay 7: days t-6..t read 0)
        eq([mv(89, 13), mv(89, 7), mv(89, 0), mv(200, 13)], [18.0, 17.0, 0.0, 18.0], "asof (t, lag) = (89,13), (89,7), (89,0), (200,13)")
        assert isinstance(mv(89, 13), float), f"returns {type(mv(89, 13)).__name__}, expected float"

    def t_asof_every_day():
        vals = [mod.monitor_value(ds, t, "asof", 13) for t in range(13, 357)]
        assert all(v is not None and v >= 0 for v in vals), "asof should give a count >= 0 on every day 13..356"

    def t_label():
        mv = lambda t: mod.monitor_value(ds, t, "label")
        # v2: labels arrive 14 days after origin; first on day 27 (origin 13)
        eq([mv(26), mv(27), mv(103), mv(200)], [None, 19.0, 16.0, 30.0], "label on days 26, 27, 103, 200")

    def t_label_known():
        for t in range(13, 357):
            v = mod.monitor_value(ds, t, "label")
            if v is not None:
                row = np.flatnonzero(ds["pool"]["y_raw"] == v)
                assert (ds["pool"]["label_available"][row] <= t).any(), f"day {t}: a label not yet available"

    def t_error():
        eq(mod.monitor_value(ds, 103, "error", forecasts={89: 20.0}), 4.0, "error on day 103, forecast 20")
        eq(mod.monitor_value(ds, 103, "error", forecasts={}), None, "error with no forecast")
        eq(mod.monitor_value(ds, 60, "error", forecasts={89: 20.0}), None, "error on a summer arrival")

    def t_static():
        eq(updates(mod.StaticPolicy(), set(days)), [], "static updates, even with alarms every day")

    def t_monthly():
        eq(updates(mod.MonthlyPolicy(ds["slot_month"])), [96, 126, 157, 187, 218, 249, 277, 308, 338], "monthly days")

    def t_monthly_ignores_alarms():
        eq(len(updates(mod.MonthlyPolicy(ds["slot_month"]), set(days))), 9, "monthly count with alarms")

    def t_constant():
        eq(len(updates(mod.ConstantPolicy(89, 1))), 268, "constant every=1, update count")
        u = updates(mod.ConstantPolicy(89, 7))
        eq((len(u), u[:3], u[-1]), (39, [89, 96, 103], 355), "constant every=7 (count, first 3, last)")

    def t_triggered_hand():
        p = mod.TriggeredPolicy(7, 3, 14, delay=0)
        eq(updates(p, {100, 103, 120, 128, 129}), [100, 107, 114, 129, 136, 143], "triggered updates")
        eq(p.episodes, 2, "episodes")

    def t_triggered_states():
        p = mod.TriggeredPolicy(7, 3, 14, delay=0)
        states = {}
        for t in days:
            p.should_update(t, t == 100)
            states[t] = p.state
        eq([states[t] for t in (99, 100, 113, 114, 115, 128, 129)],
           ["watching", "adapting", "adapting", "cooldown", "cooldown", "cooldown", "watching"],
           "states on days 99, 100, 113, 114, 115, 128, 129")

    def t_triggered_m1():
        eq(updates(mod.TriggeredPolicy(7, 1, 14, delay=0), {100, 101, 114, 115}), [100, 115], "M=1, C=14 updates")

    def t_triggered_quiet():
        eq(updates(mod.TriggeredPolicy(7, 3, 14)), [], "triggered with no alarms")

    def t_triggered_late_alarm():
        # an episode that runs past the last stream day just stops
        eq(updates(mod.TriggeredPolicy(7, 3, 14, delay=0), {350}), [350], "alarm on day 350")

    def t_triggered_delay():
        # delay 30: alarm on 100 -> updates 130, 137, 144; alarms while waiting (110) are ignored;
        # cooldown 145..158, so the alarm on 159 starts episode 2 -> 189, 196, 203
        p = mod.TriggeredPolicy(7, 3, 14, delay=30)
        eq(updates(p, {100, 110, 150, 159}), [130, 137, 144, 189, 196, 203], "delay 30 updates")
        eq(p.episodes, 2, "episodes with delay 30")
        p = mod.TriggeredPolicy(7, 3, 14, delay=30)
        states = {}
        for t in days:
            p.should_update(t, t == 100)
            states[t] = p.state
        eq([states[t] for t in (100, 129, 144, 158, 159)],
           ["adapting", "adapting", "cooldown", "cooldown", "watching"], "states with delay 30")

    def t_triggered_delay_zero():
        a = updates(mod.TriggeredPolicy(7, 3, 14, delay=0), {100, 129})
        b = updates(mod.TriggeredPolicy(7, 3, 14, delay=cfg.EPISODE["delay"]), {100, 129})
        assert a != b, "zero-day and configured delays should differ"
        eq(a, [100, 107, 114, 129, 136, 143], "delay=0 updates")
        eq(b, [107, 114, 121], "configured delay updates")

    def t_fresh_objects():
        a, b = mod.TriggeredPolicy(7, 3, 14), mod.TriggeredPolicy(7, 3, 14)
        updates(a, {100})
        eq(b.state, "watching", "a second policy's state after the first one ran")

    for name, fn in [
        ("monitor_value asof: hand values", t_asof),
        ("monitor_value asof: a count on every day", t_asof_every_day),
        ("monitor_value label: arrives at label_available", t_label),
        ("monitor_value label: never a label before it is available", t_label_known),
        ("monitor_value error: |forecast - label|, None without one", t_error),
        ("StaticPolicy: never", t_static),
        ("MonthlyPolicy: 9 first-of-month days", t_monthly),
        ("MonthlyPolicy: ignores alarms", t_monthly_ignores_alarms),
        ("ConstantPolicy: every 1 and every 7", t_constant),
        ("TriggeredPolicy: hand-check episode, cooldown, 2nd episode", t_triggered_hand),
        ("TriggeredPolicy: states day by day", t_triggered_states),
        ("TriggeredPolicy: M=1", t_triggered_m1),
        ("TriggeredPolicy: no alarms, no updates", t_triggered_quiet),
        ("TriggeredPolicy: episode cut off by stream end", t_triggered_late_alarm),
        ("TriggeredPolicy: delay 30 shifts the episode, waits ignore alarms", t_triggered_delay),
        ("TriggeredPolicy: delay 0 is the original behaviour", t_triggered_delay_zero),
        ("TriggeredPolicy: objects share no state", t_fresh_objects),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


def check_kswin(ds, mod):
    """KSWIN on synthetic series, plus the real monitor when monitor_value is filled in."""
    ok = True

    def report(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {msg}")

    rng = np.random.default_rng(0)
    step = np.concatenate([rng.normal(0, 1, 100), rng.normal(3, 1, 100)])

    k = mod.KSWIN(60, 14, 0.005, seed=0)
    early = [k.update(v) for v in step[:59]]
    report(not any(early) and np.isnan(k.last_p), "no test until the window holds 60 values")

    k = mod.KSWIN(60, 14, 0.005, seed=0)
    alarms = [i for i, v in enumerate(step) if k.update(v)]
    report(bool(alarms) and 100 <= alarms[0] <= 114, f"step of +3 SD at 100: first alarm at {alarms[:1]}")

    k = mod.KSWIN(60, 14, 0.005, seed=0)
    for i, v in enumerate(step):
        if k.update(v):
            report(len(k.w) == 14, f"after an alarm the window keeps the newest 14 values ({len(k.w)})")
            break

    false = []
    for s in range(5):
        k = mod.KSWIN(60, 14, 0.005, seed=s)
        x = np.random.default_rng(100 + s).normal(size=2000)
        false.append(sum(k.update(v) for v in x))
    rate = sum(false) / (5 * (2000 - 59))
    report(rate < 0.005, f"stationary noise: {sum(false)} alarms in 5 x 2000 days ({rate:.4f} per day)")

    k1, k2 = mod.KSWIN(seed=7), mod.KSWIN(seed=7)
    report([k1.update(v) for v in step] == [k2.update(v) for v in step], "same seed, same alarms")

    try:
        mod.KSWIN(20, 14)
        report(False, "sabotage: window 20 < 2 x stat 14 accepted")
    except AssertionError:
        report(True, "sabotage: window 20 < 2 x stat 14 refused")

    mb = mod.MatchedBudgetPolicy(5, 89, 356)
    u = [t for t in range(89, 357) if mb.should_update(t, False)]
    report(u == [89, 156, 222, 289, 356], f"matched budget, 5 updates: {u}")
    report(not any(mod.MatchedBudgetPolicy(0, 89, 356).should_update(t, True) for t in range(89, 357)),
           "matched budget, 0 updates: none")

    try:
        mod.monitor_value(ds, 89)
    except NotImplementedError:
        print("SKIP  real monitor: fill in monitor_value first")
    else:
        d = ds["slot_date"]
        for s in cfg.SEEDS:
            det, warm = mod.make_detector(ds, s, mode="asof", lag=cfg.MONITOR_LAG, monitor=mod.monitor_value)
            al = [t for t in mod.stream_days(ds) if det.update(mod.monitor_value(ds, t, "asof", cfg.MONITOR_LAG))]
            print(f"INFO  asof lag {cfg.MONITOR_LAG}, seed {s}: summer alarms {len(warm)}, "
                  f"stream alarms {[d[t] for t in al]}")
    print("\nKSWIN checks: all pass" if ok else "\nKSWIN checks: SOME FAILED")
    return ok


def check_detectors(mod):
    """make_detector on dataset v4 (week): the CUSUM picked by monitor_search, and KSWIN still selectable."""
    import monitor_search as ms
    ok = True

    def report(cond, msg):
        nonlocal ok
        ok &= bool(cond)
        print(f"{'PASS' if cond else 'FAIL'}  {msg}")

    v4 = data_io.load_dataset(cfg.DATASET_ROOTS["v4"] / "all_week")
    d, days = v4["slot_date"], mod.stream_days(v4)
    mon = {t: mod.monitor_value(v4, t, "asof", 7) for t in days}
    runs = []
    for s in cfg.SEEDS:
        det, warm = mod.make_detector(v4, s, mode="asof", lag=7, kind="cusum", cusum_cfg={"k": 0.5, "h": 8, "rearm_days": 28})
        al = [(d[t], det.last_dir) for t in days if det.update(mon[t])]
        runs.append(al)
    report(isinstance(det, mod.CUSUM) and warm == [], "kind cusum -> CUSUM, no warm-up alarms")
    report(all(r == runs[0] for r in runs), f"CUSUM alarms identical for seeds {cfg.SEEDS}")
    want = [("12-26", "up"), ("02-12", "up"), ("04-04", "down")]
    report(runs[0] == want, f"CUSUM k0.5 h8 r28 on v4: {runs[0]} (monitor_search: {want})")
    origins, vals = ms.stream_values(v4)
    first = int(days[0])
    summer = vals["pi"][origins < first]
    summer_counts = data_io.to_counts(summer, v4["input_scaler"])
    fresh, _ = mod.make_detector(v4, 0, mode="asof", lag=7, kind="cusum", cusum_cfg={"k": 0.5, "h": 8, "rearm_days": 28})
    report(np.isclose(fresh.mean, summer_counts.mean()) and np.isclose(fresh.sd, summer_counts.std()),
           f"reference = summer monitor mean {summer_counts.mean():.2f}, SD {summer_counts.std():.2f}")

    kc = {"window_size": 90, "stat_size": 21, "alpha": 0.005}
    det, _ = mod.make_detector(v4, 0, mode="asof", lag=7, kind="kswin", kswin_cfg=kc)
    got = [int(t) for t in days if det.update(mon[t])]
    report(isinstance(det, mod.KSWIN) and got == ms.run_detector("kswin", kc, vals["pi"], origins, first, 0),
           f"kind kswin -> KSWIN, alarms match monitor_search ({[d[t] for t in got]})")
    for bad, what in [(dict(kind="cusum", mode="error"), "CUSUM with the error monitor (no summer values)"),
                      (dict(kind="adwin"), "unknown detector kind")]:
        try:
            mod.make_detector(v4, 0, **{"mode": "asof", "lag": 7, **bad})
        except ValueError:
            report(True, f"raises: {what}")
        else:
            report(False, f"should raise: {what}")
    print("\nDetector checks: all pass" if ok else "\nDetector checks: SOME FAILED")
    return ok


if __name__ == "__main__":
    import drift

    ds = data_io.load_dataset(cfg.DATASET_ROOTS["v2"] / "all")  # hand values are for the t+7 v2 dataset
    print("== your parts: monitor_value and the four policies ==")
    failed = run_tests(drift, ds)
    print("\n== KSWIN and helpers ==")
    ok = check_kswin(ds, drift)
    print("\n== Detectors on dataset v4 (make_detector) ==")
    ok = check_detectors(drift) and ok
    sys.exit(failed or not ok)
