"""
Tests for simulate.py: hand values for fit_trend, smooth_scale and reassign_slots, the rules they
must keep (exact totals, cell counts, reproducible draws), then the real MIMIC stays with the
ILINet trend (season and weekday counts kept, no step at season boundaries, weekend dip).

    python data-processing/pi_dataset/tests/test_simulate.py           # toy + real (loads MIMIC, ~1 min)
    python data-processing/pi_dataset/tests/test_simulate.py --toy     # toy tests only
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from composite_calendar import DROPPED, slot_reference  # noqa: E402


def real_inputs():
    """(stays table as build_dataset makes it, 52 weekly median %ILI in composite order)."""
    import cohort
    import io_external
    import io_mimic
    tables = io_mimic.load_mimic(config.MIMIC_DIR)
    flags = cohort.diagnosis_flags(tables["DIAGNOSES_ICD"], config.PI_CODES_3DIGIT)
    stays = cohort.build_stays(tables, flags, era=config.ERA, min_age=config.MIN_AGE)
    clim = io_external.ilinet_climatology(io_external.load_ilinet())
    return stays, io_external.composite_order(clim)["pct_ili"].to_numpy()


def run_tests(mod, real=None):
    """Runs every test against `mod` (simulate, or a reference copy). Returns # failed."""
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

    def same(got, want, what, tol=1e-4):
        got = np.asarray(got, dtype=float)
        assert got.shape == np.shape(want) and np.allclose(got, want, atol=tol), \
            f"{what}: got {list(np.round(got, 4))}, expected {list(np.round(want, 4))}"

    def raises(fn, what):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"expected ValueError: {what}")

    ref = slot_reference()
    season = mod.season_labels(ref["month"].to_numpy())
    weekday = ref["weekday"].to_numpy()
    s8 = np.array([0, 0, 0, 0, 1, 1, 1, 1])

    # ------------------------------------------------------------------ given helpers (pinned)
    def t_given():
        same(mod.season_midpoints(s8), [1.5, 5.5], "midpoints")
        same(mod.season_midpoints([1, 0, 0, 0, 0, 1, 1, 1]), [2.5, 6.5], "midpoints, season 1 wraps")
        d = mod.daily_ili([1, 2])
        same(d[[3, 10, 0]], [1, 2, 1 + 3 / 7], "daily_ili at the Thursdays and day 0")
        assert np.bincount(season).tolist() == [92, 91, 90, 91], "JJA, SON, DJF, MAM slots"

    def t_shift_days():
        import pandas as pd
        from composite_calendar import slot_index
        from datetime import date
        iso = lambda y, w, d=1: int(slot_index([pd.Timestamp(date.fromisocalendar(y, w, d))])[0])
        cases = [   # (timestamp, target slot, days): hand-checked on an ISO calendar
            ("2005-01-10 14:00", iso(2004, 51), -28),   # back across 2004's week 53: 3 composite weeks = 4 real
            ("2006-01-09 09:30", iso(2005, 51), -21),   # 2005 has 52 weeks: 3 weeks
            ("2004-12-13 23:00", iso(2005, 2), 28),     # forward across week 53
            ("2004-12-20 08:00", iso(2005, 1), 14),     # week 52 -> week 1 jumps over week 53
            ("2006-05-29 12:00", iso(2006, 10), -84),   # slot 0 (late May) -> March: back, not 40 weeks on
            ("2004-12-29 12:00", DROPPED, 0),           # admitted in week 53: stays DROPPED
        ]
        t = pd.Series(pd.to_datetime([c[0] for c in cases]))
        got = mod.shift_days(t, [c[1] for c in cases])
        assert list(got) == [c[2] for c in cases], f"got {list(got)}, expected {[c[2] for c in cases]}"
        raises(lambda: mod.shift_days(t[:1], [iso(2004, 51, 2)]), "target on another weekday")
        raises(lambda: mod.shift_days(t[5:], [iso(2005, 1)]), "DROPPED timestamp given a slot")

    # ------------------------------------------------------------------ fit_trend
    def t_fit_hand():
        same(mod.fit_trend([1, 1, 3, 3], [0, 0, 1, 1], [6, 10]), [2, 1], "(a, b), exact")
        same(mod.fit_trend([0, 0, 1, 1, 2, 2], [0, 0, 1, 1, 2, 2], [4, 6, 9]), [1.9167, 1.25], "(a, b), least squares")

    def t_fit_types_order():
        rng = np.random.default_rng(1)
        ili, s = rng.uniform(0.3, 2, 40), np.repeat([0, 1, 2, 3], 10)
        tot = np.array([np.sum(5 + 2 * ili[s == j]) for j in range(4)])
        ab = mod.fit_trend(ili, s, tot)
        assert isinstance(ab, tuple) and all(isinstance(v, float) for v in ab), "return a tuple of 2 floats"
        same(ab, [5, 2], "recovers a=5, b=2 from exact totals")
        p = rng.permutation(40)
        same(mod.fit_trend(ili[p], s[p], tot), [5, 2], "day order must not matter")

    def t_fit_raises():
        raises(lambda: mod.fit_trend([3, 3, 1, 1], [0, 0, 1, 1], [6, 10]), "b < 0")
        raises(lambda: mod.fit_trend([1, 1, 3, 3], [0, 0, 1, 1], [2, 10]), "a < 0")

    # ------------------------------------------------------------------ smooth_scale
    mid8 = np.array([1.5, 5.5])

    def t_scale_hand():
        same(mod.smooth_scale(np.ones(8), s8, [4, 4], mid8), np.ones(8), "equal totals -> k = 1")
        same(mod.smooth_scale(np.ones(8), s8, [4, 8], mid8),
             [1.25, 0.75, 0.75, 1.25, 1.75, 2.25, 2.25, 1.75], "totals [4, 8]")

    def t_scale_exact_totals():
        rng = np.random.default_rng(2)
        s = np.array([1, 0, 0, 0, 0, 0, 2, 2, 2, 2, 2, 1, 1, 1, 1])    # season 1 wraps the end
        trend = rng.uniform(0.5, 2, len(s))
        tot = np.array([5.0, 7.0, 6.0])
        k = mod.smooth_scale(trend, s, tot, mod.season_midpoints(s))
        same([np.sum((k * trend)[s == j]) for j in range(3)], tot, "season sums of k * trend")
        assert np.asarray(k).shape == trend.shape, "one k per day"

    def t_scale_unsorted_midpoints():
        # season labels out of calendar order (midpoints 4, 10, 7, 1): np.interp needs sorted knots
        s = np.array([3, 3, 3, 0, 0, 0, 2, 2, 2, 1, 1, 1])
        k = mod.smooth_scale(np.ones(12), s, [4, 8, 6, 5], mod.season_midpoints(s))
        same(k, [2.0095, 1.5524, 1.4381, 1.3238, 1.2095, 1.4667, 1.7238, 1.981, 2.2952, 2.6095, 2.9238, 2.4667],
             "4 seasons, labels shuffled")

    def t_scale_raises():
        raises(lambda: mod.smooth_scale(np.ones(8), s8, [1, 10], mid8), "k < 0 somewhere")

    def t_scale_real_size():
        ili = mod.daily_ili(0.4 + 1.5 * np.exp(-0.5 * ((np.arange(52) - 37) / 5) ** 2))   # Feb peak
        tot = np.array([2033.0, 1964.0, 2382.0, 2118.0])
        trend = 19.6 + 5.0 * ili
        k = mod.smooth_scale(trend, season, tot, mod.season_midpoints(season))
        same([np.sum((k * trend)[season == j]) for j in range(4)], tot, "real-size season sums")
        steps = np.abs(np.diff(np.r_[k * trend, (k * trend)[0]])) / (k * trend)
        assert steps.max() < 0.02, f"largest day-to-day change {steps.max():.1%}: k * trend should be smooth"

    # ------------------------------------------------------------------ reassign_slots
    s14, w14 = np.zeros(14, int), np.arange(14) % 7
    wt14 = np.ones(14)
    wt14[7] = 0

    def t_reassign_hand():
        slots = np.array([0, 7, 7, 1, -1])
        before = slots.copy()
        new = np.asarray(mod.reassign_slots(slots, s14, w14, wt14, np.random.default_rng(0)))
        assert np.array_equal(slots, before), "input changed"
        assert new.tolist()[:3] == [0, 0, 0], f"Mondays must all go to day 0 (day 7 has weight 0), got {new.tolist()}"
        assert new[3] in (1, 8) and new[4] == DROPPED, f"got {new.tolist()}"

    def t_reassign_cells():
        rng = np.random.default_rng(3)
        slots = rng.integers(0, 364, 5000)
        slots[:7] = DROPPED
        w = rng.uniform(0.1, 3, 364)
        new = np.asarray(mod.reassign_slots(slots, season, weekday, w, np.random.default_rng(4)))
        ok = slots != DROPPED
        assert len(new) == len(slots) and (new[~ok] == DROPPED).all(), "length kept, DROPPED kept"
        assert (season[new[ok]] == season[slots[ok]]).all(), "a stay left its season"
        assert (weekday[new[ok]] == weekday[slots[ok]]).all(), "a stay changed weekday"
        assert np.mean(new[ok] != slots[ok]) > 0.8, "most stays should move"

    def t_reassign_proportions():
        days = np.arange(14)
        w = np.where(days == 0, 1.0, np.where(days == 7, 3.0, 1.0))
        slots = np.zeros(20000, int)                       # all on Monday day 0; cell = {0, 7}
        new = np.asarray(mod.reassign_slots(slots, s14, w14, w, np.random.default_rng(5)))
        share = np.mean(new == 7)
        assert abs(share - 0.75) < 0.015, f"share on day 7 = {share:.3f}, expected 0.75 (weights 1 : 3)"

    def t_reassign_seed():
        slots = np.random.default_rng(6).integers(0, 364, 500)
        w = np.ones(364)
        r = [np.asarray(mod.reassign_slots(slots, season, weekday, w, np.random.default_rng(sd))) for sd in (7, 7, 8)]
        assert np.array_equal(r[0], r[1]), "same seed must give the same slots"
        assert not np.array_equal(r[0], r[2]), "different seeds should differ"

    def t_reassign_raises():
        w = np.ones(14)
        w[[0, 7]] = 0
        raises(lambda: mod.reassign_slots(np.array([0]), s14, w14, w, np.random.default_rng(0)), "Monday cell has weight 0")

    tests = [
        ("given helpers: midpoints, daily_ili, season sizes", t_given),
        ("given shift_days: week 53, late May -> March, DROPPED", t_shift_days),
        ("fit_trend: hand values", t_fit_hand),
        ("fit_trend: floats, recovers a and b, day order", t_fit_types_order),
        ("fit_trend: a <= 0 or b < 0 raises", t_fit_raises),
        ("smooth_scale: hand values", t_scale_hand),
        ("smooth_scale: exact totals, a season that wraps", t_scale_exact_totals),
        ("smooth_scale: midpoints not in season order", t_scale_unsorted_midpoints),
        ("smooth_scale: negative k raises", t_scale_raises),
        ("smooth_scale: 364 days, smooth at boundaries", t_scale_real_size),
        ("reassign_slots: hand values, input unchanged", t_reassign_hand),
        ("reassign_slots: same season and weekday, DROPPED kept", t_reassign_cells),
        ("reassign_slots: proportional to weights", t_reassign_proportions),
        ("reassign_slots: reproducible by seed", t_reassign_seed),
        ("reassign_slots: zero-weight cell raises", t_reassign_raises),
    ]

    if real is not None:
        stays, weekly = real
        state = {}

        def sim():
            if "out" not in state:
                state["out"] = mod.simulate_pi_stays(stays, weekly)
            return state["out"]

        def counts(slots):
            return np.bincount(slots[slots != DROPPED], minlength=config.N_SLOTS)

        def t_real_kept():
            out, info = sim()
            pi = out["pi"].to_numpy()
            old, new = counts(out.loc[pi, "admit_slot_orig"].to_numpy()), counts(out.loc[pi, "admit_slot"].to_numpy())
            for s in range(4):
                for d in range(7):
                    c = (season == s) & (weekday == d)
                    assert old[c].sum() == new[c].sum(), f"season {s} weekday {d}: {old[c].sum()} -> {new[c].sum()}"
            assert (out.loc[~pi, "admit_slot"] == stays.loc[~pi, "admit_slot"]).all(), "a non-P&I stay moved"
            assert (out["delay_days"] == stays["delay_days"]).all()
            assert 15 < info["a"] < 25 and 2 < info["b"] < 8, f"a {info['a']:.2f}, b {info['b']:.2f}"

        def t_real_smooth():
            _, info = sim()
            tr = info["trend"]
            steps = np.abs(np.diff(tr)) / tr[1:]
            assert steps.max() < 0.02, f"largest day-to-day trend change {steps.max():.1%} (slot {steps.argmax() + 1})"
            assert 0.85 < info["k"].min() and info["k"].max() < 1.15, f"k in [{info['k'].min():.3f}, {info['k'].max():.3f}]"

        def t_real_shape():
            out, info = sim()
            new = counts(out.loc[out["pi"], "admit_slot"].to_numpy()).astype(float)
            old = counts(out.loc[out["pi"], "admit_slot_orig"].to_numpy()).astype(float)
            month = ref["month"].to_numpy()
            tm = [info["trend"][month == mm].mean() for mm in (9, 10, 11, 12, 1, 2)]
            assert np.all(np.diff(tm) > 0), f"trend Sep..Feb should rise every month: {np.round(tm, 1).tolist()}"
            wk = np.array([new[weekday == d].mean() for d in range(7)])
            assert wk[5:].max() < wk[:5].min(), f"weekend should dip: {np.round(wk, 1).tolist()}"
            assert abs(new.std() - old.std()) < 0.5, f"daily SD {new.std():.2f} vs original {old.std():.2f}: noise kept"

        def t_real_times():
            import series
            from composite_calendar import slot_index
            out, _ = sim()
            land = slot_index(out["INTIME"])
            assert (land == out["admit_slot"].to_numpy()).all(), "INTIME not on admit_slot"
            assert ((out["OUTTIME"] - out["INTIME"]) == (stays["OUTTIME"] - stays["INTIME"])).all(), "length of stay changed"
            ac = series.daily_count(out) - series.daily_count(stays)
            pi = series.daily_count(out, "pi") - series.daily_count(stays, "pi")
            assert np.array_equal(ac, pi), "all-cause should change exactly by the P&I change"
            c_old, c_new = series.census_at_noon(stays), series.census_at_noon(out)
            assert abs(c_new.sum() / c_old.sum() - 1) < 0.005 and not np.array_equal(c_new, c_old), "census"

        tests += [
            ("real: season x weekday counts kept, others unchanged", t_real_kept),
            ("real: timestamps on the new slots; all-cause and census follow", t_real_times),
            ("real: trend smooth, k near 1", t_real_smooth),
            ("real: trend rises Sep..Feb, weekend dip, noise kept", t_real_shape),
        ]

    for name, fn in tests:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":
    import simulate

    sys.exit(run_tests(simulate, None if "--toy" in sys.argv else real_inputs()))
