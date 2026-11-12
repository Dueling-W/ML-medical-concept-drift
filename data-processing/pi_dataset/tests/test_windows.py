"""
Tests for the sum targets in windows.py: hand values for window_labels and split_by_window, a
loop check on random counts, and the real calendar (364 slots, 96 pre-train) for all three
targets in config.TARGETS: sample counts, no straddling windows, no label day shared between
pre-train and stream. No MIMIC data needed.

    python data-processing/pi_dataset/tests/test_windows.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402

N_SLOTS, N_PRE, L, D = 364, 96, 14, 7
COUNTS = {"day1": (82, 268), "week": (76, 262), "month": (53, 239)}    # (pre-train, stream) at L=14


def toy_inputs(rng):
    """364-slot feature table, as-of matrix and raw Poisson label, shaped like the real ones."""
    features = pd.DataFrame({"temp": rng.normal(0, 1, N_SLOTS), "wd": np.arange(N_SLOTS) % 7 == 0})
    features["wd"] = features["wd"].astype(float)
    asof = rng.normal(0, 1, (N_SLOTS, L))
    label = rng.poisson(22, N_SLOTS).astype(float)
    return features, asof, label


def run_tests(mod):
    """Runs every test against `mod` (windows, or a reference copy). Returns # failed."""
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

    def same(got, want, what):
        assert np.array_equal(np.asarray(got), np.asarray(want)), f"{what}: got {list(np.asarray(got))}, expected {list(want)}"

    def raises(fn, what):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"expected ValueError: {what}")

    rng = np.random.default_rng(0)
    features, asof, label = toy_inputs(rng)
    mask = np.arange(N_SLOTS) < N_PRE

    # ------------------------------------------------------------------ window_labels
    def t_labels_hand():
        w = mod.window_labels(np.arange(10.0), [0, 2, 5], 1, 3, 7)
        same(w["y"], [6, 12, 21], "y (windows 1..3, 3..5, 6..8; the end is inclusive)")
        same(w["first_day"], [1, 3, 6], "first_day")
        same(w["target_day"], [3, 5, 8], "target_day (the window's last day)")
        same(w["label_available"], [10, 12, 15], "label_available (last day + delay)")
        assert w["y"].dtype.kind == "f", f"y dtype {w['y'].dtype}, expected float"
        assert all(w[k].dtype.kind == "i" for k in ("first_day", "target_day", "label_available")), "day arrays should be int"

    def t_labels_loop():
        origins = np.arange(L - 1, N_SLOTS - 30)
        for name, (first, last) in config.TARGETS.items():
            w = mod.window_labels(label, origins, first, last, D)
            want = [label[t + first: t + last + 1].sum() for t in origins]
            assert np.allclose(w["y"], want), f"{name}: y differs from a plain loop (off by one day?)"
        day1 = mod.window_labels(label, origins, 1, 1, D)
        same(day1["y"], label[origins + 1], "day1: y should be the next day's count")
        same(day1["label_available"], origins + 1 + D, "day1: label_available = t + 1 + delay")

    def t_labels_errors():
        lab = np.arange(10.0)
        raises(lambda: mod.window_labels(lab, [7], 1, 3, 7), "origin 7: window 8..10 ends past day 9")
        raises(lambda: mod.window_labels(lab, [0], 0, 3, 7), "first = 0 (day t itself is not a forecast)")
        raises(lambda: mod.window_labels(lab, [0], 3, 2, 7), "last < first")
        w = mod.window_labels(lab, [6], 1, 3, 7)                     # window 7..9 ends on the last day: fine
        same(w["y"], [24], "window ending on the last day")

    # ------------------------------------------------------------------ split_by_window
    toy = {"first_day": np.array([1, 2, 3, 4, 5, 6]), "target_day": np.array([3, 4, 5, 6, 7, 8]),
           "y": np.arange(6.0), "X": np.arange(6.0).reshape(6, 1, 1), "channels": ["a", "b"]}
    toy_mask = np.arange(10) < 5

    def t_split_hand():
        pre, stream = mod.split_by_window(toy, toy_mask)
        same(pre["y"], [0, 1], "pre-train rows (whole window in days 0..4)")
        same(stream["y"], [4, 5], "stream rows (whole window in days 5..9); rows 2, 3 straddle and are dropped")
        same(stream["X"][:, 0, 0], [4, 5], "X rows must follow y")
        assert pre["channels"] == ["a", "b"] and stream["channels"] == ["a", "b"], "channels should be copied as is"
        assert set(pre) == set(toy) and set(stream) == set(toy), "keep every key"

    def t_split_mask_order():
        bad = toy_mask.copy()
        bad[7] = True                                               # a pre-train day after the stream starts
        raises(lambda: mod.split_by_window(toy, bad), "pre-train mask is not a prefix")

    def t_split_day1_equals_split_samples():
        s = mod.target_samples(features, asof, label, 1, 1, L, D)
        pre, stream = mod.split_by_window(s, mask)
        old_pre, old_stream = mod.split_samples(s, mask)
        same(pre["origin"], old_pre["origin"], "day1 pre-train origins vs split_samples")
        same(stream["origin"], old_stream["origin"], "day1 stream origins vs split_samples")

    # ------------------------------------------------------------------ real calendar, all targets
    def t_calendar():
        for name, (first, last) in config.TARGETS.items():
            s = mod.target_samples(features, asof, label, first, last, L, D)
            pre, stream = mod.split_by_window(s, mask)
            got = (len(pre["y"]), len(stream["y"]))
            assert got == COUNTS[name], f"{name}: {got} pre-train / stream samples, expected {COUNTS[name]}"
            assert pre["target_day"].max() < N_PRE <= stream["first_day"].min(), f"{name}: a window straddles Aug -> Sep"
            pre_days = {d for a, b in zip(pre["first_day"], pre["target_day"]) for d in range(a, b + 1)}
            st_days = {d for a, b in zip(stream["first_day"], stream["target_day"]) for d in range(a, b + 1)}
            assert not pre_days & st_days, f"{name}: pre-train and stream share label days {sorted(pre_days & st_days)[:5]}"
            assert stream["first_day"].min() == N_PRE, f"{name}: the first stream window should start on Sep 1 (slot {N_PRE})"

    def t_month_label_delay():
        s = mod.target_samples(features, asof, label, 1, 30, L, D)
        _, stream = mod.split_by_window(s, mask)
        assert stream["origin"][0] == 95 and stream["label_available"][0] == 95 + 30 + D, \
            f"first monthly stream sample: origin {stream['origin'][0]}, label available {stream['label_available'][0]}; expected 95, 132"

    # ------------------------------------------------------------------ given helpers
    def t_target_samples_x():
        a = mod.target_samples(features, asof, label, 1, 1, L, D)
        b = mod.make_samples(features, asof, label, L, 7, D)
        n = len(b["origin"])
        same(a["origin"][:n], b["origin"], "origins")
        assert np.array_equal(a["X"][:n], b["X"]), "X should not depend on the target"

    def t_scale_target():
        s = mod.target_samples(features, asof, label, 1, 7, L, D)
        pre, stream = mod.split_by_window(s, mask)
        p, q, (m, sd) = mod.scale_target(pre, stream, (22.0, 4.0), 7)
        assert (m, sd) == (154.0, 28.0), f"scale {(m, sd)}: expected 7 x (22, 4)"
        assert np.allclose(p["y"], (pre["y"] / 7 - 22) / 4), "y should be (sum / days - daily mean) / daily SD"
        assert np.allclose(q["y"] * sd + m, stream["y"]) and np.array_equal(q["y_raw"], stream["y"]), "y_raw / unscale"
        assert np.array_equal(pre["y"], p["y_raw"]), "scale_target changed its input"

    for name, fn in [
        ("window_labels: hand values", t_labels_hand),
        ("window_labels: same as a plain loop, day1 = next day", t_labels_loop),
        ("window_labels: bad windows raise, last-day window is fine", t_labels_errors),
        ("split_by_window: hand values, straddling rows dropped", t_split_hand),
        ("split_by_window: pre-train mask must be a prefix", t_split_mask_order),
        ("split_by_window: day1 equals split_samples", t_split_day1_equals_split_samples),
        ("calendar: counts, no straddling, no shared label days", t_calendar),
        ("calendar: monthly label arrives 37 days after origin", t_month_label_delay),
        ("target_samples (given): X does not depend on the target", t_target_samples_x),
        ("scale_target (given): per-day units, y_raw kept", t_scale_target),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":
    import windows

    sys.exit(run_tests(windows))
