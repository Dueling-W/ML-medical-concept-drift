"""
Tests for the patient-level features in features.py: hand values for daily_stay_mean and
fill_leading, a pandas cross-check on random stays, and the real MIMIC stays joined to the
feasibility table (glucose should rise in winter, patient temperature should not).

    python data-processing/pi_dataset/tests/test_features.py
"""
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config  # noqa: E402
from composite_calendar import slot_reference, split_masks  # noqa: E402


def real_stays():
    """The dataset's stays table, built the way build_dataset does (steps 2-3)."""
    import cohort
    import io_mimic
    tables = io_mimic.load_mimic(config.MIMIC_DIR)
    flags = cohort.diagnosis_flags(tables["DIAGNOSES_ICD"], config.PI_CODES_3DIGIT)
    return cohort.build_stays(tables, flags, era=config.ERA, min_age=config.MIN_AGE)


def run_tests(mod, stays=None):
    """Runs every test against `mod` (features, or a reference copy). Returns # failed."""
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
        got = np.asarray(got, dtype=float)
        assert np.allclose(got, want, equal_nan=True) and len(got) == len(want), \
            f"{what}: got {list(np.round(got, 4))}, expected {list(want)}"

    def raises(fn, what):
        try:
            fn()
        except ValueError:
            return
        raise AssertionError(f"expected ValueError: {what}")

    # ------------------------------------------------------------------ daily_stay_mean
    def t_mean_hand():
        mean, n = mod.daily_stay_mean([0, 0, 1, -1, 2, 2], [1, 3, 5, 100, np.nan, 7], n_slots=4)
        same(mean, [2, 5, 7, np.nan], "mean (slot -1 and the NaN value left out; empty slot 3 is NaN)")
        same(n, [2, 1, 1, 0], "n")
        assert np.asarray(n).dtype.kind == "i", f"n dtype {np.asarray(n).dtype}, expected int"

    def t_mean_no_warning():
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            mean, n = mod.daily_stay_mean([0, 0], [np.nan, np.nan], n_slots=3)
        same(mean, [np.nan] * 3, "no measured stay anywhere")
        same(n, [0, 0, 0], "n with no measured stay")

    def t_mean_vs_pandas():
        rng = np.random.default_rng(0)
        slots = rng.integers(-1, 30, 2000)
        values = np.where(rng.random(2000) < 0.1, np.nan, rng.normal(130, 40, 2000))
        mean, n = mod.daily_stay_mean(slots, values, n_slots=30)
        df = pd.DataFrame({"s": slots, "v": values})
        df = df[(df.s >= 0) & df.v.notna()].groupby("s")["v"].agg(["mean", "size"]).reindex(range(30))
        assert np.allclose(mean, df["mean"], equal_nan=True), "mean differs from a pandas groupby"
        assert np.array_equal(n, df["size"].fillna(0).astype(int)), "n differs from a pandas groupby"

    # ------------------------------------------------------------------ fill_leading
    def t_fill_hand():
        col = np.array([np.nan, np.nan, 4, 6, 8, 10])
        mask = np.array([True, True, True, True, False, False])
        same(mod.fill_leading(col, mask), [5, 5, 4, 6, 8, 10], "fill (summer mean of the known pre-train rows)")
        assert np.isnan(col[:2]).all(), "fill_leading changed its input: return a copy"

    def t_fill_summer_only():
        out = mod.fill_leading(np.array([np.nan, 2.0, 4.0, 100.0]), np.array([True, True, True, False]))
        same(out, [3, 2, 4, 100], "fill uses pre-train rows only (100 is a stream row)")
        same(mod.fill_leading(np.array([1.0, 2.0]), np.array([True, False])), [1, 2], "nothing to fill")

    def t_fill_errors():
        mask = np.array([True, True, False, False])
        raises(lambda: mod.fill_leading(np.array([np.nan, 1, np.nan, 3]), mask), "NaN after the first known value")
        raises(lambda: mod.fill_leading(np.full(4, np.nan), mask), "all NaN")

    # ------------------------------------------------------------------ real data
    pre_mask, _ = split_masks(config.PRETRAIN_MONTHS, config.STREAM_START_MONTH)
    month = slot_reference()["month"].to_numpy()
    cache = {}

    def real(name):
        if name not in cache:
            col = config.STAY_FEATURES["columns"][name]
            cache[name] = mod.daily_stay_mean(*mod.stay_values(stays, col))
        return cache[name]

    def t_real_coverage():
        for name in config.STAY_FEATURES["columns"]:
            mean, n = real(name)
            assert len(mean) == config.N_SLOTS and np.isfinite(mean).all(), f"{name}: a slot has no stays"
            assert n.min() >= 10 and 15_000 < n.sum() < 21_200, f"{name}: {n.min()} to {n.max()} stays per slot, {n.sum()} in all"

    def t_real_glucose_drifts():
        mean, _ = real("pt_glucose")
        winter, summer = mean[np.isin(month, (12, 1))].mean(), mean[np.isin(month, (6, 7, 8))].mean()
        assert 2 < winter - summer < 8, f"glucose Dec-Jan {winter:.1f} vs Jun-Aug {summer:.1f}: expected a 2-8 mg/dL rise"

    def t_real_temp_flat():
        mean, _ = real("pt_temp")
        assert 36.5 < mean.mean() < 37.3, f"patient temperature {mean.mean():.2f}: expected degrees C"
        winter, summer = mean[np.isin(month, (12, 1))].mean(), mean[np.isin(month, (6, 7, 8))].mean()
        assert abs(winter - summer) < 0.1, f"patient temperature Dec-Jan {winter:.2f} vs Jun-Aug {summer:.2f}"

    def t_real_lag_and_fill():
        mean, _ = real("pt_glucose")
        table, meta = mod.assemble({"pt_glucose": (mean, 2)})
        col = mod.fill_leading(table["pt_glucose"].to_numpy(float), pre_mask)
        assert np.isfinite(col).all(), "NaN left after fill_leading"
        assert np.allclose(col[2:], mean[:-2]), "row u should hold day u - 2"
        assert np.allclose(col[:2], np.nanmean(mean[:-2][pre_mask[2:]])), "rows 0-1 should hold the summer mean"

    tests = [
        ("daily_stay_mean: hand values", t_mean_hand),
        ("daily_stay_mean: empty slots are NaN, no warning", t_mean_no_warning),
        ("daily_stay_mean: same as a pandas groupby", t_mean_vs_pandas),
        ("fill_leading: hand values, input unchanged", t_fill_hand),
        ("fill_leading: summer rows only; nothing to fill", t_fill_summer_only),
        ("fill_leading: interior NaN or all NaN raises", t_fill_errors),
    ]
    if stays is not None:
        tests += [
            ("real stays: every slot has >= 10 stays", t_real_coverage),
            ("real stays: glucose rises 2-8 mg/dL in Dec-Jan", t_real_glucose_drifts),
            ("real stays: patient temperature does not", t_real_temp_flat),
            ("real stays: lag 2 and the summer-mean fill", t_real_lag_and_fill),
        ]
    for name, fn in tests:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed, {results['TODO']} todo")
    return results["FAIL"]


if __name__ == "__main__":
    import features

    sys.exit(run_tests(features, real_stays()))
