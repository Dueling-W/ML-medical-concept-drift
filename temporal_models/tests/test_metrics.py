"""
Tests for metrics.py: hand-checked synthetic logs on the real calendar, and the persistence
baseline checked against the label column of features.csv (computed independently).

    python temporal_models/tests/test_metrics.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config_train as cfg  # noqa: E402
import data_io  # noqa: E402

SEP1, DEC1, MAR1 = 96, 187, 277      # first days of Sep, Dec, Mar on the composite calendar


def daily_from(ds, error_by_month=None, forecast=None):
    """Synthetic daily log on the real stream: forecast = actual + error for the target's month."""
    st = ds["stream"]
    actual = st["y_raw"].astype(float)
    if forecast is None:
        err = np.array([(error_by_month or {}).get(int(m), 0.0) for m in ds["slot_month"][st["target_day"]]])
        forecast = actual + err
    return pd.DataFrame({"t": st["origin"], "target_day": st["target_day"], "forecast": forecast,
                         "actual": actual, "abs_error": np.abs(forecast - actual)})


def run_tests(mod, ds):
    results = {"PASS": 0, "FAIL": 0}

    def run(name, fn):
        try:
            fn()
            status, msg = "PASS", ""
        except Exception as e:
            status, msg = "FAIL", f"{type(e).__name__}: {e}"
        results[status] += 1
        print(f"{status}  {name}" + (f"\n      {msg}" if msg else ""), flush=True)

    def close(got, want, what, tol=1e-9):
        assert np.isclose(got, want, atol=tol, equal_nan=True), f"{what}: got {got}, expected {want}"

    def t_monthly_hand():
        tab = mod.monthly_table(daily_from(ds, {9: 2.0, 12: -4.0}), ds).set_index("month")
        close(tab.loc["9", "mae"], 2.0, "Sep MAE")
        close(tab.loc["9", "rmse"], 2.0, "Sep RMSE")
        close(tab.loc["12", "mae"], 4.0, "Dec MAE")
        close(tab.loc["1", "mae"], 0.0, "Jan MAE")
        n9, n12 = tab.loc["9", "n"], tab.loc["12", "n"]
        close(tab.loc["all", "mae"], (2 * n9 + 4 * n12) / 268, "all-stream MAE")
        close(tab.loc["all", "rmse"], np.sqrt((4 * n9 + 16 * n12) / 268), "all-stream RMSE")

    def t_monthly_by_target():
        tab = mod.monthly_table(daily_from(ds), ds)
        assert tab.month.tolist() == ["9", "10", "11", "12", "1", "2", "3", "4", "5", "all"], tab.month.tolist()
        n = tab.set_index("month")["n"]
        want = pd.Series(ds["slot_month"][ds["stream"]["target_day"]]).value_counts()
        assert all(n[str(m)] == want[m] for m in want.index), "month counts are not by target day"
        assert n["9"] == 30 and n["all"] == 268, f"Sep n {n['9']} (30 by target day), all {n['all']}"

    def t_mae_pct():
        tab = mod.monthly_table(daily_from(ds, {12: 3.0}), ds).set_index("month")
        dec = ds["stream"]["y_raw"][ds["slot_month"][ds["stream"]["target_day"]] == 12]
        close(tab.loc["12", "mae_pct"], 100 * 3.0 / dec.mean(), "Dec MAE %")

    def t_icmi():
        got = mod.icmi_accuracy([15, 20, 0, 30], [20, 15, 0, 0])
        assert np.allclose(got, [75, 75, 100, 0]), f"ICMI accuracy {got}, expected [75, 75, 100, 0]"

    def t_peak():
        td = ds["stream"]["target_day"].astype(float)
        actual = 20 + 10 * np.exp(-((td - 230) / 6) ** 2)
        fc = 20 + 10 * np.exp(-((td - 237) / 6) ** 2)
        d = daily_from(ds, forecast=fc).assign(actual=actual)
        p = mod.peak_timing_error(d)
        assert p["peak_error_days"] == 7, f"peak error {p}, expected +7 days (forecast late)"

    def t_detection():
        al = lambda days: pd.DataFrame({"t": days, "ks_d": 0.5, "ks_p": 0.001})
        d = mod.detection_delay(al([MAR1 + 21, DEC1 + 14, MAR1 - 7]), ds)        # unsorted, 3 alarms
        close(d["onset_delay_weeks"], 2.0, "onset delay (Dec 15)")
        close(d["offset_delay_weeks"], -1.0, "offset delay (Feb 22)")
        d = mod.detection_delay(al([DEC1 - 21]), ds)
        close(d["onset_delay_weeks"], -3.0, "early onset")
        assert np.isnan(d["offset_delay_weeks"]), "one alarm should give no offset"
        d = mod.detection_delay(al([]), ds)
        assert d["n_alarms"] == 0 and np.isnan(d["onset_delay_weeks"]), "no alarms -> NaN"

    def t_persistence():
        lab = pd.read_csv(cfg.DATASET_ROOTS["v2"] / "all" / "features.csv")["label"].to_numpy(float)   # same dataset as ds
        t = ds["stream"]["origin"]
        want = np.abs(lab[t + 7] - lab[t]).mean()
        p = mod.persistence_log(ds)
        close(p.abs_error.mean(), want, "persistence MAE vs features.csv labels", 1e-9)
        assert (p.forecast.to_numpy() == lab[t]).all(), "persistence forecast is not day t's count"

    def t_score_and_summarize():
        d = daily_from(ds, {9: 2.0})
        upd = pd.DataFrame({"t": [96, 97, 126], "trained": [True, False, True], "n_window": 42,
                            "first_origin": 0, "last_origin": 0, "loss": [0.1, np.nan, 0.2],
                            "seconds": [1.5, 0.0, 2.5]})
        al = pd.DataFrame({"t": [DEC1], "ks_d": [0.5], "ks_p": [0.001]})
        s = mod.score_run({"daily": d, "updates": upd, "alarms": al}, ds)
        assert (s["n_updates"], s["n_skipped"], s["train_seconds"], s["n_alarms"]) == (2, 1, 4.0, 1), s
        close(s["mae_dec_feb"], 0.0, "winter MAE")
        runs = [{"model": "lstm", "condition": "static", "seed": k,
                 "logs": {"daily": daily_from(ds, {9: e})}} for k, e in enumerate([2.0, 4.0])]
        runs.append({"model": "lstm", "condition": "monthly", "seed": 0, "logs": {"daily": daily_from(ds)}})
        per, summ = mod.summarize(runs, ds)
        assert len(per) == 3 and summ.condition.tolist() == ["static", "monthly"], summ
        row = summ.set_index("condition").loc["static"]
        m1, m2 = 2 * 30 / 268, 4 * 30 / 268
        close(row.mae_mean, (m1 + m2) / 2, "mean MAE over seeds")
        close(row.mae_sd, np.std([m1, m2], ddof=1), "SD over seeds (sample SD)")
        assert row.n_seeds == 2
        f = mod.format_summary(summ).set_index("condition")
        assert "±" in f.loc["static", "mae"] and "±" not in f.loc["monthly", "mae"], f

    for name, fn in [
        ("monthly_table: hand-checked MAE/RMSE by month and overall", t_monthly_hand),
        ("monthly_table: Sep..May, grouped by target day", t_monthly_by_target),
        ("monthly_table: MAE % of the month's mean count", t_mae_pct),
        ("icmi_accuracy: matches get_acc", t_icmi),
        ("peak_timing_error: forecast peak 7 days late -> +7", t_peak),
        ("detection_delay: weeks vs Dec 1 / Mar 1, NaN without alarms", t_detection),
        ("persistence_log: matches features.csv labels (real data)", t_persistence),
        ("score_run / summarize / format_summary", t_score_and_summarize),
    ]:
        run(name, fn)
    print(f"\n{results['PASS']} passed, {results['FAIL']} failed")
    return results["FAIL"]


if __name__ == "__main__":  # hand values are for the t+7 v2 dataset
    import metrics

    sys.exit(run_tests(metrics, data_io.load_dataset(cfg.DATASET_ROOTS["v2"] / "all")))
