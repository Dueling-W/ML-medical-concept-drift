"""
metrics.py -- score the stream logs (step 8 of the design). Errors are in counts per target window.

    monthly_table(daily, ds)          MAE, RMSE, MAE % of the mean, ICMI accuracy by month of target day
                                      (MAE is per window; score_run adds MAE per day = MAE / window days)
    peak_timing_error(daily)          days between the predicted and actual peak of the 7-day mean
    detection_delay(alarms, ds)       first alarm vs the expected onset (Dec 1) and offset (Mar 1), in weeks
    persistence_log(ds)               daily log of the persistence baseline (optimistic, see below)
    score_run(logs, ds)               one dict of numbers for one run
    summarize(runs, ds)               per-run table and mean +- SD over seeds per model x condition

Errors are grouped by the month of the target day (t + 7), so a December error is a forecast of a
December count (decision 6). Detection delay is in weeks, because the composite calendar smears days.
"""
import numpy as np
import pandas as pd

import config_train as cfg

WINTER_MONTHS = (12, 1, 2)


def _month_order(ds):
    """Months of the stream's target days, in stream order (Sep .. May)."""
    months = ds["slot_month"][ds["stream"]["target_day"]]
    return list(dict.fromkeys(int(m) for m in months))


def icmi_accuracy(forecast, actual):
    """Per-day accuracy as in get_acc: 100 * (1 - |a - p| / max(|p|, |a|)); 100 when both are 0."""
    p, a = np.abs(np.asarray(forecast, float)), np.abs(np.asarray(actual, float))
    bottom = np.maximum(p, a)
    with np.errstate(invalid="ignore", divide="ignore"):
        acc = 100 * (1 - np.abs(a - p) / bottom)
    return np.where(bottom == 0, 100.0, acc)


def _errors(d):
    e = d["forecast"].to_numpy(float) - d["actual"].to_numpy(float)
    return {
        "n": len(e),
        "mae": float(np.abs(e).mean()) if len(e) else np.nan,
        "rmse": float(np.sqrt((e ** 2).mean())) if len(e) else np.nan,
        "mean_actual": float(d["actual"].mean()) if len(e) else np.nan,
        "acc": float(icmi_accuracy(d["forecast"], d["actual"]).mean()) if len(e) else np.nan,
    }


def monthly_table(daily, ds):
    """
    Daily log -> one row per month of the target day, Sep .. May, plus an "all" row.
    Columns: month, n, mae, rmse, mae_pct (MAE as % of the mean actual), mean_actual, acc (ICMI).
    """
    d = daily.assign(month=ds["slot_month"][daily["target_day"].to_numpy(int)])
    rows = [{"month": str(m), **_errors(d[d.month == m])} for m in _month_order(ds)]
    rows.append({"month": "all", **_errors(d)})
    out = pd.DataFrame(rows)
    out["mae_pct"] = 100 * out["mae"] / out["mean_actual"]
    return out[["month", "n", "mae", "rmse", "mae_pct", "mean_actual", "acc"]]


def peak_timing_error(daily, window=7):
    """
    Daily log -> dict: target day of the peak of the trailing `window`-day mean, for the forecast
    and the actual, and their difference in days (positive = forecast peak is late).
    """
    d = daily.sort_values("target_day")
    roll = lambda col: d[col].rolling(window, min_periods=window).mean().to_numpy()
    f, a = roll("forecast"), roll("actual")
    days = d["target_day"].to_numpy(int)
    pf, pa = int(days[np.nanargmax(f)]), int(days[np.nanargmax(a)])
    return {"pred_peak_day": pf, "actual_peak_day": pa, "peak_error_days": pf - pa}


def _first_day_of_month(ds, month):
    days = ds["stream"]["origin"]
    m = ds["slot_month"][days]
    hits = days[(m == month) & (ds["slot_month"][days - 1] != month)]
    return int(hits[0]) if len(hits) else None


def detection_delay(alarms, ds, onset_month=cfg.EXPECTED_ONSET_MONTH, offset_month=cfg.EXPECTED_OFFSET_MONTH):
    """
    Alarm log -> dict, in weeks (negative = before the expected date):
        onset_delay_weeks:  first stream alarm vs the first day of onset_month (Dec 1)
        offset_delay_weeks: first alarm after that one vs the first day of offset_month (Mar 1)
    NaN where there is no such alarm. Also n_alarms and the alarm days themselves.
    """
    t = sorted(int(x) for x in alarms["t"])
    on, off = _first_day_of_month(ds, onset_month), _first_day_of_month(ds, offset_month)
    return {
        "n_alarms": len(t),
        "alarm_days": t,
        "onset_delay_weeks": (t[0] - on) / 7 if t else np.nan,
        "offset_delay_weeks": (t[1] - off) / 7 if len(t) > 1 else np.nan,
    }


def persistence_log(ds):
    """
    Persistence baseline as a daily log: the forecast for a target window is the same-length
    window ending on day t (t7 / day1: day t's count; week: days t-6..t; month: days t-29..t).
    Optimistic, like the feasibility proxy: day t's count is not actually known until day t + 7.
    """
    st = ds["stream"]
    width = ds["target"]["last"] - ds["target"]["first"] + 1
    t = st["origin"].astype(int)
    c = np.concatenate([[0.0], np.cumsum(ds["slot_label"])])
    forecast = c[t + 1] - c[t + 1 - width]
    return pd.DataFrame({"t": t, "target_day": st["target_day"].astype(int), "forecast": forecast,
                         "actual": st["y_raw"], "abs_error": np.abs(forecast - st["y_raw"])})


def score_run(logs, ds):
    """Logs of one run (daily, updates, alarms; updates/alarms may be absent) -> dict of numbers."""
    daily = logs["daily"]
    tab = monthly_table(daily, ds).set_index("month")
    winter = daily[np.isin(ds["slot_month"][daily["target_day"].to_numpy(int)], WINTER_MONTHS)]
    upd = logs.get("updates")
    al = logs.get("alarms")
    days = ds["target"]["last"] - ds["target"]["first"] + 1      # window length: MAE per day = MAE / days
    w = _errors(winter)
    out = {
        "mae": tab.loc["all", "mae"],
        "mae_per_day": tab.loc["all", "mae"] / days,
        "rmse": tab.loc["all", "rmse"],
        "mae_pct": tab.loc["all", "mae_pct"],
        "mae_dec_feb": w["mae"],
        "mae_dec_feb_per_day": w["mae"] / days,
        "acc": tab.loc["all", "acc"],
        "acc_dec_feb": w["acc"],
        **{k: v for k, v in peak_timing_error(daily).items() if k == "peak_error_days"},
        "n_updates": int(upd["trained"].sum()) if upd is not None else 0,
        "n_skipped": int((~upd["trained"].astype(bool)).sum()) if upd is not None else 0,
        "train_seconds": float(upd["seconds"].sum()) if upd is not None else 0.0,
    }
    if al is not None:
        dd = detection_delay(al, ds)
        out.update(n_alarms=dd["n_alarms"], onset_delay_weeks=dd["onset_delay_weeks"],
                   offset_delay_weeks=dd["offset_delay_weeks"])
    return out


def summarize(runs, ds):
    """
    runs = list of dicts {"model", "condition", "seed", "logs"} -> (per_run, summary) DataFrames.
    summary has one row per model x condition, with <metric>_mean and <metric>_sd over seeds
    (SD is NaN with one seed) and n_seeds.
    """
    per_run = pd.DataFrame([{"model": r["model"], "condition": r["condition"], "seed": r["seed"],
                             **score_run(r["logs"], ds)} for r in runs])
    metrics = [c for c in per_run.columns if c not in ("model", "condition", "seed")]
    g = per_run.groupby(["model", "condition"], sort=False)
    summary = g[metrics].agg(["mean", "std"])
    summary.columns = [f"{m}_{'sd' if s == 'std' else s}" for m, s in summary.columns]
    summary.insert(0, "n_seeds", g.size())
    return per_run, summary.reset_index()


def format_summary(summary, metrics=("mae", "rmse", "mae_pct", "mae_dec_feb", "n_updates", "train_seconds")):
    """Summary -> table of "mean +- SD" strings for the report (just the mean with one seed)."""
    out = summary[["model", "condition"]].copy()
    for m in metrics:
        mean, sd = summary[f"{m}_mean"], summary[f"{m}_sd"]
        p = 0 if m.startswith("n_") else 2          # counts as whole numbers
        out[m] = [f"{a:.{p}f}" if np.isnan(b) else f"{a:.{p}f} ± {b:.{p}f}" for a, b in zip(mean, sd)]
    return out
