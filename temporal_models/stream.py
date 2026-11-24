"""
stream.py -- the daily stream loop (steps 5-7 of the design). One loop runs every condition.

    model    = models.fresh_copy(weights_path, "lstm", (14, 8))         new weights copy + optimizer
    detector, _ = drift.make_detector(ds, seed)                         detector (cfg.DETECTOR) warmed up on summer
    policy   = drift.make_policy("triggered", ds)
    logs     = run_stream(model, ds, policy, detector)
    logs["daily"], logs["updates"], logs["alarms"]                       pandas DataFrames

Each stream day the forecast is made and logged before any training that day (prequential).
Tests: python temporal_models/tests/test_stream.py
"""
import time

import numpy as np
import pandas as pd

import config_train as cfg
import data_io
import drift
from pretrain import take

DAILY_COLUMNS = ["t", "target_day", "forecast", "actual", "abs_error", "monitor", "alarm", "state", "updated"]
UPDATE_COLUMNS = ["t", "trained", "n_window", "first_origin", "last_origin", "loss", "seconds"]
ALARM_COLUMNS = ["t", "ks_d", "ks_p"]


def select_window(pool, t, n=cfg.WINDOW_N):
    """
    Pool samples, day t -> samples dict: the last n samples by origin whose label_day <= t.
    """

    known = np.flatnonzero(pool["label_day"] <= t)
    idx = known[-n:] if len(known) > 0 else np.array([], dtype=int)

    return take(pool, idx)

def fine_tune(model, window, epochs=cfg.FINETUNE_EPOCHS):
    """
    Model, window samples -> (final loss, seconds taken). Updates the model in place.

    As in training_loop: train_on_batch on the whole window, once per epoch, fixed epoch count
    (no MAPE-based stop). The window is one batch, so one optimizer step per epoch.
    """

    t0 = time.time()
    for epoch in list(range(epochs)): 
        loss, mae = model.train_on_batch(window["X"], window["y"]) 
    return float(loss), time.time() - t0 # return latest loss


def run_stream(model, ds, policy, detector, window_n=cfg.WINDOW_N, epochs=cfg.FINETUNE_EPOCHS,
               skip_unchanged=cfg.SKIP_UNCHANGED_WINDOW, monitor_mode=cfg.MONITOR, monitor_lag=cfg.MONITOR_LAG):
    """
    Stream every day t (ds["stream"]["origin"], 89..356) under one policy -> dict of three DataFrames.

    logs["daily"]   one row per stream day:
        t, target_day, forecast, actual, abs_error, monitor, alarm, state, updated
        (forecast and actual in counts; state = policy.state if the policy has one, else "")
    logs["updates"] one row per day the policy asked to fine-tune:
        t, trained, n_window, first_origin, last_origin, loss, seconds
        (trained False = skipped because the window was unchanged; loss NaN and seconds 0 then)
    logs["alarms"]  one row per alarm:  t, ks_d, ks_p     (detector.last_d, detector.last_p;
                    for CUSUM ks_d is the CUSUM sum that crossed h and ks_p is NaN)
    """

    st = ds["stream"]
    forecasts = {}
    last_window = None

    daily_rows = []
    updates_rows = []
    alarms_rows = []

    err_daily = []
    
    # Stream sequentially day by day
    for i, t in enumerate(st["origin"]):

        # forecast first
        pred = model.predict_on_batch(st["X"][i : i + 1])
        scaled_val = pred[0, 0]
        forecast = float(data_io.to_counts(scaled_val, ds["scaler"]))
        forecasts[int(t)] = forecast
        actual = float(st["y_raw"][i])
        target_day = int(st["target_day"][i])
        abs_error = abs(forecast - actual)


        v = drift.monitor_value(
            ds,
            t,
            mode=monitor_mode,
            lag=monitor_lag,
            forecasts=forecasts,
        )

        err_today = drift.monitor_value(ds, t, mode="error", lag=cfg.MONITOR_LAG, forecasts=forecasts)

        if(i<=cfg.THRESH_DAYS-1):

            if err_today is not None:
                err_daily.append(err_today)

            if(i == cfg.THRESH_DAYS-1):
                rolling_7d_mae = (
                    pd.Series(err_daily[:cfg.THRESH_DAYS])
                    .abs()
                    .rolling(window=7, min_periods=1)
                    .mean()
                    .tolist()
                )

                pre_mean = np.mean(rolling_7d_mae)
                pre_std = np.std(rolling_7d_mae)

                cfg.EPISODE["rec_thresh"] = pre_mean + cfg.ERR_MULTIPLIER*pre_std

        alarm = False
        if v is not None:
            alarm = bool(detector.update(v))
            if alarm:
                alarms_rows.append(
                    {
                        "t": t,
                        "ks_d": detector.last_d,
                        "ks_p": detector.last_p,
                    }
                )

        # when to update model
        updated = False
        if policy.should_update(t, alarm, err=err_today): # if given policy says to update...
            window = select_window(ds["pool"], t, n=window_n)
            window_origins = tuple(window["origin"])
            n_window = len(window_origins)
            first_origin = window_origins[0] if n_window > 0 else np.nan
            last_origin = window_origins[-1] if n_window > 0 else np.nan

            if skip_unchanged and window_origins == last_window:
                # log skipped training run (window has not changed)
                updates_rows.append(
                    {
                        "t": t,
                        "trained": False,
                        "n_window": n_window,
                        "first_origin": first_origin,
                        "last_origin": last_origin,
                        "loss": np.nan,
                        "seconds": 0.0,
                    }
                )
            else:
                loss, sec = fine_tune(model, window, epochs=epochs)
                last_window = window_origins
                updated = True
                updates_rows.append(
                    {
                        "t": t,
                        "trained": True,
                        "n_window": n_window,
                        "first_origin": first_origin,
                        "last_origin": last_origin,
                        "loss": float(loss),
                        "seconds": float(sec),
                    }
                )

        state_val = getattr(policy, "state", "")
        daily_rows.append(
            {
                "t": t,
                "target_day": target_day,
                "forecast": forecast,
                "actual": actual,
                "abs_error": abs_error,
                "monitor": v if v is not None else np.nan,
                "alarm": alarm,
                "state": state_val,
                "updated": updated,
            }
        )

    return {
        "daily": pd.DataFrame(daily_rows, columns=DAILY_COLUMNS),
        "updates": pd.DataFrame(updates_rows, columns=UPDATE_COLUMNS),
        "alarms": pd.DataFrame(alarms_rows, columns=ALARM_COLUMNS),
    }

