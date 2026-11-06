"""
windows.py -- turn the daily tables into training samples.

    label_series    the label for every day: P&I count known LABEL_DELAY days later
    fit_scaler      mean / SD from pre-train days only
    apply_scaler    scaled copies of the feature table, as-of matrix and label
    make_samples    X (n x L x C), y (n), plus origin, target and label-available day per sample
    split_samples   pre-train set and stream set

Start from: forecast_feasibility.py  _x, _fit.

One sample = one origin day t:
    inputs   days t-L+1 .. t      (timestep j = day t-L+1+j, oldest first)
             channel 0       = P&I count for that day as known on day t   (asof[t, L-1-j])
             channels 1..F   = feature-table row for that day             (already "as known")
    label    label[t+H]       (count for day t+H known D days later)
    available on day t+H+D    (when the training loop may use it in the stream)
Valid origins: t-L+1 >= 0 (no wrap) and t+H <= 363 -> 364 - L - H + 1 = 344 samples at L=14.
"""
import numpy as np
import pandas as pd

import config


def label_series(triangle, label_delay=config.LABEL_DELAY, truncate=config.LABEL_TRUNCATE_AT_DELAY):
    """
    Triangle (364, D_max+1) -> float array of 364: the label value for each target day.
        truncate=True  -> admissions discharged within label_delay days (config decision 1)
        truncate=False -> full final count (row total)
    """

    if truncate:
        if label_delay is None:
            raise ValueError("`label_delay` must be provided when `truncate=True`.")

        if label_delay < 0:
            raise ValueError(
                f"'label_delay' {label_delay} must be non-negative"
            )

        max_delay = triangle.shape[1] - 1
        if label_delay > max_delay: 
            raise ValueError(
                f"'label_delay' of {label_delay} exceeds maximum label delay of {max_delay}"
            )

        return triangle[:, : label_delay + 1].sum(axis=1).astype(float)

    return triangle.sum(axis=1).astype(float)


def fit_scaler(features, label, pretrain_mask, columns):
    """
    Feature table, label (364), pre-train mask (364 bool), columns to scale ->
        {"features": {column: (mean, sd)}, "count": (mean, sd)}

    * Feature columns: mean / SD over pre-train ROWS only (ignore NaN). Only `columns` are
      scaled; leave the weekday one-hot out (0/1 already).
    * "count": one mean / SD from the label on pre-train target days. It is used for BOTH the
      label and the as-of P&I channel, so inputs and output share units and the model's
      prediction can be turned back into a count with  pred * sd + mean.
    * An SD of 0 (a constant column) becomes 1, so nothing divides by zero.
    """

    feats = {}
    for c in columns: 
        v = features[c][pretrain_mask]
        feats[c] = (np.nanmean(v), np.nanstd(v) if np.nanstd(v) != 0 else 1.0)

    m, s = np.mean(label[pretrain_mask]), np.std(label[pretrain_mask]) if np.std(label[pretrain_mask]) != 0 else 1.0
    return {"features": feats, "count": (m, s)}


def apply_scaler(features, asof, label, scaler):
    """
    -> (scaled feature table, scaled as-of matrix, scaled label). Returns copies; inputs untouched.
    """

    f = features.copy()
    for c, (m, s) in scaler["features"].items(): f[c] = (f[c] - m) / s 
    m, s = scaler["count"]

    return f, (asof - m) / s, (label - m) / s


def make_samples(features, asof, label, lookback=config.LOOKBACK, horizon=config.HORIZON,
                 label_delay=config.LABEL_DELAY):

    """
    Construct sliding-window temporal tensors (X, y) and origin metadata
    from tabular features, run-off as-of matrices, and target labels.

    Parameters
    ----------
    features : pd.DataFrame
        Table of shape (N_SLOTS, F) containing features aligned to relative days.
    asof : np.ndarray or pd.DataFrame
        Matrix of shape (N_SLOTS, L) where row t holds reporting estimates
        available at day t across delays k = 0, ..., L-1.
    label : np.ndarray or pd.Series
        Array of length N_SLOTS containing target values per day.
    lookback : int (L)
        Window size of historical days fed into the model.
    horizon : int (H)
        Forecast horizon (steps ahead from origin day t to predict).
    label_delay : int (D)
        Days after target event day before ground truth label settles/arrives.

    Returns
    -------
    dict with:
        X : np.ndarray of shape (n_samples, lookback, 1 + F), dtype float
        y : np.ndarray of shape (n_samples,), dtype float
        origin : np.ndarray of shape (n_samples,), dtype int
        target_day : np.ndarray of shape (n_samples,), dtype int
        label_available : np.ndarray of shape (n_samples,), dtype int
        channels : List[str] of length 1 + F
    """


    n_slots = len(features)

    # 1. Input normalization
    asof_mat = np.asarray(asof, dtype=np.float64)
    label_vec = np.asarray(label, dtype=np.float64)
    features_mat = np.asarray(features.to_numpy(), dtype=np.float64)
    feature_cols = list(features.columns)

    # 2. Structural dimension validations
    if asof_mat.shape[1] != lookback:
        raise ValueError(
            f"asof width ({asof_mat.shape[1]}) must match lookback L ({lookback})."
        )
    if asof_mat.shape[0] != n_slots:
        raise ValueError(
            f"asof rows ({asof_mat.shape[0]}) must match features rows ({n_slots})."
        )
    if len(label_vec) != n_slots:
        raise ValueError(
            f"label length ({len(label_vec)}) must match features rows ({n_slots})."
        )
    if lookback <= 0 or horizon < 1:
        raise ValueError(
            f"lookback ({lookback}) must be > 0 and horizon ({horizon}) must be >= 1."
        )

    # 3. Define valid origin window [t_start, t_end]
    # Earliest origin requires lookback days of history: t >= lookback - 1
    # Latest origin requires target day inside window: t + horizon <= n_slots - 1
    start_origin = lookback - 1
    end_origin = n_slots - horizon  # exclusive upper bound for np.arange
    if start_origin >= end_origin:
        raise ValueError(
            f"Insufficient time slots ({n_slots}) for lookback={lookback} and horizon={horizon}."
        )

    origins = np.arange(start_origin, end_origin, dtype=np.int64)
    n_samples = len(origins)
    n_features = features_mat.shape[1]

    # 4. Allocate 3D feature tensor (samples, timesteps, channels)
    X = np.empty((n_samples, lookback, 1 + n_features), dtype=np.float64)

    # 5. Populate window samples
    for i, t in enumerate(origins):
        # Window of days: [t - lookback + 1, ..., t] (oldest day to newest day)
        days = np.arange(t - lookback + 1, t + 1)

        # Channel 0: As-of perspective at time t for past days
        # asof[t, 0] is today (delay 0), asof[t, L-1] is L-1 days ago
        # Reverse (::-1) so index 0 = oldest day (t - L + 1), index -1 = today (t)
        X[i, :, 0] = asof_mat[t, ::-1]

        # Channels 1..1+F: Tabular features across historical days
        X[i, :, 1:] = features_mat[days]

    # 6. Extract targets aligned to origin + horizon
    target_days = origins + horizon
    y = label_vec[target_days]

    # 7. Check for NaNs and pinpoint the offending origin
    if np.isnan(X).any() or np.isnan(y).any():
        for i, t in enumerate(origins):
            if np.isnan(X[i]).any():
                # Locate which channel and timestep had the NaN
                bad_steps, bad_chans = np.where(np.isnan(X[i]))
                all_channel_names = ["pi_asof"] + feature_cols
                failing_channels = sorted(list({all_channel_names[c] for c in bad_chans}))
                raise ValueError(
                    f"NaN detected in X at origin t={t} (sample index {i}). "
                    f"Affected channel(s): {failing_channels}. "
                    "Likely caused by a feature with a lag requirement exceeding lookback "
                    "or starting later than t_origin - lookback + 1."
                )
            if np.isnan(y[i]):
                raise ValueError(
                    f"NaN detected in target y at origin t={t} (target_day={t + horizon})."
                )

    label_available = target_days + label_delay
    channels = ["pi_asof"] + feature_cols

    return {
        "X": X,
        "y": y,
        "origin": origins,
        "target_day": target_days,
        "label_available": label_available,
        "channels": channels,
    }
      


def split_samples(samples, pretrain_mask):
    """
    Samples dict, pre-train mask -> (pretrain dict, stream dict), same keys, rows split by TARGET day.
        pre-train = target day inside pre-train  -> whole window and label are summer (76 at L=14)
        stream    = target day in the stream     -> one forecast for every stream day (268)
    Windows that start in August and forecast early September are stream samples: their inputs
    are summer days, which is fine, since only the label lies in the stream.
    """

    pre = pretrain_mask[samples["target_day"]] 
    pick = lambda m: {k: (v[m] if k != "channels" else v) for k, v in samples.items()}
    return pick(pre), pick(~pre)