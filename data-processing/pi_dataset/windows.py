"""
windows.py -- turn the daily tables into training samples.

    label_series    the label for every day: P&I count known LABEL_DELAY days later
    fit_scaler      mean / SD from pre-train days only
    apply_scaler    scaled copies of the feature table, as-of matrix and label
    make_samples    X (n x L x C), y (n), plus origin, target and label-available day per sample
    split_samples   pre-train set and stream set

Sum targets (Week 6 task 4; config.TARGETS):
    window_labels   (you write) sum of the label over days t+first .. t+last, per origin
    split_by_window (you write) pre-train / stream by the whole target window; straddling ones dropped
    target_samples  (given) make_samples' X and origins + window_labels' y, raw counts
    scale_target    (given) mean / SD from the pre-train y of one target; keeps y_raw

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

# ----------------------------------------------------------------------------- sum targets (Week 6 task 4)
def window_labels(label, origins, first, last, label_delay=config.LABEL_DELAY):
    """
    Daily label (364, RAW counts), origins (n) -> dict for the target
    "sum of the label over days t+first .. t+last" (both ends inclusive):
        y                (n,) float  label[t+first] + ... + label[t+last]
        first_day        (n,) int    t + first, the window's first day
        target_day       (n,) int    t + last, the window's last day
        label_available  (n,) int    t + last + label_delay: the whole window must be known
    Sum the raw label, not the scaled one: a sum of scaled values is not the scaled sum.
    Raise ValueError if first < 1, if last < first, or if any window ends past the last day
    (len(label) - 1); name the first bad origin in the message.

    Pseudo-code:
        1. check first >= 1 and last >= first
        2. origins = np.asarray(origins, dtype=int); first_day = origins + first; target_day = origins + last
        3. if any target_day > len(label) - 1: raise, naming the first such origin
        4. y[i] = label[first_day[i] : target_day[i] + 1].sum()     (+1: the end is inclusive)
           (or all at once: c = np.concatenate([[0.0], np.cumsum(label)]); y = c[target_day + 1] - c[first_day])
        5. label_available = target_day + label_delay
        6. return the dict (y as float, the three day arrays as int)

    Check by hand: label = np.arange(10.0) (day d has count d), origins [0, 2, 5], first 1, last 3, delay 7
        windows 1..3, 3..5, 6..8 -> y [6, 12, 21]
        first_day [1, 3, 6], target_day [3, 5, 8], label_available [10, 12, 15]
        origin 7 -> window 8..10 ends past day 9 -> ValueError
    """

    if first < 1:
        raise ValueError(f"'first' must be >= 1, got {first}")
    if last < first:
        raise ValueError(f"'last' must be >= 'first' ({first}), got {last}")

    origins = np.asarray(origins, dtype=int)
    first_day = origins + first
    target_day = origins + last

    max_day = len(label) - 1
    out_of_bounds = target_day > max_day
    if np.any(out_of_bounds):
        # Identify the first offending origin
        first_bad_idx = np.where(out_of_bounds)[0][0]
        bad_origin = int(origins[first_bad_idx])
        bad_target = int(target_day[first_bad_idx])
        raise ValueError(
            f"Window ends past the last day ({max_day}): "
            f"first bad origin is {bad_origin} with target_day={bad_target}"
        )

    label_arr = np.asarray(label, dtype=float)
    c = np.concatenate([[0.0], np.cumsum(label_arr)])
    y = c[target_day + 1] - c[first_day]

    label_available = target_day + int(label_delay)

    return {
        "y": y.astype(float),
        "first_day": first_day.astype(int),
        "target_day": target_day.astype(int),
        "label_available": label_available.astype(int),
    }

def split_by_window(samples, pretrain_mask):
    """
    Samples dict (with first_day and target_day), pre-train mask (364 bool) -> (pretrain dict, stream dict),
    same keys. A sample goes by its whole target window:
        pre-train  every window day is pre-train   -> pretrain_mask[target_day]   (the last day)
        stream     every window day is stream      -> not pretrain_mask[first_day] (the first day)
        dropped    the window straddles Aug -> Sep
    Why drop: a straddling window shares most of its days with pre-train windows. Scoring it in
    the stream would score the model on labels it was pre-trained on (a monthly window starting
    Aug 2 shares 29 of 30 days with the last pre-train window).
    The rule needs every pre-train day to come before every stream day: raise ValueError if
    pretrain_mask is not True on a prefix and False after it.
    For a one-day target (first_day == target_day) nothing is dropped: same result as split_samples.
    "channels" is a list, not one row per sample: copy it to both as is.

    Pseudo-code:
        1. if a True comes after a False in pretrain_mask: raise ValueError
        2. pre = pretrain_mask[samples["target_day"]]
        3. stream = ~pretrain_mask[samples["first_day"]]
        4. pick those rows from every array (as in split_samples), channels unchanged
        5. return (pre dict, stream dict)

    Check by hand: mask = 5 True then 5 False (days 0..9), 3-day windows with
        first_day [1, 2, 3, 4, 5, 6], target_day [3, 4, 5, 6, 7, 8]
        pre-train: target_day <= 4 -> rows 0, 1;  stream: first_day >= 5 -> rows 4, 5;  dropped: rows 2, 3
    """

    # 1. Validate that pretrain_mask is True on a prefix and False thereafter
    mask = np.asarray(pretrain_mask, dtype=bool)
    first_false = np.where(~mask)[0]
    if len(first_false) > 0 and np.any(mask[first_false[0]:]):
        bad_idx = int(first_false[0] + np.where(mask[first_false[0]:])[0][0])
        raise ValueError(
            f"pretrain_mask must be True on a prefix and False thereafter: "
            f"found True at day {bad_idx} after first False at day {int(first_false[0])}"
        )

    # 2. Pre-train: all window days must be pre-train (target_day is in pre-train)
    pre = mask[samples["target_day"]]

    # 3. Stream: all window days must be stream (first_day is NOT in pre-train)
    stream = ~mask[samples["first_day"]]

    # 4. Filter every array by those boolean masks; leave 'channels' unchanged
    pre_dict = {}
    stream_dict = {}

    for k, v in samples.items():
        if k == "channels":
            pre_dict[k] = list(v) if isinstance(v, list) else v
            stream_dict[k] = list(v) if isinstance(v, list) else v
        elif isinstance(v, np.ndarray):
            pre_dict[k] = v[pre]
            stream_dict[k] = v[stream]
        elif isinstance(v, list):
            pre_dict[k] = [item for item, m in zip(v, pre) if m]
            stream_dict[k] = [item for item, m in zip(v, stream) if m]
        else:
            arr = np.asarray(v)
            pre_dict[k] = arr[pre]
            stream_dict[k] = arr[stream]

    # 5. Return (pre dict, stream dict)
    return pre_dict, stream_dict


def target_samples(features, asof, label, first, last, lookback=config.LOOKBACK, label_delay=config.LABEL_DELAY):
    """
    Scaled feature table and as-of matrix, RAW daily label -> samples for one target (y in raw counts;
    scale it after the split with scale_target). X and origins come from make_samples with
    horizon = last, so every window fits inside the year; X does not depend on the target.
    """
    s = make_samples(features, asof, label, lookback, last, label_delay)
    s.update(window_labels(label, s["origin"], first, last, label_delay))
    return s


def scale_target(pre, stream, count_scale, days):
    """
    Pre-train and stream samples of one target (y in raw counts), the daily count scale
    (scaler["count"], fitted on pre-train days) and the window length -> (pre, stream, (mean, sd)).
    y is scaled in per-day units: (sum / days - daily mean) / daily SD, i.e. mean = days * daily mean
    and sd = days * daily SD. Returns copies: y is scaled, y_raw keeps the counts.

    Why not each target's own pre-train SD: summer sums of overlapping windows barely vary (monthly
    SD 10.7, where counting noise alone gives 26), which would put January's monthly sum 11 SDs
    above the summer mean. In per-day units every target, and the as-of input, sits near +1 in January.
    """
    m, s = days * float(count_scale[0]), days * float(count_scale[1])
    out = []
    for smp in (pre, stream):
        smp = dict(smp)
        smp["y_raw"] = smp["y"]
        smp["y"] = (smp["y"] - m) / s
        out.append(smp)
    return out[0], out[1], (m, s)
