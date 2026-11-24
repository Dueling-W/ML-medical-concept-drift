"""
drift.py -- the drift detectors (KSWIN, CUSUM), what they watch, and the retraining policies.

Each stream day t, run_stream does, in this order:
    v     = monitor_value(ds, t, mode, lag, forecasts)        one value, or None if none that day
    alarm = detector.update(v) if v is not None else False
    if policy.should_update(t, alarm): fine-tune (unless the window is unchanged)

A policy answers one question per day, so run_stream never needs to know the condition.
should_update must be called once for every stream day, in order (the triggered policy counts days).

    You write:  monitor_value, StaticPolicy, MonthlyPolicy, ConstantPolicy, TriggeredPolicy
    AI wrote:   KSWIN (lifted from feasability_reports/forecast_feasibility.py), CUSUM (Week 7),
                make_detector, MatchedBudgetPolicy, make_policy
    config_train.DETECTOR picks the detector ("cusum" since Week 7 Task 2; "kswin" before).

Run `python temporal_models/drift.py` for your toy tests (TODO until filled in) and the KSWIN checks.
"""
import collections

import numpy as np
from scipy.stats import ks_2samp
import pandas as pd

import config_train as cfg
import data_io


# ----------------------------------------------------------------------------- KSWIN (AI, lifted)
class KSWIN:
    """
    Minimal KSWIN (Raab et al. 2020), same rule as river's and the feasibility script:
    keep the last window_size values; once full, compare the newest stat_size values against
    stat_size values sampled from the older part with a two-sample KS test. Drift if p <= alpha
    and D > 0.1; on drift, keep only the newest stat_size values and refill.
    """

    def __init__(self, window_size=60, stat_size=14, alpha=0.005, seed=0):
        assert window_size >= 2 * stat_size, "window_size must be at least 2 * stat_size"
        self.alpha, self.ws, self.ss = alpha, window_size, stat_size
        self.rng = np.random.default_rng(seed)
        self.w = []
        self.n_seen = 0
        self.last_d, self.last_p = np.nan, np.nan       # last test result, for the alarm log

    def update(self, x):
        self.n_seen += 1
        self.w.append(float(x))
        if len(self.w) > self.ws:
            self.w.pop(0)
        if len(self.w) < self.ws:
            self.last_d, self.last_p = np.nan, np.nan
            return False
        arr = np.asarray(self.w)
        recent, older = arr[-self.ss:], arr[:-self.ss]
        d, p = ks_2samp(self.rng.choice(older, self.ss, replace=False), recent, method="asymp")
        self.last_d, self.last_p = float(d), float(p)
        if p <= self.alpha and d > 0.1:
            self.w = self.w[-self.ss:]
            return True
        return False


    def warm_up(self, values):
        """Feed pre-stream values; returns the indices (into values) that raised an alarm."""
        return [i for i, v in enumerate(values) if self.update(v)]


# ----------------------------------------------------------------------------- CUSUM (AI, 2026-11-17)
class CUSUM:
    """
    Two-sided CUSUM (Page 1954) on standardized values, for slow mean shifts that KS tests see late.
    warm_up(values) sets the reference mean and SD (the summer); then each value z = (x - mean) / sd
    updates   up   = max(0, up   + z - k)      (rise)
              down = max(0, down - z - k)      (fall)
    and an alarm is raised when either passes h. After an alarm both sums restart at 0 and the next
    rearm_days values become the new reference mean (the SD stays the warm-up SD); no alarm can be
    raised while they are collected. Without that, a level that stays high (all winter) would alarm
    again every few days. Deterministic: seed is accepted only to match KSWIN's interface.

    k  allowance in SDs: shifts smaller than k are ignored (0.5 targets a 1-SD shift)
    h  threshold: higher = fewer false alarms, later detection
    """

    def __init__(self, k=0.5, h=8.0, rearm_days=28, seed=0):
        self.k, self.h, self.rearm = float(k), float(h), int(rearm_days)
        self.mean, self.sd = None, None
        self.up = self.down = 0.0
        self.collect = []                   # values for the new reference after an alarm
        self.collecting = False
        self.n_seen = 0
        self.last_d, self.last_p = np.nan, np.nan       # last_d = larger of the two sums (for the alarm log)
        self.last_dir = None                            # "up" or "down" for the last alarm

    def warm_up(self, values):
        v = np.asarray(values, dtype=float)
        if len(v) < 2:
            raise ValueError("CUSUM needs at least 2 warm-up values")
        self.mean, self.sd = float(v.mean()), float(v.std()) or 1.0
        self.n_seen += len(v)
        return []

    def update(self, x):
        if self.mean is None:
            raise RuntimeError("call warm_up before update")
        self.n_seen += 1
        x = float(x)
        if self.collecting:
            self.collect.append(x)
            if len(self.collect) >= self.rearm:
                self.mean, self.collect, self.collecting = float(np.mean(self.collect)), [], False
            return False
        z = (x - self.mean) / self.sd
        self.up = max(0.0, self.up + z - self.k)
        self.down = max(0.0, self.down - z - self.k)
        self.last_d = max(self.up, self.down)
        if self.last_d > self.h:
            self.last_dir = "up" if self.up > self.h else "down"
            self.up = self.down = 0.0
            self.collecting = self.rearm > 0
            return True
        return False


DETECTORS = {"kswin": KSWIN, "cusum": CUSUM}


# ----------------------------------------------------------------------------- monitor (you)
def monitor_value(ds, t, mode=cfg.MONITOR, lag=cfg.MONITOR_LAG, forecasts=None):
    """
    Dataset, day t -> the one value KSWIN sees on day t (a float in counts), or None.

    Uses ds["pool"] (summer + gap + stream samples, one per origin) and ds["input_scaler"].
    Every value must be known on day t.

    mode "asof":  the P&I count of day t - lag, as known on day t. Always a value.

    mode "label": the label that arrives today, i.e. the pool row with label_available == t.

    mode "error": |forecast - label| for the label that arrives today.
    """

    pool = ds["pool"]

    if mode == "asof":

        origins = pool["origin"]
        matches = np.where(origins == t)[0]
        if len(matches) == 0:
            return None
        idx = matches[0]

        X = pool["X"]
        timestep_idx = X.shape[1] - 1 - lag
        scaled_val = X[idx, timestep_idx, 0]

        count_val = data_io.to_counts(scaled_val, ds["input_scaler"])
        return float(count_val)

    elif mode == "label":
        
        label_avail = pool["label_available"]
        matches = np.where(label_avail == t)[0]
        if len(matches) == 0:
            return None

        idx = matches[0]
        return float(pool["y_raw"][idx])

    elif mode == "error":
        label_avail = pool["label_available"]
        matches = np.where(label_avail == t)[0]
        if len(matches) == 0:
            return None

        idx = matches[0]
        origin_val = int(pool["origin"][idx])

        if forecasts is None or origin_val not in forecasts:
            return None

        return float(abs(forecasts[origin_val] - pool["y_raw"][idx]))

    else:
        raise TypeError(
            f"'mode' must be one of [asof, error, label], got {mode} instead."
        )


# ----------------------------------------------------------------------------- policies (you)
class StaticPolicy:
    """Never fine-tunes. Pseudo-code: should_update returns False."""
    name = "static"

    def should_update(self, t, alarm, err=None):
        return False


class MonthlyPolicy:
    """
    Fine-tunes on the first day of each month inside the stream.
    """
    name = "monthly"

    def __init__(self, slot_month):
        self.slot_month = slot_month 

    def should_update(self, t, alarm, err=None):

        if(self.slot_month[t] != self.slot_month[t - 1]): # fire only when current slot_month is different from prior
            return True 
        else:
            return False


class ConstantPolicy:
    """
    Fine-tunes every `every` days, starting on first_day.
    """
    name = "constant"

    def __init__(self, first_day, every=cfg.CONSTANT_EVERY):
        self.first_day = first_day 
        self.every = every 

    def should_update(self, t, alarm, err=None):

        if t < self.first_day:
            return False 

        if (t - self.first_day) % self.every == 0: 
            return True 
        else:
            return False


class TriggeredPolicy:
    """
    Three states: watching -> (alarm) -> adapting -> (M updates) -> cooldown -> (C days) -> watching.

        watching:  no training; an alarm starts an episode
        adapting:  fine-tune `delay` days after the alarm, then every k days, M updates in all;
                   alarms ignored (also while waiting out the delay)
        cooldown:  the C days after the last update; alarms ignored
    """
    name = "triggered"

    def __init__(self, every_k=cfg.EPISODE["every_k"], updates=cfg.EPISODE["updates"],
                 cooldown=cfg.EPISODE["cooldown"], delay=cfg.EPISODE["delay"], 
                 err_window = cfg.EPISODE["err_window"], rec_thresh=cfg.EPISODE["rec_thresh"]):
        self.every_k = every_k
        self.updates = updates
        self.cooldown = cooldown
        self.delay = delay
        self.state = "watching"
        self.episodes = 0 
        self.next_update = None 
        self.cooldown_until = None
        self.done = 0
        self.err_window = err_window
        self.rec_thresh = rec_thresh
        self.err_buf = collections.deque(maxlen=err_window)

    def should_update(self, t, alarm, err=None):

        # append error if available (always)
        if err is not None:
            self.err_buf.append(err)

        if self.state == "cooldown" and t > self.cooldown_until: 
            self.state = "watching"
        if self.state == "watching" and alarm:
            self.state = "adapting" 
            self.done = 0
            self.next_update = t + self.delay
            self.episodes += 1
        if self.state == "adapting" and t == self.next_update:
            rolling_mae = float(np.mean(self.err_buf)) if len(self.err_buf) > 0 else np.inf
            if self.done > 0 and self.rec_thresh is not None and rolling_mae <= self.rec_thresh:
                self.state = "cooldown"
                self.cooldown_until = t + self.cooldown
                return False
            
            self.done += 1
            self.next_update = t + self.every_k

            if self.done == self.updates: 
                self.state = "cooldown"
                self.cooldown_until = t + self.cooldown
            return True 
        return False


# ----------------------------------------------------------------------------- AI helpers
class MatchedBudgetPolicy:
    """The triggered run's update count, spaced evenly from first_day to last_day (Week 6)."""
    name = "matched_budget"

    def __init__(self, n_updates, first_day, last_day):
        days = np.round(np.linspace(first_day, last_day, n_updates)) if n_updates > 0 else []
        self.days = set(int(d) for d in days)
        assert len(self.days) == n_updates, f"{n_updates} updates do not fit in {first_day}..{last_day}"

    def should_update(self, t, alarm, err=None):
        return t in self.days


def stream_days(ds):
    """The stream days t (origins of the stream samples), in order."""
    return ds["stream"]["origin"]


def make_policy(name, ds, n_updates=None):
    """Condition name -> a new policy object (one per run, so no state is shared)."""
    days = stream_days(ds)
    if name == "static":
        return StaticPolicy()
    if name == "monthly":
        return MonthlyPolicy(ds["slot_month"])
    if name == "constant":
        return ConstantPolicy(int(days[0]), cfg.CONSTANT_EVERY)
    if name == "triggered":
        return TriggeredPolicy(**cfg.EPISODE)
    if name == "matched_budget":
        assert n_updates is not None, "matched_budget needs the triggered run's update count"
        return MatchedBudgetPolicy(n_updates, int(days[0]), int(days[-1]))
    raise ValueError(f"unknown condition {name!r}")


def make_detector(ds, seed, mode=cfg.MONITOR, lag=cfg.MONITOR_LAG, kswin_cfg=cfg.KSWIN, monitor=None,
                  kind=cfg.DETECTOR, cusum_cfg=cfg.CUSUM):
    """
    New detector of `kind` ("kswin" with kswin_cfg, "cusum" with cusum_cfg), warmed up on the summer
    days (origins before the stream), as in design step 4.
    Returns (detector, warmup_alarms): alarms in summer are returned for the log, not acted on.
        KSWIN  reads each summer value in turn (an alarm resets its window, as in the stream)
        CUSUM  takes the summer values as its reference mean and SD (it never alarms in warm-up)
    For mode "error" summer gives no values (nothing was forecast): KSWIN starts cold; CUSUM needs a
    reference, so it raises. monitor defaults to monitor_value; the checks pass a reference copy.
    """
    monitor_value_fn = monitor or monitor_value
    first = int(stream_days(ds)[0])
    days = range(int(ds["pool"]["origin"][0]), first)
    values = [(t, monitor_value_fn(ds, t, mode, lag, forecasts={})) for t in days]
    values = [(t, v) for t, v in values if v is not None]
    if kind == "kswin":
        det = KSWIN(**kswin_cfg, seed=seed)
        return det, [t for t, v in values if det.update(v)]
    if kind == "cusum":
        if len(values) < 2:
            raise ValueError(f"CUSUM needs summer monitor values for its reference; mode {mode!r} gives {len(values)}")
        det = CUSUM(**cusum_cfg, seed=seed)
        det.warm_up([v for _, v in values])
        return det, []
    raise ValueError(f"unknown detector {kind!r}, expected one of {list(DETECTORS)}")