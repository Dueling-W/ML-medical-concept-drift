"""
drift.py -- the KSWIN drift detector, what it watches, and the retraining policies.

Each stream day t, run_stream does, in this order:
    v     = monitor_value(ds, t, mode, lag, forecasts)        one value, or None if none that day
    alarm = detector.update(v) if v is not None else False
    if policy.should_update(t, alarm): fine-tune (unless the window is unchanged)

A policy answers one question per day, so run_stream never needs to know the condition.
should_update must be called once for every stream day, in order (the triggered policy counts days).

    You write:  monitor_value, StaticPolicy, MonthlyPolicy, ConstantPolicy, TriggeredPolicy
    AI wrote:   KSWIN (lifted from feasability_reports/forecast_feasibility.py), make_detector,
                MatchedBudgetPolicy, make_policy

Run `python temporal_models/drift.py` for your toy tests (TODO until filled in) and the KSWIN checks.
"""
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

    def should_update(self, t, alarm):
        return False


class MonthlyPolicy:
    """
    Fine-tunes on the first day of each month inside the stream.
    """
    name = "monthly"

    def __init__(self, slot_month):
        self.slot_month = slot_month 

    def should_update(self, t, alarm):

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

    def should_update(self, t, alarm):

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
                 cooldown=cfg.EPISODE["cooldown"], delay=cfg.EPISODE["delay"]):
        self.every_k = every_k
        self.updates = updates
        self.cooldown = cooldown
        self.delay = delay
        self.state = "watching"
        self.episodes = 0 
        self.next_update = None 
        self.cooldown_until = None
        self.done = 0

    def should_update(self, t, alarm):

        if self.state == "cooldown" and t > self.cooldown_until: 
            self.state = "watching"
        if self.state == "watching" and alarm:
            self.state = "adapting" 
            self.done = 0
            self.next_update = t + self.delay
            self.episodes += 1
        if self.state == "adapting" and t == self.next_update:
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

    def should_update(self, t, alarm):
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


def make_detector(ds, seed, mode=cfg.MONITOR, lag=cfg.MONITOR_LAG, kswin_cfg=cfg.KSWIN, monitor=None):
    """
    New KSWIN, warmed up on the summer days (origins before the stream), as in design step 4.
    Returns (detector, warmup_alarms): alarms in summer are returned for the log, not acted on.
    For mode "error" summer gives no values (nothing was forecast), so the detector starts cold.
    monitor defaults to monitor_value; the checks pass a reference copy.
    """
    monitor_value_fn = monitor or monitor_value
    det = KSWIN(**kswin_cfg, seed=seed)
    first = int(stream_days(ds)[0])
    warm_alarms = []
    for t in range(int(ds["pool"]["origin"][0]), first):
        v = monitor_value_fn(ds, t, mode, lag, forecasts={})
        if v is not None and det.update(v):
            warm_alarms.append(t)
    return det, warm_alarms