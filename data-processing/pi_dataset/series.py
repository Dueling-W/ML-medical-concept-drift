"""
series.py -- daily composite-year series from the stays table.

    daily_count         final count per slot (P&I, or all-cause ICU admissions)
    census_at_noon      patients in the ICU at noon, per slot          (AI-written; optional feature)
    reporting_triangle  P&I admissions by admit slot x discharge delay
    asof_matrix         P&I count for day t-k as it was known on day t

Start from: forecast_feasibility.py  build_series, census_series.

Notation: s = admit slot, d = delay in days (admit -> hospital discharge), t = the day you
are standing on. A P&I admission on day s with delay d is known from day s + d onward.
"""
import numpy as np
import pandas as pd

import config
from composite_calendar import slot_index, DROPPED


def daily_count(stays, flag_col=None):
    """
    Stays table, optional boolean column name -> float array of 364 final counts.
        flag_col="pi"  -> final P&I ICU admissions per day
        flag_col=None  -> all-cause adult ICU admissions per day

    Pseudo-code:
        rows = stays if flag_col is None else stays[stays[flag_col]]
        slots = rows.admit_slot, without DROPPED (-1) rows
        return bincount(slots, minlength=N_SLOTS) as float

    Check by hand: daily_count(stays, "pi") equals the pi_adm column of
    results/feas_out/series_all.csv exactly (validate.check_totals tests this);
    summer (Jun-Aug) mean 22.10/day for era "all".
    """

    rows = stays if flag_col is None else stays[stays[flag_col]]
    slots = rows.loc[rows["admit_slot"] != DROPPED, "admit_slot"]
    return np.bincount(slots, minlength=config.N_SLOTS).astype(float)


def census_at_noon(stays):
    """
    Stays table -> float array of 364: ICU patients present at 12:00 on each day.

    A stay covers every noon from the first noon at or after INTIME up to OUTTIME.
    Each covered day is mapped to its own slot, so a stay spanning ISO week 53 loses those
    days only. Same rule as the feasibility census_series (stays capped at 365 noons).
    """
    first = stays["INTIME"].dt.floor("D") + pd.Timedelta(hours=12)
    first = first.where(first >= stays["INTIME"], first + pd.Timedelta(days=1))
    n_noons = ((stays["OUTTIME"] - first).dt.total_seconds() // 86400 + 1)
    n_noons = n_noons.fillna(0).clip(lower=0, upper=365).astype(int).to_numpy()
    if n_noons.sum() == 0:
        return np.zeros(config.N_SLOTS)

    # One row per (stay, noon): repeat each first noon n times and add 0, 1, 2, ... days.
    starts = np.repeat(first.to_numpy(), n_noons)
    offsets = np.arange(n_noons.sum()) - np.repeat(np.cumsum(n_noons) - n_noons, n_noons)
    noons = pd.Series(starts + offsets.astype("timedelta64[D]"))

    slots = slot_index(noons)
    return np.bincount(slots[slots != DROPPED], minlength=config.N_SLOTS).astype(float)


def reporting_triangle(pi_stays, max_delay=config.MAX_DELAY):
    """
    P&I stays only, max delay D -> int array (364, D+1).
    n[s, d] = number of P&I admissions on slot s discharged d days later.
    Delays above D go in the last column, so every row still sums to the final count.

    Pseudo-code:
        rows = pi_stays without DROPPED admit_slot
        d = clip(rows.delay_days, 0, max_delay)
        tri = zeros((N_SLOTS, max_delay + 1), int)
        add.at(tri, (rows.admit_slot, d), 1)          # np.add.at handles repeated (s, d) pairs
        return tri

    Check by hand:
        tri.sum(axis=1) == daily_count(stays, "pi")          (row total = final count)
        tri.sum(axis=0) / tri.sum() matches the delay table in config.py
            (cumulative share known after 7 days ~0.37, after 30 days ~0.91)

    The truncated label from config (count known LABEL_DELAY days later) is
        tri[:, :LABEL_DELAY + 1].sum(axis=1)
    which needs max_delay >= LABEL_DELAY.
    """
    rows = pi_stays[pi_stays["admit_slot"] != DROPPED]
    d = np.clip(rows["delay_days"], 0, max_delay)
    tri = np.zeros((config.N_SLOTS, max_delay+1)).astype(int)
    np.add.at(tri, (rows["admit_slot"], d), 1)

    return tri

def identification_triangle(final, delay=config.IDENTIFICATION_DELAY, max_delay=config.MAX_DELAY):
    """
    Final daily counts (364), identification delay -> int array (364, max_delay+1), the triangle
    for the "identification" delay model (config decision 1b): every P&I admission on day s
    becomes known exactly `delay` days later, so tri[s, delay] = final[s] and all else is 0.

    Plugging it into asof_matrix / label_series / the checks gives, with no other change:
        asof[t, k] = final[t-k] if k >= delay else 0
        label_series(tri, delay, truncate=True) = final count
    Check: tri.sum(axis=1) == final.
    """
    assert 0 <= delay <= max_delay, f"delay {delay} outside 0..{max_delay}"
    final = np.asarray(final)
    assert np.allclose(final, np.round(final)) and (final >= 0).all(), "final counts must be whole, >= 0"
    tri = np.zeros((len(final), max_delay + 1), dtype=int)
    tri[:, delay] = np.round(final).astype(int)
    return tri


def asof_matrix(triangle, lookback=config.LOOKBACK):
    """
    Triangle (364, D+1), L -> float array (364, L).
    asof[t, k] = P&I count for day t-k as known on day t
               = admissions on day s = t-k whose delay d <= k
               = sum(triangle[t-k, 0 : min(k, D) + 1])
    NaN where t-k < 0 (before slot 0: no wrap into late May, see config.WRAP_LOOKBACK).

    k = 0 is today (almost nothing known yet), k = L-1 is the oldest day in the window.
    make_samples reads row t to build the window for origin t: asof[t, ::-1] is that window in
    time order (oldest first).

    Pseudo-code:
        known = cumsum(triangle, axis=1)              # known[s, j] = count for day s known j days later
        D = triangle.shape[1] - 1
        asof = full((N_SLOTS, L), nan)
        for k in 0..L-1:
            s = arange(N_SLOTS) - k                   # the day being looked back at
            valid = s >= 0
            asof[valid, k] = known[s[valid], min(k, D)]
        return asof

    Check by hand (validate.check_asof tests these):
        asof <= final count for that day, everywhere          (never above final)
        asof[t, k] == final[t-k] whenever k >= D               (complete once the delay has passed)
        column means rise with k: col 0 ~0.7% of final, col 7 ~37%, col 13 ~62%
        tests/: 3 P&I admissions on day 10 with delays 2, 5, 9 ->
                asof[12,2]=1, asof[13,3]=1, asof[15,5]=2, asof[19,9]=3, asof[11,1]=0
    """

    known = np.cumsum(triangle, axis=1)
    D = triangle.shape[1] - 1
    asof = np.full((config.N_SLOTS, lookback), np.nan)
    for k in range(0, lookback):
        s = np.arange(config.N_SLOTS) - k 
        valid = s >= 0 
        asof[valid, k] = known[s[valid], min(k, D)]

    return asof
