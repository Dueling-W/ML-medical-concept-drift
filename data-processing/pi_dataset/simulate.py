"""
simulate.py -- re-date P&I stays along the ILINet trend, keeping what MIMIC's date shift preserves.

MIMIC shifts every patient's dates, keeping the season and the weekday. So the composite year's
season totals and its season x weekday counts are trusted; the day within the season is not.
This module moves each P&I stay to another day of the SAME season and the SAME weekday, drawn
in proportion to a smooth trend built from ILINet (config.SIMULATION has the full rule).

    season_labels     (given) month of each slot -> season 0..3
    season_midpoints  (given) center slot of each season, measured around the year (MAM wraps)
    daily_ili         (given) 52 weekly %ILI values -> 364 daily values, linear between Thursdays
    fit_trend         (you write) a, b of the trend a + b * %ILI from the season totals
    smooth_scale      (you write) per-day scale k, linear between season midpoints, exact totals
    reassign_slots    (you write) new slot per P&I stay within its season x weekday cell
    shift_days        (given) days to move each timestamp so it lands on its new slot (weekday kept)
    simulate_pi_stays (given) runs the above on the stays table, and moves the stays' timestamps

Why the scale k: a + b * %ILI alone does not reproduce the four season totals (MIMIC's fall has
fewer P&I cases per day than its summer while ILINet rises). One constant per season would fix
the totals but leave a step at each season boundary (-7% on Sep 1); a k that changes linearly
between season midpoints fixes the totals with no step.

Tests: tests/test_simulate.py
"""
import numpy as np
import pandas as pd

import config
from composite_calendar import DROPPED, slot_index, slot_reference


# ----------------------------------------------------------------------------- given
def season_labels(months, seasons=config.SIMULATION["seasons"]):
    """Month per slot (1..12) -> int array, season index 0..len(seasons)-1 (JJA, SON, DJF, MAM)."""
    months = np.asarray(months)
    out = np.full(len(months), -1)
    for i, ms in enumerate(seasons):
        out[np.isin(months, ms)] = i
    assert (out >= 0).all(), "a month is in no season"
    return out


def season_midpoints(season):
    """
    Season label per day (length n, each season one contiguous arc of the circular year)
    -> float array, center of each season as a day position in [0, n).
    Uses the circular mean, so a season that wraps past the end (MAM: slots 0-3 and Mar-May) is
    centered correctly. [0,0,0,0,1,1,1,1] -> [1.5, 5.5];  [1,0,0,0,0,1,1,1] -> [2.5, 6.5]
    """
    season = np.asarray(season)
    n = len(season)
    angle = 2 * np.pi * np.arange(n) / n
    out = []
    for s in range(season.max() + 1):
        a = angle[season == s]
        mean = np.arctan2(np.sin(a).mean(), np.cos(a).mean())
        out.append((mean % (2 * np.pi)) * n / (2 * np.pi))
    return np.array(out)


def daily_ili(weekly):
    """
    Weekly values in composite order (52; week w = slots 7w..7w+6) -> 7 * 52 daily values.
    Week w's value sits on its Thursday (slot 7w + 3); days in between are linear, wrapping
    around the year. Avoids a step every Monday. [1, 2] -> day 3 = 1, day 10 = 2, day 0 = 1 + 3/7 (3 days from day 3, 4 from day -4).
    """
    weekly = np.asarray(weekly, float)
    n = 7 * len(weekly)
    knots = np.arange(len(weekly)) * 7 + 3
    return np.interp(np.arange(n), np.r_[knots - n, knots, knots + n], np.r_[weekly, weekly, weekly])


# ----------------------------------------------------------------------------- you write
def fit_trend(ili, season, totals):
    """
    Daily %ILI (n), season label per day (n), true P&I total per season (S)
    -> (a, b) floats: least squares fit of  totals[s] ~ sum over days d of season s of (a + b * ili[d]).
    Raise ValueError if a <= 0 or b < 0 (the trend must be positive and rise with %ILI).

    Only the ratio b / a matters downstream (smooth_scale sets the level); it sets how much
    steeper the P&I trend is in a high-%ILI week than in a summer week.

    Pseudo-code:
        1. for each season s: n_s = number of days in s, I_s = sum of ili over those days
        2. A = S x 2 matrix with rows [n_s, I_s]
        3. (a, b) = np.linalg.lstsq(A, totals, rcond=None)[0]
        4. check a > 0 and b >= 0, else raise
        5. return float(a), float(b)

    Check by hand:
        ili [1, 1, 3, 3], season [0, 0, 1, 1], totals [6, 10]
            2a + 2b = 6, 2a + 6b = 10  -> (2, 1)
        ili [0, 0, 1, 1, 2, 2], season [0, 0, 1, 1, 2, 2], totals [4, 6, 9]   (3 seasons, not exact)
            -> (1.9167, 1.25)
        ili [3, 3, 1, 1], totals [6, 10]  -> b = -1 -> ValueError
    Real data (median ILINet, era "all"): a ~ 19.6, b ~ 5.0
    """

    # conversions
    ili_arr = np.asarray(ili, dtype=float)
    season_arr = np.asarray(season, dtype=int)
    totals_arr = np.asarray(totals, dtype=float)

    S = len(totals_arr)
    if ili_arr.shape != season_arr.shape:
        raise ValueError(
            f"ili and season must have the same shape, got {ili_arr.shape} and {season_arr.shape}."
        )
    
    if np.any((season_arr < 0) | (season_arr >= S)):
        raise ValueError(f"season labels must be integers in 0..{S - 1}.")

    # num days in season and ili over those days 
    n_s = np.bincount(season_arr, minlength=S).astype(float)
    I_s = np.bincount(season_arr, weights=ili_arr, minlength=S)

    # design matrix for lstsq
    A = np.column_stack([n_s, I_s])

    # solve for the coefficients
    a, b = np.linalg.lstsq(A, totals_arr, rcond=None)[0]

    # validate parameters
    if a <= 0 or b < 0:
        raise ValueError(
            f"Invalid trend parameters (require a > 0 and b >= 0): got a={a:.6g}, b={b:.6g}."
        )

    return float(a), float(b)


def smooth_scale(trend, season, totals, midpoints):
    """
    Trend per day (n, positive), season label per day (n), totals (S), season midpoints (S, from
    season_midpoints) -> k (n floats), linear between the season midpoints (around the circular
    year), with its values at the midpoints solved so that for every season s
        sum over days d of season s of k[d] * trend[d] == totals[s].
    Raise ValueError if any k[d] <= 0.

    k is a weighted sum of S "hat" functions, one per knot (the sorted midpoints): phi_j is 1 at
    knot j, 0 at the other knots, linear in between, so k = sum_j c_j * phi_j. The season totals
    are linear in the c_j:
        sum_{d in s} k[d] trend[d] = sum_j c_j * M[s, j],   M[s, j] = sum_{d in s} phi_j[d] trend[d]
    which hat belongs to which season does not matter: the S hats span the same piecewise-linear
    curves either way, and the solve picks the one with the right totals.
    """


    trend_arr = np.asarray(trend, dtype=float)
    season_arr = np.asarray(season, dtype=int)
    totals_arr = np.asarray(totals, dtype=float)
    midpoints_arr = np.asarray(midpoints, dtype=float)

    # 1. Extract series length n, season count S, and day grid x = 0..n-1
    n = len(trend_arr)
    S = len(totals_arr)
    x = np.arange(n, dtype=float)

    if trend_arr.shape != season_arr.shape:
        raise ValueError(
            f"trend and season must have the same shape, got {trend_arr.shape} and {season_arr.shape}."
        )
    if len(midpoints_arr) != S:
        raise ValueError(
            f"midpoints must have length S={S}, got {len(midpoints_arr)}."
        )
    if np.any(trend_arr <= 0):
        raise ValueError("All daily trend values must be strictly positive.")

    # 2. Sort midpoint knots in ascending order (required by np.interp)
    kx = np.sort(midpoints_arr)
    x_wrap = np.concatenate([kx - n, kx, kx + n])

    # 3. Build S periodic "hat" basis functions phi_j (shape: S x n)
    Phi = np.zeros((S, n), dtype=float)
    for j in range(S):
        e = np.zeros(S, dtype=float)
        e[j] = 1.0
        y_wrap = np.concatenate([e, e, e])
        Phi[j] = np.interp(x, x_wrap, y_wrap)

    # 4. Assemble the S x S linear system matrix M[s, j] = sum_{d in s} phi_j[d] * trend[d]
    M = np.zeros((S, S), dtype=float)
    for j in range(S):
        M[:, j] = np.bincount(season_arr, weights=Phi[j] * trend_arr, minlength=S)

    # 5. Solve M @ c = totals for the knot weights c
    c = np.linalg.solve(M, totals_arr)

    # 6. Combine hat functions into the daily scaling curve k and validate positivity
    k = c @ Phi
    if np.any(k <= 0):
        bad_day = int(np.where(k <= 0)[0][0])
        raise ValueError(
            f"Scaling curve k must be strictly positive everywhere: "
            f"got k[{bad_day}]={k[bad_day]:.6g}."
        )

    return k.astype(float)


def reassign_slots(slots, season, weekday, weights, rng):
    """
    Admit slot per P&I stay (m ints; DROPPED = -1 for ISO week 53), season label per day (n),
    weekday per day (n, 0 = Mon), weight per day (n, >= 0), numpy Generator
    -> new slot per stay (m ints). The input array is not changed.

    A stay on a day of season s and weekday w moves to a day drawn from ALL days of season s with
    weekday w (its "cell", ~13 days), with probability weights[day] / sum of the cell's weights.
    It may land on its own day. DROPPED stays stay DROPPED. Raise ValueError if a cell that holds
    stays has zero total weight. The same rng seed must give the same result.

    Pseudo-code:
        1. out = copy of slots
        2. for s in seasons, for w in 0..6:
              days = slots (day indices) with season s and weekday w
              idx  = positions of stays whose slot is in days       (np.isin)
              if no stays: continue
              p = weights[days] / sum;  raise if the sum is 0
              out[idx] = rng.choice(days, size=len(idx), p=p)
        3. return out

    Check by hand: 14 days, season all 0, weekday = day % 7, weights 1 except day 7 = 0
        slots [0, 7, 7, 1, -1]  -> [0, 0, 0, 1 or 8, -1]  (the Mondays 0 and 7 all go to day 0)
    """
    slots_arr = np.asarray(slots, dtype=int)
    season_arr = np.asarray(season)
    weekday_arr = np.asarray(weekday, dtype=int)
    weights_arr = np.asarray(weights, dtype=float)

    n = len(season_arr)
    if weekday_arr.shape != (n,) or weights_arr.shape != (n,):
        raise ValueError(
            f"season, weekday, and weights must all have length {n}, "
            f"got {season_arr.shape}, {weekday_arr.shape}, and {weights_arr.shape}."
        )
    if np.any(weights_arr < 0):
        raise ValueError("Daily weights must be non-negative (>= 0).")
    if np.any((slots_arr < -1) | (slots_arr >= n)):
        raise ValueError(f"slots must be -1 (DROPPED) or valid day indices in 0..{n - 1}.")

    out = slots_arr.copy()

    for s in np.unique(season_arr):
        for w in range(7):
            # All calendar day indices belonging to season s and weekday w
            days = np.where((season_arr == s) & (weekday_arr == w))[0]
            if len(days) == 0:
                continue

            # Positions of stays currently assigned to any day in this cell
            idx = np.where(np.isin(slots_arr, days))[0]
            if len(idx) == 0:
                continue

            # Compute normalized sampling probabilities from daily weights
            cell_weights = weights_arr[days]
            total_weight = float(cell_weights.sum())
            if total_weight <= 0.0:
                raise ValueError(
                    f"Cell (season={s}, weekday={w}) holds {len(idx)} stay(s) "
                    f"but has zero total weight."
                )

            p = cell_weights / total_weight

            # Draw replacement slots with replacement according to cell weights
            out[idx] = rng.choice(days, size=len(idx), p=p)

    return out


# ----------------------------------------------------------------------------- given
def shift_days(times, new_slots):
    """
    Timestamps (m, real MIMIC dates), target slot per timestamp (m) -> int array (m): days to add
    so that slot_index(time + days) == target. A multiple of 7 (the weekday is kept), moving the
    short way around the composite year (a MAM stay can go from late May back to March), and
    skipping ISO week 53 as the composite calendar does: a move across New Year in a 53-week
    year (2004, 2009) takes one extra week. Timestamps on DROPPED slots must keep DROPPED (0 days).
    Raises ValueError if a target cannot be reached.

        2005-01-10 (Mon, ISO 2005 week 2), target = slot of ISO week 51, Monday
            -> -28 days = 2004-12-13 (3 composite weeks back, 2 -> 1 -> 52 -> 51, plus 2004's week 53)
    """
    times = pd.Series(pd.to_datetime(pd.Series(times)).to_numpy())
    new_slots = np.asarray(new_slots, dtype=int)
    old = slot_index(times)
    if ((old == DROPPED) != (new_slots == DROPPED)).any():
        raise ValueError("a DROPPED timestamp must keep DROPPED, and only those")
    n = config.N_SLOTS
    days = np.where(old == DROPPED, 0, (new_slots - old + n // 2) % n - n // 2)
    if (days % 7 != 0).any():
        raise ValueError("a target slot is on another weekday")
    for _ in range(2):                     # at most one ISO week 53 lies within half a year
        landed = slot_index(times + pd.to_timedelta(days, unit="D"))
        off = landed != new_slots
        if not off.any():
            return days
        days = np.where(off, days + 7 * np.sign(days), days)
    raise ValueError(f"{int(off.sum())} timestamps could not be moved onto their target slot")


def simulate_pi_stays(stays, weekly_clim, seed=config.SIMULATION["seed"]):
    """
    Stays table (cohort.build_stays), 52 weekly %ILI values in composite order
    (io_external.composite_order(...)["pct_ili"]) -> (stays copy, info).

    The copy has P&I stays' admit_slot replaced by the simulated slot; the original is kept in
    admit_slot_orig. Each moved stay's INTIME, OUTTIME and DISCHTIME move by the same whole number
    of weeks (column shift_days; originals in INTIME_orig), so length of stay, delay_days and time
    of day are unchanged and every feature built from the stays (all-cause admissions, census at
    noon, patient-level daily means) follows the new date. Non-P&I stays are unchanged.
    info: a, b, ili (364), k (364), trend = k * (a + b * ili) = expected P&I per day before the
    weekday effect, totals per season, seed.
    """
    ref = slot_reference()
    season = season_labels(ref["month"].to_numpy())
    weekday = ref["weekday"].to_numpy()
    ili = daily_ili(weekly_clim)
    if len(ili) != config.N_SLOTS:
        raise ValueError(f"expected 52 weekly values, got {len(weekly_clim)}")

    pi = stays["pi"].to_numpy(dtype=bool)
    slots = stays.loc[pi, "admit_slot"].to_numpy(dtype=int)
    kept = slots[slots != DROPPED]
    totals = np.bincount(season[kept], minlength=len(config.SIMULATION["seasons"])).astype(float)

    a, b = fit_trend(ili, season, totals)
    k = smooth_scale(a + b * ili, season, totals, season_midpoints(season))
    trend = k * (a + b * ili)
    new = reassign_slots(slots, season, weekday, trend, np.random.default_rng(seed))

    out = stays.copy()
    out["admit_slot_orig"] = out["admit_slot"]
    out.loc[pi, "admit_slot"] = new
    out["INTIME_orig"] = out["INTIME"]
    out["shift_days"] = 0
    out.loc[pi, "shift_days"] = shift_days(stays.loc[pi, "INTIME"], new)
    delta = pd.to_timedelta(out["shift_days"], unit="D")
    for col in ("INTIME", "OUTTIME", "DISCHTIME"):
        out[col] = out[col] + delta
    info = {"a": a, "b": b, "ili": ili, "k": k, "trend": trend, "totals": totals, "seed": seed}
    return out, info
