"""
composite_calendar.py -- the composite year: 364 slots = 52 ISO weeks x 7 weekdays.

Slot 0 = Monday of ISO week 22 (May 28 in the 2001-02 reference year). Pooling by ISO week
keeps the weekday cycle; ISO week 53 (about 1 year in 6) is dropped rather than folded into 52.

Start from: forecast_feasibility.py  _slot_reference, slot_index, PRE_END.
"""
import numpy as np
import pandas as pd
from datetime import date
import config

DROPPED = -1          # slot value for timestamps that have no slot (NaT, ISO week 53)


def slot_reference():
    """
    One row per slot -> DataFrame with columns:
        slot (0..363), date (reference-year date), month, iso_week, weekday (0 = Monday)
    """

    rows = []
    for rel in range(0, 52):
        week = (rel + config.FIRST_ISO_WEEK - 1) % 52 + 1
        year = 2001 if week >= config.FIRST_ISO_WEEK else 2002 # composite 2001/2002 year
        for wd in range(1, 8):
            d = date.fromisocalendar(year, week, wd)
            rows.append({"slot": rel * 7 + wd - 1, "date": d, "month": d.month,
                         "iso_week": week, "weekday": wd - 1})

    out = pd.DataFrame(rows)
    out["date"] = pd.to_datetime(out["date"])   # datetime64, not python date objects
    return out


def slot_index(ts):
    """
    Timestamps -> int array of slots, SAME LENGTH as the input.
    NaT and ISO week 53 -> DROPPED (-1).
    """

    # Work in plain numpy arrays by position: pandas would otherwise align on the index, and
    # mixing a full-length mask with ok-rows-only week/wd is what broke on ISO week 53.
    ts = pd.to_datetime(pd.Series(ts)).reset_index(drop=True)
    out = np.full(len(ts), DROPPED, dtype=int)
    ok = ts.notna().to_numpy()
    iso = ts[ok].dt.isocalendar()
    week = iso["week"].to_numpy(dtype=int)
    wd = iso["day"].to_numpy(dtype=int) - 1
    slots = np.where(week <= 52, ((week - config.FIRST_ISO_WEEK) % 52) * 7 + wd, DROPPED)
    out[ok] = slots

    return out

def split_masks(pretrain_months=(6, 7, 8), stream_start_month=9):
    """
    Two boolean arrays over the 364 slots -> (pretrain, stream).

    pretrain = every slot before the first slot whose month is stream_start_month
               (includes the 4 late-May slots 0-3, so 96 slots, not 92)
    stream   = that slot to 363 (268 slots)
    """

    month = slot_reference()["month"].to_numpy()
    start = int(np.argmax(month == stream_start_month))   # first slot of the stream month
    pretrain = np.arange(config.N_SLOTS) < start           # pretrain mask (late May + summer)
    stream = ~pretrain                                     # stream mask

    assert set(month[pretrain]) <= set(pretrain_months) | {5}

    return pretrain, stream