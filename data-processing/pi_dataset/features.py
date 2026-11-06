"""
features.py -- per-day covariates, each stamped with when it becomes known.

    weekday_onehot   364 x 7 calendar columns (known in advance)
    ilinet_daily     ILINet %ILI as known on each day           (not in v1; stub)
    assemble         one feature table (364 x F) + metadata, every column shifted by its lag

What lives here vs. series.py: the as-of P&I counts are a matrix (one row per origin day), not
a column, so they stay in series.asof_matrix and make_samples combines them with this table.
This table holds the features whose value for a day is the same no matter when you look
(weekday, all-cause admissions, census, ILINet).

The rule this module enforces: row u of the feature table = the value AS KNOWN ON DAY u.
A feature with lag g describes day u - g in row u (NaN where u - g < 0), so make_samples can
use any row <= origin t without leaking.

Start from: forecast_feasibility.py  _x (weekday part).
"""
import numpy as np
import pandas as pd

import config
from composite_calendar import slot_reference

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def weekday_onehot():
    """
    Nothing -> DataFrame (364 x 7), columns weekday_mon .. weekday_sun, values 0/1 (one-hot encoding).
    """

    wd = slot_reference()["weekday"]
    out = np.zeros((config.N_SLOTS, 7)) 
    out[np.arange(config.N_SLOTS), wd] = 1 
    return pd.DataFrame(out, columns=["weekday_" + d for d in WEEKDAYS])


def temperature_normal(csv=config.TEMPERATURE["csv"], column=config.TEMPERATURE["column"]):
    """
    Daily normals CSV (month, day, high_f, low_f, mean_f) -> float array of 364: the normal for
    each slot's reference-calendar date. Climatology is known in advance, so its lag is None.
    """
    normals = pd.read_csv(csv, comment="#")
    lookup = {(int(m), int(d)): float(v) for m, d, v in zip(normals["month"], normals["day"], normals[column])}
    ref = slot_reference()
    vals = np.array([lookup[(d.month, d.day)] for d in ref["date"]])
    assert len(vals) == config.N_SLOTS and np.isfinite(vals).all()
    return vals


def ilinet_daily(climatology, lag_after_week_end=6):
    """
    NOT IN v1 (config.FEATURES["ilinet"] is off). Kept as a stub so the interface is fixed.

    52 weekly %ILI values by ISO week (from io_external.ilinet_climatology) -> 364 daily values,
    value on day u = the latest week whose report was out by day u (week end + lag <= u).
    The publication lag is applied HERE, so pass the result to assemble with lag 0.
    """
    raise NotImplementedError("ILINet is not part of v1")


def assemble(columns):
    """
    {name: (values, lag)} -> (feature table DataFrame 364 x F, metadata DataFrame one row per column)

        values  array of 364 (one column) or DataFrame 364 x c (several, e.g. weekday one-hot);
                row u = the value describing day u
        lag     None  = known in advance (no shift)
                int g = known g days after the day it describes -> shift down by g
    """

    table_parts = []
    meta_records = []

    for name, (values, lag) in columns.items():
        if isinstance(values, pd.DataFrame): # already a dataframe, copy
            part = values.copy()
        elif isinstance(values, (pd.Series, np.ndarray, list)):
            part = pd.DataFrame({name: np.asarray(values)}) # convert to dataframe
        else:
            raise TypeError(
                f"Feature '{name}' has unsupported type {type(values)}. "
                "Must be a DataFrame, Series, numpy array, or list."
            )

        # len = 364
        if len(part) != config.N_SLOTS:
            raise ValueError(
                f"Feature '{name}' has {len(part)} rows; expected {config.N_SLOTS}."
            )

        # apply temporal lag g
        if lag is not None and not isinstance(lag, (int, np.integer)):
            raise TypeError(f"Lag for feature '{name}' must be None or int, got {type(lag)}.") # non integer lag

        if lag is not None and lag < 0:
            raise ValueError(
                f"Lag for '{name}' is negative ({lag}). "
                "Negative lags look into the future and cause target leakage." # reject negative lags
            )
        
        # valid lag
        if lag is not None and lag > 0:
            part = part.shift(lag) # moves values downwards
        elif lag not in (None, 0):
            raise ValueError(f"Unsupported lag specification '{lag}' for feature '{name}'.")

        # 
        for col_name in part.columns:
            series = part[col_name]

            # index for first non-missing value, returns None if no value is found
            first_valid_idx = series.first_valid_index()
            first_valid_row = int(first_valid_idx) if first_valid_idx is not None else None

            meta_records.append({
                "column": str(col_name),
                "feature": name,
                "lag": lag,
                "first_valid_row": first_valid_row,
            })

        table_parts.append(part)

    # concat along axis=1 (columns)
    if not table_parts:
        table = pd.DataFrame(index=pd.Index(range(config.N_SLOTS), name="slot"))
        metadata = pd.DataFrame(columns=["column", "feature", "lag", "first_valid_row"])
        return table, metadata

    table = pd.concat(table_parts, axis=1)
    table.index = pd.Index(range(config.N_SLOTS), name="slot") # 0..364 with index name="slot"

    # check for duplicate names
    if not table.columns.is_unique:
        duplicates = table.columns[table.columns.duplicated()].tolist()
        raise ValueError(
            f"Duplicate column names detected across feature sets: {set(duplicates)}"
        )

    metadata = pd.DataFrame(meta_records)
    return table, metadata