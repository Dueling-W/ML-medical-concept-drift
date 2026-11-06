"""
cohort.py -- one row per adult ICU stay, with its admit slot, discharge delay and P&I flag.

Start from: forecast_feasibility.py  diagnosis_flags, build_tables.
v1 needs only the P&I flag; respiratory, subtype and chapter stay in the feasibility script.
"""
import numpy as np
import pandas as pd

from composite_calendar import slot_index

def diagnosis_flags(dx, pi_codes):
    """
    DIAGNOSES_ICD, list of 3-digit ICD-9 codes -> boolean Series `pi`, indexed by HADM_ID.
    True if ANY diagnosis position on the hospital admission is in pi_codes.

    Pseudo-code:
        code = dx.ICD9_CODE as str, stripped
        num3 = first 3 chars as a number, only where the code starts with a digit
               (V and E codes -> NaN, never P&I)
        dx.pi = num3 in pi_codes
        return dx.groupby(HADM_ID).pi.any()

    Check by hand: share of hospital admissions with pi=True; code "4870" -> 487 -> True,
    "V1582" -> False, "0389" -> 38 -> False.
    """

    codes = dx["ICD9_CODE"].astype("string").str.strip().fillna("")   # blank codes -> "" (never P&I)
    num3 = pd.to_numeric(codes.str[:3].where(codes.str[:1].str.isdigit()), errors="coerce")

    # Group a separate Series rather than adding a column, so the caller's table is not modified.
    pi = num3.isin(pi_codes).rename("pi")
    return pi.groupby(dx["HADM_ID"]).any()







def build_stays(tables, pi_flags, era="all", min_age=18):
    """
    The dict from io_mimic.load_mimic, P&I flags, era -> DataFrame, one row per adult ICU stay:
        ICUSTAY_ID, HADM_ID, SUBJECT_ID, INTIME, DISCHTIME, DBSOURCE,
        admit_slot   composite slot of INTIME (DROPPED = -1 for ISO week 53)
        delay_days   calendar days from INTIME to hospital DISCHTIME (when codes are assigned)
        pi           bool

    """
    icu, pat, adm = tables["ICUSTAYS"], tables["PATIENTS"], tables["ADMISSIONS"]

    st = (icu.merge(pat, on="SUBJECT_ID", how="left")
             .merge(adm, on=["SUBJECT_ID", "HADM_ID"], how="left"))

    st["AGE"] = st["INTIME"].dt.year - st["DOB"].dt.year
    keep = (st["AGE"] >= min_age) & st["INTIME"].notna() & st["OUTTIME"].notna() & st["DISCHTIME"].notna()
    st = st[keep].copy()

    st["pi"] = st["HADM_ID"].map(pi_flags).fillna(False).astype(bool)
    st["DBSOURCE"] = st["DBSOURCE"].astype(str).str.lower()
    if era == "mv":
        st = st[st["DBSOURCE"] == "metavision"].copy()
    elif era != "all":
        raise ValueError(f"era must be 'all' or 'mv', got {era!r}")

    st["delay_days"] = (st["DISCHTIME"].dt.normalize() - st["INTIME"].dt.normalize()).dt.days
    neg = st["delay_days"] < 0
    if neg.any():
        print(f"build_stays: {neg.sum()} stays discharged before ICU admission; delay set to 0")
        st.loc[neg, "delay_days"] = 0

    st["admit_slot"] = slot_index(st["INTIME"])

    cols = ["ICUSTAY_ID", "HADM_ID", "SUBJECT_ID", "INTIME", "OUTTIME", "DISCHTIME", "DBSOURCE",
            "admit_slot", "delay_days", "pi"]
    return st.sort_values("INTIME")[cols].reset_index(drop=True)