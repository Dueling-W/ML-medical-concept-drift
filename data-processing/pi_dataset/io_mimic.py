"""
io_mimic.py -- load the four MIMIC-III tables the pipeline needs.

Tables may be .csv or .csv.gz with any column-name case. Columns come back upper-case,
with date columns parsed (unparseable values become NaT).
"""
from pathlib import Path

import pandas as pd

# Columns kept from each table, and which of them are dates.
TABLES = {
    "ADMISSIONS": (
        ["SUBJECT_ID", "HADM_ID", "ADMITTIME", "DISCHTIME", "DEATHTIME",
         "ADMISSION_TYPE", "HOSPITAL_EXPIRE_FLAG"],
        ["ADMITTIME", "DISCHTIME", "DEATHTIME"],
    ),
    "ICUSTAYS": (
        ["SUBJECT_ID", "HADM_ID", "ICUSTAY_ID", "DBSOURCE", "FIRST_CAREUNIT", "LAST_CAREUNIT",
         "FIRST_WARDID", "LAST_WARDID", "INTIME", "OUTTIME", "LOS"],
        ["INTIME", "OUTTIME"],
    ),
    "DIAGNOSES_ICD": (
        ["HADM_ID", "SEQ_NUM", "ICD9_CODE"],
        [],
    ),
    "PATIENTS": (
        ["SUBJECT_ID", "DOB"],
        ["DOB"],
    ),
}


def find_table(folder, name):
    """Path to NAME.csv or NAME.csv.gz in folder (case-insensitive). Prefers the uncompressed file."""
    folder = Path(folder)
    found = {p.name.upper(): p for p in folder.iterdir()}
    for candidate in (f"{name.upper()}.CSV", f"{name.upper()}.CSV.GZ"):
        if candidate in found:
            return found[candidate]
    raise FileNotFoundError(f"{name}.csv(.gz) not found in {folder}")


def read_table(path, columns, date_columns=()):
    """Read only `columns` from a MIMIC csv; upper-case the column names and parse `date_columns`."""
    wanted = {c.upper() for c in columns}
    df = pd.read_csv(path, usecols=lambda c: c.upper() in wanted, low_memory=False)
    df.columns = df.columns.str.upper()
    missing = wanted - set(df.columns)
    if missing:
        raise KeyError(f"{Path(path).name} is missing columns: {sorted(missing)}")
    for c in date_columns:
        df[c] = pd.to_datetime(df[c], errors="coerce")
    return df


def load_mimic(folder):
    """Dict of the four tables: ADMISSIONS, ICUSTAYS, DIAGNOSES_ICD, PATIENTS."""
    return {
        name: read_table(find_table(folder, name), cols, dates)
        for name, (cols, dates) in TABLES.items()
    }


if __name__ == "__main__":
    import sys

    tables = load_mimic(sys.argv[1] if len(sys.argv) > 1 else
                        "/home/wgirard/Documents/physionet.org/files/mimiciii/1.4/")
    for name, df in tables.items():
        dates = {c: int(df[c].isna().sum()) for c in TABLES[name][1]}
        print(f"{name:14s} {len(df):>8,} rows  {list(df.columns)}  missing dates: {dates}")
