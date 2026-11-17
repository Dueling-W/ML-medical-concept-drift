"""
io_external.py -- external (non-MIMIC) data: CDC ILINet for HHS Region 1.

    fetch_ilinet        download weekly ILINet from the Delphi Epidata API -> CSV (config.ILINET_CSV)
    load_ilinet         CSV -> one row per MMWR week, with season and ISO week
    mmwr_week_start     (year, MMWR week) -> the Sunday it starts on
    ilinet_climatology  weekly %ILI averaged over seasons -> 52 values by ISO week (the trend line)

Source: CDC FluView ILINet, served by the Delphi Epidata API (CMU), endpoint `fluview`, the latest
issue of each week. ILINet is the share of outpatient visits for influenza-like illness at sentinel
providers; it is NOT a P&I hospitalization count, so its amplitude does not carry over to MIMIC.

Calendars: ILINet uses MMWR weeks (Sunday-Saturday); the composite year uses ISO weeks
(Monday-Sunday). An MMWR week shares Monday-Saturday (6 of 7 days) with one ISO week: the ISO
week of its Wednesday. The numbers differ by one in the year after a 53-week MMWR year (2004, 2009).
A season s runs from MMWR week 40 of year s to week 39 of year s + 1.

Before the 2003-04 season, ILINet reported only Oct-May: the summer weeks of 2001 and 2002 are
missing, so summer ISO weeks average 10 seasons instead of 11 (see n_seasons in the climatology).

    python data-processing/pi_dataset/io_external.py     # fetch if missing, write the trend line + figure
"""
import json
import urllib.request
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

import config

DELPHI_URL = "https://api.delphi.cmu.edu/epidata/fluview/"
COLUMNS = ["epiweek", "wili", "ili", "num_ili", "num_patients", "num_providers", "issue", "release_date"]


def season_epiweeks(first_season, last_season):
    """Seasons (first year of each) -> (first, last) epiweek as YYYYWW: week 40 of first .. week 39 after last."""
    return first_season * 100 + 40, (last_season + 1) * 100 + 39


def fetch_ilinet(csv=config.ILINET_CSV, region=config.ILINET["delphi_region"], seasons=None, overwrite=False):
    """
    Download weekly ILINet for `region` covering `seasons` (first, last); default: every era in
    config.ILINET["seasons"]. Writes `csv` (with a '#' header naming the source) and returns its path.
    Does nothing if the file exists, unless overwrite=True.
    """
    csv = Path(csv)
    if csv.exists() and not overwrite:
        return csv
    if seasons is None:
        spans = config.ILINET["seasons"].values()
        seasons = (min(a for a, _ in spans), max(b for _, b in spans))
    first, last = season_epiweeks(*seasons)
    url = f"{DELPHI_URL}?regions={region}&epiweeks={first}-{last}"
    with urllib.request.urlopen(url, timeout=60) as r:
        payload = json.load(r)
    if payload.get("result") != 1 or not payload.get("epidata"):
        raise RuntimeError(f"Delphi fluview request failed: {payload.get('message')} ({url})")

    df = pd.DataFrame(payload["epidata"])
    if (df["region"] != region).any():
        raise RuntimeError(f"Delphi returned other regions: {sorted(df['region'].unique())}")
    df = df[COLUMNS].sort_values("epiweek").reset_index(drop=True)

    csv.parent.mkdir(parents=True, exist_ok=True)
    with open(csv, "w") as f:
        f.write(f"# CDC ILINet, {region}, epiweeks {first}-{last}, latest issue per week.\n")
        f.write(f"# Source: {url}  (fetched {datetime.now():%Y-%m-%d})\n")
        f.write("# wili = weighted %ILI (by state population), ili = unweighted %ILI.\n")
        df.to_csv(f, index=False)
    return csv


def mmwr_week_start(year, week):
    """(MMWR year, week) -> date of its Sunday. Week 1 is the Sunday-Saturday week containing Jan 4."""
    jan4 = date(year, 1, 4)
    return jan4 - timedelta(days=(jan4.weekday() + 1) % 7) + timedelta(weeks=week - 1)


def load_ilinet(csv=config.ILINET_CSV):
    """
    ILINet CSV -> DataFrame, one row per MMWR week, columns:
        epiweek, mmwr_year, mmwr_week, week_start (Sunday), iso_week, season, wili, ili,
        num_ili, num_patients, num_providers
    Raises ValueError on duplicate weeks or missing / negative %ILI.
    """
    df = pd.read_csv(csv, comment="#")
    if df["epiweek"].duplicated().any():
        raise ValueError(f"duplicate epiweeks in {csv}")
    if df[["wili", "ili"]].isna().any().any() or (df[["wili", "ili"]] < 0).any().any():
        raise ValueError(f"missing or negative %ILI in {csv}")

    df["mmwr_year"], df["mmwr_week"] = df["epiweek"] // 100, df["epiweek"] % 100
    starts = [mmwr_week_start(y, w) for y, w in zip(df["mmwr_year"], df["mmwr_week"])]
    df["week_start"] = pd.to_datetime(starts)
    df["iso_week"] = [(s + timedelta(days=3)).isocalendar()[1] for s in starts]   # ISO week of the Wednesday
    df["season"] = np.where(df["mmwr_week"] >= 40, df["mmwr_year"], df["mmwr_year"] - 1)
    keep = ["epiweek", "mmwr_year", "mmwr_week", "week_start", "iso_week", "season",
            "wili", "ili", "num_ili", "num_patients", "num_providers"]
    return df[keep].sort_values("epiweek").reset_index(drop=True)


def ilinet_climatology(df, seasons=config.ILINET["seasons"][config.ERA], keep_2009=config.ILINET["keep_2009"],
                       value=config.ILINET["value"], stat=config.ILINET["stat"],
                       pandemic_epiweeks=config.ILINET["pandemic_epiweeks"], min_seasons=5):
    """
    load_ilinet output -> DataFrame indexed by ISO week 1..52, columns:
        pct_ili     `stat` ("mean" or "median") of `value` over the seasons that have that week
        n_seasons   how many seasons went into it
    seasons     (first, last) season, first year of each, both inclusive
    keep_2009   False drops the epiweeks in pandemic_epiweeks (H1N1 spring wave .. end of 2009-10)
    ISO week 53 is dropped, as in the composite calendar. Raises ValueError if any week has fewer
    than min_seasons values.
    """
    if stat not in ("mean", "median"):
        raise ValueError(f"stat must be 'mean' or 'median', got {stat!r}")
    sel = df[(df["season"] >= seasons[0]) & (df["season"] <= seasons[1]) & (df["iso_week"] <= 52)]
    if not keep_2009:
        lo, hi = pandemic_epiweeks
        sel = sel[(sel["epiweek"] < lo) | (sel["epiweek"] > hi)]

    g = sel.groupby("iso_week")[value]
    out = pd.DataFrame({"pct_ili": g.agg(stat), "n_seasons": g.size()}).reindex(range(1, 53))
    out.index.name = "iso_week"
    out["n_seasons"] = out["n_seasons"].fillna(0).astype(int)
    thin = out.index[out["n_seasons"] < min_seasons].tolist()
    if thin:
        raise ValueError(f"ISO weeks with fewer than {min_seasons} seasons: {thin}")
    return out


def composite_order(clim):
    """52-row climatology by ISO week -> same rows in composite-year order (ISO week FIRST_ISO_WEEK first)."""
    order = [(config.FIRST_ISO_WEEK - 1 + i) % 52 + 1 for i in range(52)]
    return clim.loc[order]


if __name__ == "__main__":
    import validate

    repo = Path(__file__).resolve().parents[2]
    path = fetch_ilinet()
    df = load_ilinet(path)
    print(f"{path}: {len(df)} weeks, epiweeks {df['epiweek'].min()}-{df['epiweek'].max()}")

    first, last = config.ILINET["seasons"][config.ERA]
    variants = {
        "mean, with 2009": ilinet_climatology(df, keep_2009=True, stat="mean"),
        "mean, without 2009": ilinet_climatology(df, keep_2009=False, stat="mean"),
        "median, with 2009": ilinet_climatology(df, keep_2009=True, stat="median"),
    }
    out_dir = repo / "results" / "pi_dataset" / "ilinet"
    out_dir.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame({k: v["pct_ili"] for k, v in variants.items()})
    table.insert(0, "n_seasons_with_2009", variants["mean, with 2009"]["n_seasons"])
    table.insert(1, "n_seasons_without_2009", variants["mean, without 2009"]["n_seasons"])
    table.round(4).to_csv(out_dir / "climatology.csv")

    pi = pd.read_csv(repo / config.OUT_DIR / config.ERA / "features.csv")["pi_final"].to_numpy(dtype=float)
    validate.plot_ilinet(df, variants, pi, (first, last), out_dir / "climatology.png")
    print(composite_order(table).round(2).to_string())
    print(f"wrote {out_dir / 'climatology.csv'} and climatology.png")
