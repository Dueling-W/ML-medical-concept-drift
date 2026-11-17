"""
config.py -- settings for the P&I dataset pipeline. Settings only, no logic.

Decisions settled 2026-11-02 (see "P&I Dataset Pipeline -- Design", Decisions section).
Delay numbers below come from MIMIC-III, all years, adult ICU stays: delay = days from
ICU INTIME (calendar day) to hospital DISCHTIME (calendar day), when ICD codes are assigned.

    Share of a day's final P&I count known k days later (n = 8,526 P&I stays):
    k:      0     3     7     14    21    28    30    45    60
    known:  0.7%  11%   37%   66%   80%   89%   91%   97%   98.5%
    Median 10 days, p90 30 days; the same in summer and winter.
"""
from pathlib import Path

# ----------------------------------------------------------------------------- paths
MIMIC_DIR = Path("/home/wgirard/Documents/physionet.org/files/mimiciii/1.4/")
ILINET_CSV = Path(__file__).resolve().parent / "data" / "ilinet_hhs1.csv"   # io_external.fetch_ilinet (see ILINET)
# Dataset versions: v2 (P&I as-of, weekday, temperature normal; Weeks 5-6) lives in results/pi_dataset/<era>*.
# v3 (2026-11-11) adds all-cause admissions, census and two patient-level features; new channels change X,
# so v3 gets its own folder and v2 stays reproducible (set DATASET_VERSION = "v2" and the FEATURES switches back).
# v4 (2026-11-17) = v3 inputs, but P&I stays are re-dated along the ILINet trend within their season and weekday
# (see SIMULATION); the P&I series and every stay-based feature use the new dates. Set SIMULATE_PI = False and DATASET_VERSION = "v3" to rebuild v3.
DATASET_VERSION = "v4"
SIMULATE_PI = True
OUT_DIR = Path("results/pi_dataset") / DATASET_VERSION

# ----------------------------------------------------------------------------- cohort
# Decision 4. "all" = 2001-2012 (weekly SNR 2.68), "mv" = MetaVision 2008-2012 (SNR 1.57).
ERA = "all"
MIN_AGE = 18

# P&I = ICD-9 480-488 or 466, any diagnosis position, flagged per hospital admission.
PI_CODES_3DIGIT = list(range(480, 489)) + [466]

# ----------------------------------------------------------------------------- composite calendar
N_SLOTS = 364                           # ISO week x weekday; ISO week 53 dropped
FIRST_ISO_WEEK = 22                     # slot 0 = Monday of ISO week 22 (May 28 in the reference year)
PRETRAIN_MONTHS = (6, 7, 8)             # plus the few late-May slots before Jun 1 (96 slots in all)
STREAM_START_MONTH = 9                  # stream = first September slot to slot 363

# ----------------------------------------------------------------------------- windows
# Decision 2. 76 pre-train samples at L=14 (69 at 21, 62 at 28).
LOOKBACK = 14                           # L: days of input per sample
HORIZON = 7                             # H: forecast day t+7 from origin t
WRAP_LOOKBACK = False                   # never reach back past slot 0 (late May is stream data)

# ----------------------------------------------------------------------------- targets (Week 6 task 4, 2026-11-11)
# Each target is the sum of the daily label over days t+first .. t+last (both inclusive), from origin t.
# Its label is usable once the window's last day is known: t + last + LABEL_DELAY.
# Sum targets are not smoothed further: summing already cuts counting noise by sqrt(days).
# HORIZON above (t+7) is the v2 target and stays for the v2 dataset.
#   pre-train / stream (L=14): day1 82 / 268, week 76 / 262, month 53 / 239; windows that straddle
#   Aug -> Sep are dropped (see windows.split_by_window)
TARGETS = {
    "day1":  (1, 1),                    # next day
    "week":  (1, 7),                    # sum of the next 7 days
    "month": (1, 30),                   # sum of the next 30 days
}

# ----------------------------------------------------------------------------- label rule
# Decision 1. Target = P&I ICU admissions on day t+H whose hospital discharge came within
# LABEL_DELAY days. The label is then exactly what is known on its available day (t+H+D),
# so nothing unknown leaks in. The same truncated definition is used for pre-train and stream.
# Cost: ~9% of P&I stays (the longest) are never counted, and stream labels are ~5 weeks stale.
#
# Decision 1b (2026-11-04), replaces decision 1 for v2: "identification" delay model.
# P&I status is assumed known IDENTIFICATION_DELAY days after ICU admission (semi-real-time
# identification from admitting diagnoses / tests), instead of at discharge coding. Then:
#   label  = full final count of day t+H, usable from day t+H+ID  (LABEL_DELAY = ID)
#   inputs = day s's full count once s <= t-ID, 0 before (as-of from an identification triangle)
# "discharge" restores v1: the real discharge-delay triangle, label truncated at 30 days.
DELAY_MODEL = "identification"          # "identification" (v2) or "discharge" (v1)
IDENTIFICATION_DELAY = 7                # days from ICU admission to P&I status being known
LABEL_DELAY = IDENTIFICATION_DELAY if DELAY_MODEL == "identification" else 30   # D, days
LABEL_TRUNCATE_AT_DELAY = True          # y = count known at day t+H+D (the full count under "identification")
DELAY_APPLIES_TO_PRETRAIN = False       # summer is treated as history with complete labels
MAX_DELAY = 60                          # reporting-triangle width; longer delays fold into the last column

# ----------------------------------------------------------------------------- features
# Every feature carries an availability lag: the value for day s is known on day s + lag.
#   None       = known in advance (calendar)
#   int        = fixed days after the day it describes
#   "triangle" = varies by patient; read from the as-of matrix (row t = as known on day t)
FEATURES = {
    #  name           lag          on (v2 had only pi_asof, weekday, temp_normal)
    "pi_asof":      ("triangle",  True),    # P&I count for day t-k as known on day t, k = 0..L-1
    "weekday":      (None,        True),    # one-hot, 7 columns
    "all_cause":    (0,           True),    # all adult ICU admissions that day (flat: 142-152/day every month)
    "census":       (0,           True),    # ICU patients present at noon
    "ilinet":       (6,           False),   # see ILINET; lag is days after the MMWR week ends
    "temp_normal":  (None,        True),    # Boston daily mean temperature normal (climatology, see TEMPERATURE)
    "pt_glucose":   (2,           True),    # patient-level, see STAY_FEATURES: drifts (Dec-Jan peak)
    "pt_temp":      (2,           True),    # patient-level, see STAY_FEATURES: no seasonal drift (control)
}
FEATURES_V1 = [name for name, (_, on) in FEATURES.items() if on]     # the features switched on (name kept from v1)

# ----------------------------------------------------------------------------- patient-level features (added 2026-11-11)
# Daily mean, over the ICU stays admitted that day, of one per-stay value from the feasibility study's table
# (data-processing/feasability_reports/seasonal_drift_checks.py: first 48 h of the stay, stays of >= 48 h that
# pass the MIMIC-III benchmark filters; 21,140 of the 53,359 stays here, ~58 per slot). Joined to this
# dataset's stays by ICUSTAY_ID, so the age and era rules match the counts.
#   * all stays, never P&I only: P&I status is not known for 7 days, so a P&I-only mean would leak the label
#   * lag 2: a stay's first 48 h are complete 2 days after admission (and only then is it known to last 48 h)
#   * the first `lag` rows have no known value; they get the summer mean (features.fill_leading)
# Feasibility, all eligible stays, winter vs summer: glucose SMD +0.10 (BH p 2.5e-7; monthly mean 136.6-141.2,
# peak Dec-Jan), temperature SMD +0.01 (36.89-36.95 C every month): one drifting feature, one control.
STAY_FEATURES = {
    "csv": Path(__file__).resolve().parents[2] / "results" / "legacy-drift-results" / "stay_features.csv",
    "columns": {"pt_glucose": "Glucose__mean", "pt_temp": "Temperature__mean"},
}

# Day-of-year features stay out: they hand the model the season.

# ----------------------------------------------------------------------------- ILINet (decision 3, not in v1)
# Notes for when it is added (as an ablation, since its composite-year climatology is a fixed
# function of week of year and so acts like a seasonal calendar feature):
#   region: HHS Region 1 (includes Massachusetts)
#   seasons: match ERA -- 2001-02..2011-12 for "all", 2008-09..2011-12 for "mv"
#   2009 pandemic: keep (the composite P&I series includes those patients)
#   availability: published the Friday after the MMWR week (Sun-Sat) ends -> week end + 6 days
#   ilinet_climatology must map MMWR weeks onto ISO weeks (Mon-Sun)
ILINET = {
    "region": "HHS Region 1",
    "seasons": {"all": (2001, 2011), "mv": (2008, 2011)},   # first year of each season
    "keep_2009": True,
    "lag_after_week_end": 6,
    # added 2026-11-17 for the P&I trend line (io_external.ilinet_climatology)
    "delphi_region": "hhs1",            # Delphi Epidata code for HHS Region 1 (CT, ME, MA, NH, RI, VT)
    "value": "wili",                    # weighted %ILI (state-population weighted); "ili" = unweighted
    "stat": "median",                   # across seasons, per ISO week: "mean" or "median" (median: typical season;
                                        # the mean puts an H1N1 hump in Nov and a 2003-04 bump in mid Dec)
    "pandemic_epiweeks": (200917, 201020),   # H1N1 2009: spring wave to end of the 2009-10 season;
                                             # dropped only when keep_2009 is False
}

# ----------------------------------------------------------------------------- P&I simulation (added 2026-11-17)
# MIMIC shifts dates per patient but keeps the season and weekday, so only two facts about a P&I stay's date are
# trusted: its meteorological season and its weekday. simulate.py re-dates each P&I stay to a day of the same
# season and weekday, drawn with probability proportional to the ILINet trend k(d) * (a + b * %ILI(d)):
#   %ILI(d)  median ILINet climatology (io_external), linear between week midpoints (Thursdays)
#   a, b     least squares on the 4 season totals (the %ILI amplitude is ~6x summer, P&I only ~1.3x)
#   k(d)     smooth scale, linear between season midpoints, solved so the expected season totals are exact
# Season totals and season x weekday counts are kept exactly; counts stay integers (counting noise kept).
# features_follow: the re-dated stays (INTIME, OUTTIME, DISCHTIME moved by whole weeks, simulate.shift_days) also
# drive all-cause admissions, census at noon and the patient-level means, so every channel describes the same days.
SIMULATION = {
    "seasons": ((6, 7, 8), (9, 10, 11), (12, 1, 2), (3, 4, 5)),    # JJA, SON, DJF, MAM -> labels 0..3
    "seed": 0,
    "features_follow": True,            # False = only the P&I series uses the re-dated stays (first v4 build)
}

# ----------------------------------------------------------------------------- temperature (added 2026-11-04)
# Daily normals are the same every year, so this acts as a smooth calendar feature: known in advance
# (lag None). Pre-train summer only spans ~64-75 F, so it is scaled over the whole year (published
# climatology, not stream observations) rather than on pre-train days, to keep winter inputs near -2 SD
# instead of ~-12. Static models cannot learn the cold-weather effect from summer; fine-tuned ones can.
TEMPERATURE = {
    "csv": Path(__file__).resolve().parent / "data" / "boston_temperature_normals.csv",
    "column": "mean_f",                 # (high + low) / 2
    "scale_on": "full_year",            # "full_year" or "pretrain"
}

SEED = 0
