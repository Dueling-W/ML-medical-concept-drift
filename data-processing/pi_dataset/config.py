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
ILINET_CSV = None                       # not used in v1 (see ILINET below)
OUT_DIR = Path("results/pi_dataset")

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
    #  name           lag          in v1
    "pi_asof":      ("triangle",  True),    # P&I count for day t-k as known on day t, k = 0..L-1
    "weekday":      (None,        True),    # one-hot, 7 columns
    "all_cause":    (0,           False),   # all adult ICU admissions; next to add
    "census":       (0,           False),   # optional
    "ilinet":       (6,           False),   # see ILINET; lag is days after the MMWR week ends
    "temp_normal":  (None,        True),    # Boston daily mean temperature normal (climatology, see TEMPERATURE)
}
FEATURES_V1 = [name for name, (_, v1) in FEATURES.items() if v1]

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
