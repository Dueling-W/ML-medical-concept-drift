"""
config_train.py -- settings for the LSTM stream pipeline. Settings only, no logic.

See "LSTM Stream Pipeline -- Design" (2026-11-03), "Decisions to settle in config".
Dataset facts (results/pi_dataset/all/metadata.json), v2 built 2026-11-04 ("identification" delay model):
    76 pre-train samples (origins 13-88, Jun-Aug), 268 stream samples (origins 89-356, Sep-May)
    X = 14 days x 9 channels (pi_asof + weekday one-hot + temp_normal); y = full P&I count on day t+7
    P&I status known 7 days after admission: as-of inputs are complete for days t-13..t-7, 0 for t-6..t
    stream label for origin t usable from label_available = t + 14; pre-train labels count as complete
    (v1, discharge-coded labels truncated at 30 days, is kept in results/pi_dataset/all_v1_discharge)
"""
from pathlib import Path
import keras

REPO = Path(__file__).resolve().parents[1]

# ----------------------------------------------------------------------------- paths
# Forecast target (Week 6 task 4). Each has its own dataset folder, built by build_dataset.py:
#   "t7"    day t+7 (dataset v2, Weeks 5-6)
#   "day1"  day t+1;  "week"  sum of days t+1..t+7;  "month"  sum of days t+1..t+30
# Inputs are the same for every target; only y, its scale and its label delay differ.
TARGET = "week"
DATASETS = {"t7": "all", "day1": "all_day1", "week": "all_week", "month": "all_month"}
# Inputs: "v2" = P&I as-of, weekday, temperature normal (9 channels; Weeks 5-6)
#         "v3" = v2 + all-cause admissions, census, patient glucose and temperature (13 channels; 2026-11-11)
#         "v4" = v3 inputs, P&I series simulated along the ILINet trend (2026-11-17; features still on MIMIC dates)
DATASET_VERSION = "v4"
DATASET_ROOTS = {"v2": REPO / "results" / "pi_dataset", "v3": REPO / "results" / "pi_dataset" / "v3",
                 "v4": REPO / "results" / "pi_dataset" / "v4"}
DATASET_DIR = DATASET_ROOTS[DATASET_VERSION] / DATASETS[TARGET]     # dataset.npz, metadata.json, features.csv
OUT_DIR = REPO / "results" / "temporal_models"

# ----------------------------------------------------------------------------- models (decision 3)
MODELS = ["lstm", "bilstm", "attention_lstm"]
MODEL = {
    "layers": 1,
    "units": 128,                  # fixed by rule (design doc), not tuned: summer holds no signal (Task 1, 2026-11-09);
                                  # 16 and 64 are run as a sensitivity check
    "dropout": 0.2,
    "dense": False,               # extra Dense layer between the LSTM and the output
    "dense_units": 16,
    "dense_activation": "relu",   # needs a non-linearity: a linear Dense folds into the output layer
    "loss": "mse",
    "metrics": ["mae"],
}

# ----------------------------------------------------------------------------- pre-training (decision 3)
# Early stopping on the last VAL_ORIGINS summer origins only picks the epoch count;
# the model is then refit from scratch on all 76 samples for that many epochs.
VAL_ORIGINS = 14
VAL_GAP = 7                       # H: drop the 7 origins before validation, so no train label day falls inside it
PRETRAIN_LR = 0.003
PRETRAIN_BATCH = 32
PRETRAIN_MAX_EPOCHS = 50
PRETRAIN_PATIENCE = 8
PRETRAIN_MIN_EPOCHS = 10
# Targets pre-trained for a fixed number of epochs, with no early-stopping search. The monthly target
# has 53 summer samples, and a validation gap of 30 (its window) would leave about 9 to train on.
# Early stopping ended at epochs 1-7 on the daily targets, so 10 is set by that rule, not by stream MAE.
PRETRAIN_FIXED_EPOCHS = {"month": 10}

# ----------------------------------------------------------------------------- pre-training search
# pretrain_search.py (keras tuner Hyperband) draws its choices from these lists; summer samples only.
# Used keys: "lr", "units", "layers", "dropout" (the dense layer is a tuner Boolean). "model" is not used yet.
# Run `pretrain_search.py --baselines-only` first: a search is only worth it if ridge beats the flat mean.
PRETRAIN_GRID = {
    "model": ["lstm"],
    "lr": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
    "units": [16, 32, 64, 128],
    "layers": [1, 2, 3],
    "dropout": [0.0, 0.1, 0.2],
}                         


# ----------------------------------------------------------------------------- fine-tuning (decision 2)
WINDOW_N = 42                     # last N labelled samples (label_available <= t); design range 28-60
FINETUNE_EPOCHS = 25              # E, fixed per update (design range 10-20); train_on_batch over the whole window
FINETUNE_LR = 1e-3                # as in training_loop
SKIP_UNCHANGED_WINDOW = True      # no update if the window holds the same samples as at the last update
# Per-condition overrides of FINETUNE_EPOCHS / FINETUNE_LR (any condition not listed uses those).
# Constant updates every day, so FINETUNE_EPOCHS on each of ~255 windows that differ by one sample
# refits the same data hundreds of times and chases daily noise; one pass per new label is the
# usual online-learning setting. Chosen by that rule, not by stream MAE.
FINETUNE_BY_CONDITION = {
    "constant": {"epochs": 1},
}

# ----------------------------------------------------------------------------- policies
CONDITIONS = ["static", "monthly", "constant", "triggered"]
CONSTANT_EVERY = 1                # constant policy: fine-tune every k days (k = 1)
EPISODE = {
    "every_k": 7,                 # k: days between updates inside an episode
    "updates": 3,                 # M: updates per episode
    "cooldown": 14,               # C: days after an episode when alarms are ignored
    "delay": 0,                   # days from the alarm to the first update (0 = on the alarm day);
    "err_window": 7,
    "rec_thresh": None            
}
THRESH_DAYS = 60                  # how many days to use for rec_thresh (needs to be pre-alarms)
ERR_MULTIPLIER = 1                # by how much to multiply Sep-Oct MAE, lower = more training
RUN_MATCHED_BUDGET = True         # periodic run with the triggered run's update count, spaced evenly

# ----------------------------------------------------------------------------- drift monitor (decision 1)
# What KSWIN reads each day. Must be known on day t.
#   "asof"  : P&I count of day t - MONITOR_LAG as known on day t (read from X; no label needed)
#   "label" : label of each newly arrived sample (one value per arrival, 7 days late in v2)
#   "error" : |forecast error| of each newly arrived sample (7 days late, depends on the model)
# v2: P&I status is known 7 days after admission, so as-of days t-6..t are 0 and day t-7 is the
# freshest complete count. (v1 used lag 13, the oldest and most complete partial count.)
MONITOR = "asof"
MONITOR_LAG = 7                   # 7..LOOKBACK-1 in v2 (0..6 are always 0)
KSWIN = {                         # chosen by kswin_search.py (Week 6 Task 2, run 20261109_1715);
    "window_size": 60,            # was 60 / 14 / 0.005 (feasibility setting) through Week 6 Task 1
    "stat_size": 14,
    "alpha": 0.005,
}
KSWIN_WARMUP = "pretrain"         # feed the summer monitor values before the stream starts

# Drift detector used by the stream (Week 7 Task 2, 2026-11-17): "cusum" (CUSUM below) or "kswin" (KSWIN above).
# monitor_search 20261117_v4_full: no KSWIN setup (P&I, glucose, all-cause, singles or pairs) alarms on time in
# >= 60% of runs on v4 (best 0.55, median Jan 2). Two-sided CUSUM on the same P&I monitor (asof, lag 7), warmed up
# on summer: alarms Dec 26 (up), Feb 12 (up), Apr 4 (down); 9% of shuffled no-drift streams alarm; quiet on the
# patient-temperature control. Deterministic, so every seed sees the same alarm days.
DETECTOR = "cusum"
CUSUM = {
    "k": 0.5,                     # allowance in summer SDs (targets a ~1-SD shift)
    "h": 4,                       # threshold
    "rearm_days": 28,             # after an alarm, the next 28 values set the new reference mean
}

# ----------------------------------------------------------------------------- KSWIN search (Week 6 Task 2)
# kswin_search.py scores every combination on detection only (never stream MAE). Every value must be a list;
# combinations with window_size < 2 * stat_size are skipped. Monitor lag stays 7: an older lag only delays.
#   "asof"  : the freshest complete daily count (day t - 7), what the pipeline uses now
#   "mean7" : mean of the 7 complete days t-13..t-7. Unusable: neighbouring values share 6 days, so KS
#             (which assumes independent values) rejects constantly (null rate 1.00 in every setting)
KSWIN_GRID = {
    "monitor": ["asof", "mean7"],
    "window_size": [30, 45, 60, 90],
    "stat_size": [7, 10, 14, 21],
    "alpha": [0.001, 0.005, 0.01, 0.05],
}                                 # 120 valid settings
KSWIN_SEARCH = {
    "runs": 100,                  # KSWIN seeds on the real stream, and shuffled (no-drift) streams
    "onset_window": (12, 1),      # months: an alarm in Dec-Jan is on time; any alarm before Dec counts
                                  # as early; no alarm in Dec-Jan is a miss
    # Selection rule -- fix these BEFORE looking at the results. 0.30 / 0.70 picked the current KSWIN
    # (the only setting to pass); 0.40 / 0.60 was a later exploratory look and did not change the choice.
    "max_null_rate": 0.40,        # at most this share of shuffled streams may raise any alarm
    "min_fire_rate": 0.60,        # at least this share of real-stream runs must alarm on time
}

# ----------------------------------------------------------------------------- monitor search (Week 7, 2026-11-17)
# monitor_search.py: detection-only search over several monitored streams and two detectors. On v4 the P&I rise is
# gradual (trend +4% over summer on Dec 1, +10% Dec 20, +20% Jan 21), so KSWIN on P&I alone alarms mostly in Feb.
# Streams: what each detector reads on day t = X channel at `lag` days before the origin (row t of the feature
# table already carries the feature's own availability lag, so features use lag 0).
#   census is left out: lag-1 autocorrelation 0.77 (the day-shuffle null cannot represent it) and its own
#   Aug -> Sep drop makes every run alarm in September. pt_temp is a no-drift control, reported alone only.
MONITOR_STREAMS = {
    "pi":        ("pi_asof", 7),        # newest complete P&I count (day t - 7)
    "glucose":   ("pt_glucose", 0),     # rises from early November (before P&I)
    "all_cause": ("all_cause", 0),      # P&I is ~16% of it
    "pt_temp":   ("pt_temp", 0),        # control: no seasonal drift
}
MONITOR_SEARCH = {
    "streams": ["pi", "glucose", "all_cause"],
    "controls": ["pt_temp"],
    "max_streams": 2,                   # singles and pairs; an alarm on any stream is an alarm
    "detectors": {
        # continuous streams need small alpha: KS is tested every day (~268 tests), so at 0.005 even the
        # no-drift control alarms in ~50-65% of shuffled streams. P&I counts have many ties (KS conservative).
        "kswin": {"window_size": [60, 90, 120], "stat_size": [14, 21, 30],
                  "alpha": [0.0001, 0.0005, 0.001, 0.005, 0.01]},
        "cusum": {"k": [0.25, 0.5, 0.75, 1.0], "h": [4, 6, 8, 10, 12], "rearm_days": [28, 42]},
    },
    "runs": 100,                        # KSWIN seeds on the real stream; shuffled streams (all streams, same days)
    # Selection rule, fixed before results (2026-11-17). On time = Nov 1 - Jan 31 (a November alarm is fine; the
    # number of updates can be tuned so retraining still sees December). Early = any alarm in Sep-Oct.
    "onset_window": (11, 1),
    "max_null_rate": 0.40,
    "min_fire_rate": 0.60,
    "max_early_rate": 0.20,
}

# ----------------------------------------------------------------------------- seeds (decision 4)
SEEDS = [0, 1, 2, 3, 4]           # seeds the model init, shuffling and KSWIN's sampling

# ----------------------------------------------------------------------------- metrics (decision 6)
GROUP_ERRORS_BY = "target_day"    # a December error is a forecast of a December count
EXPECTED_ONSET_MONTH = 12
EXPECTED_OFFSET_MONTH = 3

# ----------------------------------------------------------------------------- Nov 8 checkpoint
# One model, one seed, four conditions; the rest of the grid moves to Week 6.
CHECKPOINT = {
    "models": ["lstm"],
    "seeds": [0],
    "conditions": CONDITIONS,
    "matched_budget": False,
}
