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
DATASET_DIR = REPO / "results" / "pi_dataset" / "all"     # dataset.npz, metadata.json, features.csv
OUT_DIR = REPO / "results" / "temporal_models"

# ----------------------------------------------------------------------------- models (decision 3)
MODELS = ["lstm", "bilstm", "attention_lstm"]
MODEL = {
    "layers": 1,
    "units": 16,                  # design range 16-32
    "dropout": 0.0,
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

# ----------------------------------------------------------------------------- pre-training search
# pretrain_search.py scores every combination below on summer validation blocks only (never the stream).
# Keys: "model" (lstm / bilstm / attention_lstm), "lr", "patience", "batch", "max_epochs", or any MODEL key.
# Keys left out keep their value from MODEL / PRETRAIN_*. Every value must be a list.
# "batch" only changes the search; pretrain.pretrain refits with PRETRAIN_BATCH.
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
                                  # labels arrive 14 days after origin (v2), so a longer delay lets
                                  # the episode train on more post-shift labels
}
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
KSWIN = {
    "window_size": 60,            # feasibility setting
    "stat_size": 14,
    "alpha": 0.005,
}
KSWIN_WARMUP = "pretrain"         # feed the summer monitor values before the stream starts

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
