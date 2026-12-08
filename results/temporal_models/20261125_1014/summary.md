# Run 20261125_1014

Target `month` (days t+1..t+30), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 14}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(26.98048048993897)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| attention_lstm | static | 2.21 ± 0.09 | 3.02 ± 0.12 | 91.6 ± 0.3 | 88.5 ± 0.5 | 0 ± 0 |
| attention_lstm | monthly | 1.74 ± 0.05 | 2.02 ± 0.11 | 93.2 ± 0.2 | 92.2 ± 0.4 | 8 ± 0 |
| attention_lstm | constant | 1.87 ± 0.06 | 2.09 ± 0.06 | 92.8 ± 0.2 | 91.8 ± 0.2 | 232 ± 0 |
| attention_lstm | triggered | 1.31 ± 0.04 | 1.43 ± 0.07 | 94.7 ± 0.2 | 94.3 ± 0.3 | 7 ± 1 |
| attention_lstm | matched_budget | 2.06 ± 0.13 | 2.27 ± 0.18 | 92.1 ± 0.5 | 91.2 ± 0.7 | 7 ± 1 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.75 | 0.09 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-14, 03-12, 03-31 |
| 2 | all models | 12-18, 02-14, 03-12, 03-31 |
| 3 | all models | 12-18, 02-14, 03-12, 03-31 |
| 4 | all models | 12-18, 02-14, 03-12, 03-31 |
| 5 | all models | 12-18, 02-14, 03-12, 03-31 |

