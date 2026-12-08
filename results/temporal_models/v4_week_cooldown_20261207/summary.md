# Run v4_week_cooldown_20261207

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 14}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(14.428774516122647)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| attention_lstm | static | 2.44 ± 0.12 | 3.51 ± 0.38 | 90.6 ± 0.4 | 87.4 ± 1.4 | 0 ± 0 |
| attention_lstm | monthly | 2.50 ± 0.07 | 2.86 ± 0.14 | 90.4 ± 0.2 | 89.6 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.44 ± 0.07 | 3.10 ± 0.14 | 90.6 ± 0.3 | 88.8 ± 0.5 | 255 ± 0 |
| attention_lstm | triggered | 2.27 ± 0.23 | 2.51 ± 0.13 | 91.1 ± 1.0 | 91.2 ± 0.3 | 6 ± 1 |
| attention_lstm | matched_budget | 3.01 ± 0.15 | 3.91 ± 0.82 | 88.5 ± 0.5 | 85.9 ± 3.0 | 6 ± 1 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.74 | 0.37 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-18, 02-14, 03-12, 03-31 |
| 1 | all models | 12-18, 02-14, 03-12, 03-31 |
| 2 | all models | 12-18, 02-14, 03-12, 03-31 |
| 3 | all models | 12-18, 02-14, 03-12, 03-31 |
| 4 | all models | 12-18, 02-14, 03-12, 03-31 |

