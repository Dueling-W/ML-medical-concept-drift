# Run 20261124_1608

Target `month` (days t+1..t+30), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 14, 'err_window': 7, 'rec_thresh': np.float64(26.98048048993897)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.57 ± 0.16 | 3.53 ± 0.32 | 90.2 ± 0.6 | 86.6 ± 1.3 | 0 ± 0 |
| lstm | monthly | 2.09 ± 0.09 | 2.36 ± 0.16 | 92.0 ± 0.3 | 90.8 ± 0.6 | 8 ± 0 |
| lstm | constant | 1.83 ± 0.07 | 2.21 ± 0.08 | 92.8 ± 0.3 | 91.3 ± 0.3 | 232 ± 0 |
| lstm | triggered | 1.75 ± 0.07 | 2.31 ± 0.26 | 93.1 ± 0.3 | 90.9 ± 1.0 | 10 ± 0 |
| lstm | matched_budget | 2.24 ± 0.06 | 2.71 ± 0.06 | 91.4 ± 0.2 | 89.5 ± 0.3 | 10 ± 0 |
| bilstm | static | 2.39 ± 0.24 | 3.27 ± 0.49 | 90.9 ± 0.9 | 87.5 ± 1.9 | 0 ± 0 |
| bilstm | monthly | 1.97 ± 0.03 | 2.19 ± 0.09 | 92.4 ± 0.1 | 91.5 ± 0.4 | 8 ± 0 |
| bilstm | constant | 1.73 ± 0.03 | 1.98 ± 0.08 | 93.3 ± 0.1 | 92.2 ± 0.3 | 232 ± 0 |
| bilstm | triggered | 1.61 ± 0.09 | 1.98 ± 0.30 | 93.6 ± 0.4 | 92.2 ± 1.3 | 9 ± 1 |
| bilstm | matched_budget | 2.11 ± 0.13 | 2.53 ± 0.14 | 91.9 ± 0.5 | 90.2 ± 0.6 | 9 ± 1 |
| attention_lstm | static | 2.21 ± 0.09 | 3.02 ± 0.12 | 91.6 ± 0.3 | 88.5 ± 0.5 | 0 ± 0 |
| attention_lstm | monthly | 1.74 ± 0.05 | 2.02 ± 0.11 | 93.2 ± 0.2 | 92.2 ± 0.4 | 8 ± 0 |
| attention_lstm | constant | 1.65 ± 0.04 | 1.84 ± 0.08 | 93.6 ± 0.2 | 92.8 ± 0.3 | 232 ± 0 |
| attention_lstm | triggered | 1.48 ± 0.05 | 1.70 ± 0.08 | 94.2 ± 0.2 | 93.3 ± 0.3 | 10 ± 0 |
| attention_lstm | matched_budget | 1.86 ± 0.03 | 2.33 ± 0.07 | 92.8 ± 0.1 | 91.0 ± 0.3 | 10 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.37 | 0.06 | 5 of 5 |
| bilstm | -0.50 | 0.20 | 5 of 5 |
| lstm | -0.49 | 0.11 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-08, 03-30 |
| 2 | all models | 12-18, 02-08, 03-30 |
| 3 | all models | 12-18, 02-08, 03-30 |
| 4 | all models | 12-18, 02-08, 03-30 |
| 5 | all models | 12-18, 02-08, 03-30 |

