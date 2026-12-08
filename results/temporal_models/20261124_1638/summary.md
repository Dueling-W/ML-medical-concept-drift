# Run 20261124_1638

Target `month` (days t+1..t+30), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(26.98048048993897)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.57 ± 0.16 | 3.53 ± 0.32 | 90.2 ± 0.6 | 86.6 ± 1.3 | 0 ± 0 |
| lstm | monthly | 2.09 ± 0.09 | 2.36 ± 0.16 | 92.0 ± 0.3 | 90.8 ± 0.6 | 8 ± 0 |
| lstm | constant | 2.05 ± 0.08 | 2.30 ± 0.12 | 92.1 ± 0.3 | 91.0 ± 0.5 | 232 ± 0 |
| lstm | triggered | 1.64 ± 0.03 | 1.98 ± 0.21 | 93.5 ± 0.1 | 92.1 ± 0.8 | 8 ± 1 |
| lstm | matched_budget | 2.10 ± 0.31 | 2.39 ± 0.58 | 91.9 ± 1.2 | 90.7 ± 2.2 | 8 ± 1 |
| bilstm | static | 2.39 ± 0.24 | 3.27 ± 0.49 | 90.9 ± 0.9 | 87.5 ± 1.9 | 0 ± 0 |
| bilstm | monthly | 1.97 ± 0.03 | 2.19 ± 0.09 | 92.4 ± 0.1 | 91.5 ± 0.4 | 8 ± 0 |
| bilstm | constant | 1.77 ± 0.06 | 1.96 ± 0.16 | 93.1 ± 0.2 | 92.3 ± 0.7 | 232 ± 0 |
| bilstm | triggered | 1.48 ± 0.05 | 1.66 ± 0.23 | 94.1 ± 0.2 | 93.4 ± 1.0 | 8 ± 3 |
| bilstm | matched_budget | 2.23 ± 0.26 | 2.99 ± 0.60 | 91.4 ± 1.0 | 88.4 ± 2.3 | 8 ± 3 |
| attention_lstm | static | 2.21 ± 0.09 | 3.02 ± 0.12 | 91.6 ± 0.3 | 88.5 ± 0.5 | 0 ± 0 |
| attention_lstm | monthly | 1.74 ± 0.05 | 2.02 ± 0.11 | 93.2 ± 0.2 | 92.2 ± 0.4 | 8 ± 0 |
| attention_lstm | constant | 1.87 ± 0.06 | 2.09 ± 0.06 | 92.8 ± 0.2 | 91.8 ± 0.2 | 232 ± 0 |
| attention_lstm | triggered | 1.38 ± 0.02 | 1.43 ± 0.07 | 94.5 ± 0.1 | 94.3 ± 0.3 | 6 ± 0 |
| attention_lstm | matched_budget | 2.67 ± 0.03 | 3.42 ± 0.10 | 89.8 ± 0.1 | 86.9 ± 0.4 | 6 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -1.30 | 0.03 | 5 of 5 |
| bilstm | -0.75 | 0.28 | 5 of 5 |
| lstm | -0.46 | 0.32 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-08, 03-30 |
| 2 | all models | 12-18, 02-08, 03-30 |
| 3 | all models | 12-18, 02-08, 03-30 |
| 4 | all models | 12-18, 02-08, 03-30 |
| 5 | all models | 12-18, 02-08, 03-30 |

