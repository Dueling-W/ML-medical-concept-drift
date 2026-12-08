# Run 20261124_1520

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(13.288450549175412)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.68 ± 0.11 | 4.17 ± 0.32 | 89.8 ± 0.4 | 85.0 ± 1.2 | 0 ± 0 |
| lstm | monthly | 2.67 ± 0.03 | 2.99 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.55 ± 0.06 | 3.01 ± 0.06 | 90.3 ± 0.2 | 89.2 ± 0.2 | 255 ± 0 |
| lstm | triggered | 2.39 ± 0.11 | 2.95 ± 0.09 | 90.7 ± 0.5 | 89.5 ± 0.2 | 6 ± 3 |
| lstm | matched_budget | 2.91 ± 0.21 | 4.16 ± 0.89 | 88.9 ± 0.8 | 85.0 ± 3.3 | 6 ± 3 |
| bilstm | static | 2.42 ± 0.12 | 3.54 ± 0.34 | 90.7 ± 0.4 | 87.3 ± 1.2 | 0 ± 0 |
| bilstm | monthly | 2.66 ± 0.10 | 3.04 ± 0.12 | 89.8 ± 0.4 | 89.1 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.43 ± 0.10 | 2.98 ± 0.04 | 90.7 ± 0.4 | 89.3 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 2.19 ± 0.12 | 2.87 ± 0.35 | 91.7 ± 0.4 | 90.0 ± 1.1 | 4 ± 1 |
| bilstm | matched_budget | 2.87 ± 0.59 | 4.28 ± 1.51 | 89.1 ± 2.1 | 84.4 ± 5.5 | 4 ± 1 |
| attention_lstm | static | 2.46 ± 0.12 | 3.63 ± 0.36 | 90.6 ± 0.4 | 87.0 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 2.47 ± 0.03 | 2.80 ± 0.14 | 90.5 ± 0.1 | 89.8 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.30 ± 0.03 | 2.74 ± 0.07 | 91.0 ± 0.1 | 90.1 ± 0.2 | 255 ± 0 |
| attention_lstm | triggered | 1.99 ± 0.04 | 2.60 ± 0.13 | 92.3 ± 0.1 | 90.9 ± 0.4 | 3 ± 0 |
| attention_lstm | matched_budget | 2.48 ± 0.43 | 3.52 ± 1.05 | 90.4 ± 1.6 | 87.3 ± 3.9 | 3 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.49 | 0.44 | 5 of 5 |
| bilstm | -0.68 | 0.48 | 5 of 5 |
| lstm | -0.52 | 0.30 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-08, 03-30 |
| 2 | all models | 12-18, 02-08, 03-30 |
| 3 | all models | 12-18, 02-08, 03-30 |
| 4 | all models | 12-18, 02-08, 03-30 |
| 5 | all models | 12-18, 02-08, 03-30 |

