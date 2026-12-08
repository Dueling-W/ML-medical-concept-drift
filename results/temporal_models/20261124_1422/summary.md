# Run 20261124_1422

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 8, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0, 'err_window': 7, 'rec_thresh': np.float64(13.288450549175412)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.68 ± 0.11 | 4.17 ± 0.32 | 89.8 ± 0.4 | 85.0 ± 1.2 | 0 ± 0 |
| lstm | monthly | 2.67 ± 0.03 | 2.99 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.55 ± 0.06 | 3.01 ± 0.06 | 90.3 ± 0.2 | 89.2 ± 0.2 | 255 ± 0 |
| lstm | triggered | 2.23 ± 0.07 | 2.80 ± 0.17 | 91.4 ± 0.3 | 90.0 ± 0.6 | 4 ± 1 |
| lstm | matched_budget | 2.97 ± 0.20 | 4.02 ± 0.87 | 88.7 ± 0.7 | 85.4 ± 3.2 | 4 ± 1 |
| bilstm | static | 2.42 ± 0.12 | 3.54 ± 0.34 | 90.7 ± 0.4 | 87.3 ± 1.2 | 0 ± 0 |
| bilstm | monthly | 2.66 ± 0.10 | 3.04 ± 0.12 | 89.8 ± 0.4 | 89.1 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.43 ± 0.10 | 2.98 ± 0.04 | 90.7 ± 0.4 | 89.3 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 2.14 ± 0.10 | 2.61 ± 0.20 | 91.7 ± 0.3 | 90.8 ± 0.7 | 3 ± 1 |
| bilstm | matched_budget | 2.76 ± 0.47 | 4.00 ± 1.20 | 89.5 ± 1.7 | 85.5 ± 4.4 | 3 ± 1 |
| attention_lstm | static | 2.46 ± 0.12 | 3.63 ± 0.36 | 90.6 ± 0.4 | 87.0 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 2.47 ± 0.03 | 2.80 ± 0.14 | 90.5 ± 0.1 | 89.8 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.30 ± 0.03 | 2.74 ± 0.07 | 91.0 ± 0.1 | 90.1 ± 0.2 | 255 ± 0 |
| attention_lstm | triggered | 2.17 ± 0.20 | 2.66 ± 0.13 | 91.5 ± 0.9 | 90.6 ± 0.4 | 5 ± 2 |
| attention_lstm | matched_budget | 2.67 ± 0.37 | 3.31 ± 0.40 | 89.7 ± 1.3 | 88.0 ± 1.5 | 5 ± 2 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.50 | 0.27 | 5 of 5 |
| bilstm | -0.62 | 0.47 | 5 of 5 |
| lstm | -0.74 | 0.24 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-26, 02-12, 04-04 |
| 2 | all models | 12-26, 02-12, 04-04 |
| 3 | all models | 12-26, 02-12, 04-04 |
| 4 | all models | 12-26, 02-12, 04-04 |
| 5 | all models | 12-26, 02-12, 04-04 |

