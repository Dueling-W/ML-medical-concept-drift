# Run 20261123_1451

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 8, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0, 'err_window': 7, 'rec_thresh': np.float64(14.428774516122647)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.62 ± 0.14 | 4.02 ± 0.45 | 90.0 ± 0.5 | 85.5 ± 1.7 | 0 ± 0 |
| lstm | monthly | 2.68 ± 0.04 | 2.99 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.53 ± 0.05 | 3.00 ± 0.06 | 90.3 ± 0.2 | 89.2 ± 0.2 | 255 ± 0 |
| lstm | triggered | 2.23 ± 0.07 | 2.76 ± 0.22 | 91.4 ± 0.3 | 90.2 ± 0.8 | 4 ± 1 |
| lstm | matched_budget | 2.86 ± 0.20 | 3.68 ± 0.55 | 89.2 ± 0.7 | 86.7 ± 2.0 | 4 ± 1 |
| bilstm | static | 2.42 ± 0.12 | 3.50 ± 0.34 | 90.7 ± 0.4 | 87.4 ± 1.3 | 0 ± 0 |
| bilstm | monthly | 2.67 ± 0.10 | 3.08 ± 0.13 | 89.8 ± 0.4 | 89.0 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.46 ± 0.12 | 2.98 ± 0.04 | 90.6 ± 0.4 | 89.3 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 2.15 ± 0.09 | 2.60 ± 0.21 | 91.7 ± 0.3 | 90.8 ± 0.7 | 3 ± 1 |
| bilstm | matched_budget | 2.77 ± 0.46 | 4.02 ± 1.18 | 89.4 ± 1.7 | 85.4 ± 4.3 | 3 ± 1 |
| attention_lstm | static | 2.44 ± 0.12 | 3.51 ± 0.38 | 90.6 ± 0.4 | 87.4 ± 1.4 | 0 ± 0 |
| attention_lstm | monthly | 2.50 ± 0.07 | 2.86 ± 0.14 | 90.4 ± 0.2 | 89.6 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.29 ± 0.01 | 2.73 ± 0.07 | 91.1 ± 0.0 | 90.1 ± 0.2 | 255 ± 0 |
| attention_lstm | triggered | 2.11 ± 0.14 | 2.67 ± 0.12 | 91.9 ± 0.6 | 90.6 ± 0.4 | 4 ± 1 |
| attention_lstm | matched_budget | 2.52 ± 0.33 | 3.19 ± 0.33 | 90.3 ± 1.2 | 88.5 ± 1.3 | 4 ± 1 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.42 | 0.29 | 5 of 5 |
| bilstm | -0.62 | 0.46 | 5 of 5 |
| lstm | -0.63 | 0.23 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-26, 02-12, 04-04 |
| 1 | all models | 12-26, 02-12, 04-04 |
| 2 | all models | 12-26, 02-12, 04-04 |
| 3 | all models | 12-26, 02-12, 04-04 |
| 4 | all models | 12-26, 02-12, 04-04 |

