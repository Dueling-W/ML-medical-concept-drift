# Run 20261125_0817

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 14}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(13.280688820016657)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.68 ± 0.11 | 4.17 ± 0.32 | 89.8 ± 0.4 | 85.0 ± 1.2 | 0 ± 0 |
| lstm | monthly | 2.67 ± 0.03 | 2.99 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.48 ± 0.09 | 3.14 ± 0.11 | 90.6 ± 0.3 | 88.7 ± 0.4 | 255 ± 0 |
| lstm | triggered | 2.42 ± 0.04 | 2.93 ± 0.08 | 90.6 ± 0.2 | 89.6 ± 0.3 | 8 ± 1 |
| lstm | matched_budget | 2.75 ± 0.07 | 3.16 ± 0.11 | 89.5 ± 0.2 | 88.6 ± 0.4 | 8 ± 1 |
| bilstm | static | 2.42 ± 0.12 | 3.54 ± 0.34 | 90.7 ± 0.4 | 87.3 ± 1.2 | 0 ± 0 |
| bilstm | monthly | 2.66 ± 0.10 | 3.04 ± 0.12 | 89.8 ± 0.4 | 89.1 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.34 ± 0.04 | 3.10 ± 0.10 | 91.1 ± 0.1 | 88.8 ± 0.4 | 255 ± 0 |
| bilstm | triggered | 2.48 ± 0.11 | 3.05 ± 0.22 | 90.3 ± 0.4 | 89.5 ± 0.6 | 8 ± 0 |
| bilstm | matched_budget | 2.73 ± 0.08 | 3.38 ± 0.07 | 89.6 ± 0.3 | 87.8 ± 0.3 | 8 ± 0 |
| attention_lstm | static | 2.46 ± 0.12 | 3.63 ± 0.36 | 90.6 ± 0.4 | 87.0 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 2.47 ± 0.03 | 2.80 ± 0.14 | 90.5 ± 0.1 | 89.8 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.41 ± 0.07 | 2.95 ± 0.29 | 90.7 ± 0.3 | 89.3 ± 1.1 | 255 ± 0 |
| attention_lstm | triggered | 2.16 ± 0.22 | 2.51 ± 0.12 | 91.6 ± 0.9 | 91.2 ± 0.3 | 6 ± 1 |
| attention_lstm | matched_budget | 2.66 ± 0.26 | 3.48 ± 0.11 | 89.8 ± 0.9 | 87.4 ± 0.4 | 6 ± 1 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.50 | 0.24 | 5 of 5 |
| bilstm | -0.25 | 0.18 | 5 of 5 |
| lstm | -0.33 | 0.07 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-14, 03-12, 03-31 |
| 2 | all models | 12-18, 02-14, 03-12, 03-31 |
| 3 | all models | 12-18, 02-14, 03-12, 03-31 |
| 4 | all models | 12-18, 02-14, 03-12, 03-31 |
| 5 | all models | 12-18, 02-14, 03-12, 03-31 |

