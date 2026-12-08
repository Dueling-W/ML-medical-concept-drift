# Run 20261125_0828

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 14}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 14, 'err_window': 7, 'rec_thresh': np.float64(13.288450549175412)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.68 ± 0.11 | 4.17 ± 0.32 | 89.8 ± 0.4 | 85.0 ± 1.2 | 0 ± 0 |
| lstm | monthly | 2.67 ± 0.03 | 2.99 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.48 ± 0.09 | 3.14 ± 0.11 | 90.6 ± 0.3 | 88.7 ± 0.4 | 255 ± 0 |
| lstm | triggered | 2.44 ± 0.03 | 2.90 ± 0.06 | 90.6 ± 0.1 | 89.6 ± 0.3 | 5 ± 1 |
| lstm | matched_budget | 2.88 ± 0.23 | 3.94 ± 0.54 | 89.1 ± 0.8 | 85.7 ± 1.9 | 5 ± 1 |
| bilstm | static | 2.42 ± 0.12 | 3.54 ± 0.34 | 90.7 ± 0.4 | 87.3 ± 1.2 | 0 ± 0 |
| bilstm | monthly | 2.66 ± 0.10 | 3.04 ± 0.12 | 89.8 ± 0.4 | 89.1 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.34 ± 0.04 | 3.10 ± 0.10 | 91.1 ± 0.1 | 88.8 ± 0.4 | 255 ± 0 |
| bilstm | triggered | 2.14 ± 0.08 | 2.37 ± 0.26 | 91.7 ± 0.3 | 91.5 ± 0.9 | 5 ± 0 |
| bilstm | matched_budget | 2.66 ± 0.32 | 3.04 ± 0.49 | 89.8 ± 1.1 | 89.0 ± 1.8 | 5 ± 0 |
| attention_lstm | static | 2.46 ± 0.12 | 3.63 ± 0.36 | 90.6 ± 0.4 | 87.0 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 2.47 ± 0.03 | 2.80 ± 0.14 | 90.5 ± 0.1 | 89.8 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.41 ± 0.07 | 2.95 ± 0.29 | 90.7 ± 0.3 | 89.3 ± 1.1 | 255 ± 0 |
| attention_lstm | triggered | 2.08 ± 0.08 | 2.42 ± 0.21 | 91.9 ± 0.3 | 91.3 ± 0.8 | 5 ± 0 |
| attention_lstm | matched_budget | 2.77 ± 0.23 | 3.59 ± 0.88 | 89.4 ± 0.8 | 86.9 ± 3.2 | 5 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.69 | 0.28 | 5 of 5 |
| bilstm | -0.52 | 0.26 | 5 of 5 |
| lstm | -0.44 | 0.22 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-14, 03-12, 03-31 |
| 2 | all models | 12-18, 02-14, 03-12, 03-31 |
| 3 | all models | 12-18, 02-14, 03-12, 03-31 |
| 4 | all models | 12-18, 02-14, 03-12, 03-31 |
| 5 | all models | 12-18, 02-14, 03-12, 03-31 |

