# Run 20261109_1425

Target `t7` (days t+7..t+7), dataset v2; 32 units, dropout 0.0; KSWIN {'window_size': 60, 'stat_size': 14, 'alpha': 0.005}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.68 ± 0.15 | 5.33 ± 0.48 | 82.6 ± 0.5 | 82.1 ± 1.7 | 0 ± 0 |
| lstm | monthly | 4.46 ± 0.06 | 4.73 ± 0.15 | 83.4 ± 0.2 | 84.0 ± 0.5 | 9 ± 0 |
| lstm | constant | 4.33 ± 0.02 | 4.57 ± 0.03 | 83.9 ± 0.1 | 84.5 ± 0.1 | 255 ± 0 |
| lstm | triggered | 4.60 ± 0.18 | 4.93 ± 0.62 | 82.9 ± 0.6 | 83.4 ± 2.1 | 5 ± 3 |
| lstm | matched_budget | 4.44 ± 0.25 | 4.74 ± 0.72 | 83.4 ± 0.9 | 84.0 ± 2.5 | 5 ± 3 |
| bilstm | static | 4.52 ± 0.04 | 4.75 ± 0.25 | 83.2 ± 0.1 | 84.1 ± 0.9 | 0 ± 0 |
| bilstm | monthly | 4.51 ± 0.05 | 4.68 ± 0.06 | 83.2 ± 0.2 | 84.2 ± 0.2 | 9 ± 0 |
| bilstm | constant | 4.38 ± 0.03 | 4.54 ± 0.02 | 83.7 ± 0.1 | 84.6 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 4.56 ± 0.13 | 4.56 ± 0.08 | 83.1 ± 0.5 | 84.7 ± 0.3 | 5 ± 3 |
| bilstm | matched_budget | 4.41 ± 0.07 | 4.48 ± 0.08 | 83.6 ± 0.2 | 85.0 ± 0.3 | 5 ± 3 |
| attention_lstm | static | 4.67 ± 0.15 | 5.25 ± 0.45 | 82.6 ± 0.5 | 82.4 ± 1.6 | 0 ± 0 |
| attention_lstm | monthly | 4.56 ± 0.03 | 4.82 ± 0.11 | 83.0 ± 0.1 | 83.7 ± 0.4 | 9 ± 0 |
| attention_lstm | constant | 4.40 ± 0.03 | 4.63 ± 0.05 | 83.6 ± 0.1 | 84.3 ± 0.2 | 255 ± 0 |
| attention_lstm | triggered | 4.55 ± 0.06 | 4.79 ± 0.28 | 83.1 ± 0.2 | 83.9 ± 0.9 | 5 ± 3 |
| attention_lstm | matched_budget | 4.53 ± 0.10 | 4.73 ± 0.30 | 83.2 ± 0.3 | 84.1 ± 1.0 | 5 ± 3 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.02 | 0.08 | 2 of 5 |
| bilstm | +0.15 | 0.13 | 0 of 5 |
| lstm | +0.15 | 0.10 | 0 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-30, 03-26 |
| 1 | all models | 01-06, 05-01 |
| 3 | all models | 12-29, 05-01 |
| 4 | all models | 12-29, 03-26 |

