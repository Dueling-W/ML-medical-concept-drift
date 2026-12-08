# Run 20261109_1429

Target `t7` (days t+7..t+7), dataset v2; 64 units, dropout 0.0; KSWIN {'window_size': 60, 'stat_size': 14, 'alpha': 0.005}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.71 ± 0.12 | 5.46 ± 0.35 | 82.5 ± 0.4 | 81.7 ± 1.2 | 0 ± 0 |
| lstm | monthly | 4.51 ± 0.01 | 4.76 ± 0.05 | 83.3 ± 0.1 | 83.9 ± 0.2 | 9 ± 0 |
| lstm | constant | 4.39 ± 0.03 | 4.62 ± 0.03 | 83.6 ± 0.1 | 84.4 ± 0.1 | 255 ± 0 |
| lstm | triggered | 4.57 ± 0.12 | 4.93 ± 0.40 | 83.0 ± 0.4 | 83.4 ± 1.3 | 5 ± 3 |
| lstm | matched_budget | 4.43 ± 0.20 | 4.60 ± 0.54 | 83.5 ± 0.7 | 84.6 ± 1.8 | 5 ± 3 |
| bilstm | static | 4.71 ± 0.13 | 5.41 ± 0.45 | 82.5 ± 0.5 | 81.8 ± 1.6 | 0 ± 0 |
| bilstm | monthly | 4.56 ± 0.03 | 4.71 ± 0.08 | 83.1 ± 0.1 | 84.1 ± 0.3 | 9 ± 0 |
| bilstm | constant | 4.46 ± 0.02 | 4.63 ± 0.03 | 83.4 ± 0.1 | 84.4 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 4.65 ± 0.12 | 4.94 ± 0.50 | 82.7 ± 0.4 | 83.4 ± 1.7 | 5 ± 3 |
| bilstm | matched_budget | 4.62 ± 0.12 | 4.94 ± 0.43 | 82.9 ± 0.4 | 83.4 ± 1.5 | 5 ± 3 |
| attention_lstm | static | 4.63 ± 0.12 | 4.87 ± 0.30 | 82.9 ± 0.3 | 83.7 ± 1.0 | 0 ± 0 |
| attention_lstm | monthly | 4.61 ± 0.08 | 4.77 ± 0.02 | 82.9 ± 0.2 | 83.8 ± 0.1 | 9 ± 0 |
| attention_lstm | constant | 4.55 ± 0.04 | 4.65 ± 0.05 | 83.1 ± 0.1 | 84.3 ± 0.1 | 255 ± 0 |
| attention_lstm | triggered | 4.65 ± 0.12 | 4.68 ± 0.26 | 82.8 ± 0.4 | 84.3 ± 0.9 | 5 ± 3 |
| attention_lstm | matched_budget | 4.60 ± 0.11 | 4.77 ± 0.22 | 83.0 ± 0.3 | 84.0 ± 0.7 | 5 ± 3 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.05 | 0.04 | 0 of 5 |
| bilstm | +0.03 | 0.10 | 2 of 5 |
| lstm | +0.14 | 0.11 | 0 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-30, 03-26 |
| 1 | all models | 01-06, 05-01 |
| 3 | all models | 12-29, 05-01 |
| 4 | all models | 12-29, 03-26 |

