# Run 20261104_1635

Target `t7` (days t+7..t+7), dataset v2; 64 units, dropout 0.1; KSWIN {'window_size': 60, 'stat_size': 14, 'alpha': 0.005}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.70 ± 0.12 | 5.48 ± 0.38 | 82.6 ± 0.4 | 81.6 ± 1.3 | 0 ± 0 |
| lstm | monthly | 4.43 ± 0.04 | 4.69 ± 0.12 | 83.5 ± 0.1 | 84.1 ± 0.4 | 9 ± 0 |
| lstm | constant | 4.33 ± 0.02 | 4.57 ± 0.03 | 83.8 ± 0.1 | 84.5 ± 0.1 | 255 ± 0 |
| lstm | triggered | 4.52 ± 0.13 | 4.92 ± 0.40 | 83.2 ± 0.4 | 83.4 ± 1.3 | 5 ± 3 |
| lstm | matched_budget | 4.39 ± 0.18 | 4.60 ± 0.55 | 83.6 ± 0.6 | 84.5 ± 1.9 | 5 ± 3 |
| bilstm | static | 4.67 ± 0.16 | 5.12 ± 0.46 | 82.6 ± 0.6 | 82.8 ± 1.6 | 0 ± 0 |
| bilstm | monthly | 4.48 ± 0.04 | 4.67 ± 0.10 | 83.3 ± 0.1 | 84.2 ± 0.4 | 9 ± 0 |
| bilstm | constant | 4.41 ± 0.02 | 4.58 ± 0.03 | 83.6 ± 0.1 | 84.5 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 4.60 ± 0.11 | 4.74 ± 0.17 | 83.0 ± 0.4 | 84.1 ± 0.6 | 5 ± 3 |
| bilstm | matched_budget | 4.43 ± 0.07 | 4.53 ± 0.13 | 83.5 ± 0.3 | 84.8 ± 0.4 | 5 ± 3 |
| attention_lstm | static | 4.65 ± 0.01 | 5.19 ± 0.10 | 82.7 ± 0.0 | 82.6 ± 0.4 | 0 ± 0 |
| attention_lstm | monthly | 4.54 ± 0.02 | 4.84 ± 0.05 | 83.1 ± 0.1 | 83.5 ± 0.2 | 9 ± 0 |
| attention_lstm | constant | 4.44 ± 0.05 | 4.58 ± 0.03 | 83.5 ± 0.2 | 84.5 ± 0.1 | 255 ± 0 |
| attention_lstm | triggered | 4.56 ± 0.10 | 4.77 ± 0.33 | 83.1 ± 0.3 | 84.0 ± 1.1 | 5 ± 3 |
| attention_lstm | matched_budget | 4.52 ± 0.09 | 4.81 ± 0.29 | 83.2 ± 0.3 | 83.8 ± 0.9 | 5 ± 3 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.05 | 0.08 | 1 of 5 |
| bilstm | +0.17 | 0.15 | 0 of 5 |
| lstm | +0.13 | 0.10 | 0 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-30, 03-26 |
| 1 | all models | 01-06, 05-01 |
| 3 | all models | 12-29, 05-01 |
| 4 | all models | 12-29, 03-26 |

