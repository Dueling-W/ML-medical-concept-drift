# Run 20261104_1629

Target `t7` (days t+7..t+7), dataset v2; 64 units, dropout 0.1; KSWIN {'window_size': 60, 'stat_size': 14, 'alpha': 0.005}; window 42, 45 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.75 ± 0.34 | 5.34 ± 1.04 | 82.4 ± 1.2 | 82.0 ± 3.7 | 0 ± 0 |
| lstm | monthly | 4.59 ± 0.03 | 4.72 ± 0.05 | 83.0 ± 0.1 | 84.0 ± 0.2 | 9 ± 0 |
| lstm | constant | 4.35 ± 0.02 | 4.60 ± 0.04 | 83.8 ± 0.1 | 84.5 ± 0.1 | 255 ± 0 |
| lstm | triggered | 4.69 ± 0.09 | 4.93 ± 0.27 | 82.6 ± 0.3 | 83.4 ± 1.1 | 5 ± 3 |
| lstm | matched_budget | 4.44 ± 0.14 | 4.54 ± 0.37 | 83.5 ± 0.5 | 84.8 ± 1.2 | 5 ± 3 |
| bilstm | static | 4.74 ± 0.33 | 5.45 ± 0.91 | 82.4 ± 1.2 | 81.7 ± 3.3 | 0 ± 0 |
| bilstm | monthly | 4.67 ± 0.04 | 4.93 ± 0.04 | 82.8 ± 0.2 | 83.4 ± 0.2 | 9 ± 0 |
| bilstm | constant | 4.39 ± 0.02 | 4.60 ± 0.05 | 83.7 ± 0.1 | 84.5 ± 0.2 | 255 ± 0 |
| bilstm | triggered | 4.65 ± 0.21 | 4.87 ± 0.44 | 82.8 ± 0.8 | 83.6 ± 1.6 | 5 ± 3 |
| bilstm | matched_budget | 4.47 ± 0.06 | 4.51 ± 0.19 | 83.4 ± 0.2 | 84.9 ± 0.6 | 5 ± 3 |
| attention_lstm | static | 4.76 ± 0.11 | 5.55 ± 0.37 | 82.3 ± 0.4 | 81.3 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 4.76 ± 0.05 | 4.98 ± 0.14 | 82.4 ± 0.1 | 83.2 ± 0.4 | 9 ± 0 |
| attention_lstm | constant | 4.43 ± 0.04 | 4.69 ± 0.04 | 83.5 ± 0.1 | 84.2 ± 0.1 | 255 ± 0 |
| attention_lstm | triggered | 4.72 ± 0.18 | 5.01 ± 0.51 | 82.5 ± 0.6 | 83.1 ± 1.7 | 5 ± 3 |
| attention_lstm | matched_budget | 4.54 ± 0.19 | 4.70 ± 0.63 | 83.1 ± 0.7 | 84.2 ± 2.1 | 5 ± 3 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.18 | 0.22 | 0 of 5 |
| bilstm | +0.17 | 0.25 | 1 of 5 |
| lstm | +0.25 | 0.21 | 0 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-30, 03-26 |
| 1 | all models | 01-06, 05-01 |
| 3 | all models | 12-29, 05-01 |
| 4 | all models | 12-29, 03-26 |

