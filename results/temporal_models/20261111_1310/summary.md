# Run 20261111_1310

Target `t7` (days t+7..t+7), dataset v2; 16 units, dropout 0.0; KSWIN {'window_size': 90, 'stat_size': 21, 'alpha': 0.001}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.87 ± 0.24 | 5.87 ± 0.63 | 81.9 ± 0.9 | 80.2 ± 2.3 | 0 ± 0 |
| lstm | monthly | 4.52 ± 0.07 | 4.88 ± 0.20 | 83.2 ± 0.3 | 83.4 ± 0.7 | 9 ± 0 |
| lstm | constant | 4.39 ± 0.03 | 4.68 ± 0.04 | 83.6 ± 0.1 | 84.2 ± 0.1 | 255 ± 0 |
| lstm | triggered | 4.72 ± 0.11 | 5.12 ± 0.27 | 82.6 ± 0.4 | 82.6 ± 1.0 | 3 ± 0 |
| lstm | matched_budget | 4.61 ± 0.09 | 5.12 ± 0.38 | 82.9 ± 0.3 | 82.7 ± 1.4 | 3 ± 0 |
| bilstm | static | 4.64 ± 0.19 | 5.05 ± 0.68 | 82.8 ± 0.7 | 83.0 ± 2.4 | 0 ± 0 |
| bilstm | monthly | 4.49 ± 0.06 | 4.71 ± 0.25 | 83.3 ± 0.2 | 84.1 ± 0.9 | 9 ± 0 |
| bilstm | constant | 4.37 ± 0.02 | 4.54 ± 0.09 | 83.7 ± 0.1 | 84.7 ± 0.3 | 255 ± 0 |
| bilstm | triggered | 4.57 ± 0.05 | 4.67 ± 0.32 | 83.1 ± 0.2 | 84.3 ± 1.1 | 3 ± 0 |
| bilstm | matched_budget | 4.49 ± 0.10 | 4.71 ± 0.34 | 83.3 ± 0.3 | 84.1 ± 1.2 | 3 ± 0 |
| attention_lstm | static | 4.82 ± 0.21 | 5.70 ± 0.63 | 82.1 ± 0.8 | 80.8 ± 2.3 | 0 ± 0 |
| attention_lstm | monthly | 4.61 ± 0.08 | 5.03 ± 0.25 | 82.9 ± 0.2 | 82.9 ± 0.9 | 9 ± 0 |
| attention_lstm | constant | 4.49 ± 0.06 | 4.84 ± 0.15 | 83.3 ± 0.2 | 83.6 ± 0.5 | 255 ± 0 |
| attention_lstm | triggered | 4.71 ± 0.13 | 5.13 ± 0.56 | 82.6 ± 0.5 | 82.6 ± 2.0 | 3 ± 0 |
| attention_lstm | matched_budget | 4.62 ± 0.12 | 5.20 ± 0.48 | 82.8 ± 0.4 | 82.5 ± 1.7 | 3 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.09 | 0.03 | 0 of 5 |
| bilstm | +0.08 | 0.07 | 0 of 5 |
| lstm | +0.11 | 0.06 | 0 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 01-07 |
| 1 | all models | 01-24 |
| 2 | all models | 01-07 |
| 3 | all models | 01-19 |
| 4 | all models | 01-05 |

