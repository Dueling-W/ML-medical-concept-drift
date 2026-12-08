# Run 20261111_1635

Target `month` (days t+1..t+30), dataset v3; 128 units, dropout 0.2; KSWIN {'window_size': 90, 'stat_size': 21, 'alpha': 0.001}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.29 ± 0.39 | 3.43 ± 0.72 | 91.0 ± 1.5 | 86.9 ± 2.8 | 0 ± 0 |
| lstm | monthly | 2.02 ± 0.08 | 3.33 ± 0.21 | 92.1 ± 0.3 | 87.2 ± 0.8 | 8 ± 0 |
| lstm | constant | 1.76 ± 0.01 | 2.61 ± 0.05 | 93.1 ± 0.0 | 89.8 ± 0.2 | 232 ± 0 |
| lstm | triggered | 1.94 ± 0.23 | 2.69 ± 0.74 | 92.4 ± 0.8 | 89.7 ± 2.8 | 3 ± 0 |
| lstm | matched_budget | 1.32 ± 0.03 | 2.02 ± 0.14 | 94.7 ± 0.1 | 92.2 ± 0.6 | 3 ± 0 |
| bilstm | static | 2.13 ± 0.32 | 3.24 ± 0.61 | 91.6 ± 1.2 | 87.6 ± 2.4 | 0 ± 0 |
| bilstm | monthly | 2.03 ± 0.05 | 2.96 ± 0.16 | 92.1 ± 0.2 | 88.5 ± 0.6 | 8 ± 0 |
| bilstm | constant | 1.82 ± 0.03 | 2.73 ± 0.05 | 92.9 ± 0.1 | 89.4 ± 0.2 | 232 ± 0 |
| bilstm | triggered | 2.10 ± 0.18 | 2.71 ± 0.70 | 92.0 ± 0.7 | 89.6 ± 2.7 | 3 ± 0 |
| bilstm | matched_budget | 1.45 ± 0.07 | 2.15 ± 0.16 | 94.2 ± 0.2 | 91.7 ± 0.6 | 3 ± 0 |
| attention_lstm | static | 2.02 ± 0.09 | 3.16 ± 0.11 | 92.1 ± 0.4 | 88.0 ± 0.4 | 0 ± 0 |
| attention_lstm | monthly | 2.18 ± 0.04 | 3.39 ± 0.08 | 91.6 ± 0.2 | 87.0 ± 0.3 | 8 ± 0 |
| attention_lstm | constant | 1.97 ± 0.04 | 3.04 ± 0.05 | 92.4 ± 0.1 | 88.4 ± 0.2 | 232 ± 0 |
| attention_lstm | triggered | 2.18 ± 0.03 | 2.70 ± 0.28 | 91.7 ± 0.1 | 89.8 ± 1.1 | 3 ± 0 |
| attention_lstm | matched_budget | 1.48 ± 0.05 | 2.50 ± 0.15 | 94.1 ± 0.2 | 90.4 ± 0.6 | 3 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.71 | 0.06 | 0 of 5 |
| bilstm | +0.65 | 0.14 | 0 of 5 |
| lstm | +0.63 | 0.20 | 0 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 01-07 |
| 1 | all models | 01-24 |
| 2 | all models | 01-07 |
| 3 | all models | 01-19 |
| 4 | all models | 01-05 |

