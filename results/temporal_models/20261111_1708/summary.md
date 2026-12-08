# Run 20261111_1708

Target `week` (days t+1..t+7), dataset v3; 128 units, dropout 0.2; KSWIN {'window_size': 90, 'stat_size': 21, 'alpha': 0.001}; window 45, 25 epochs at LR 0.005; episode {'every_k': 7, 'updates': 5, 'cooldown': 14, 'delay': 14}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.75 ± 0.35 | 3.92 ± 0.87 | 89.3 ± 1.3 | 85.6 ± 3.3 | 0 ± 0 |
| lstm | monthly | 2.55 ± 0.08 | 2.79 ± 0.11 | 90.0 ± 0.3 | 89.6 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.30 ± 0.09 | 2.35 ± 0.16 | 90.9 ± 0.4 | 91.3 ± 0.6 | 255 ± 0 |
| lstm | triggered | 2.69 ± 0.49 | 3.20 ± 0.63 | 89.7 ± 1.6 | 88.2 ± 2.4 | 5 ± 0 |
| lstm | matched_budget | 2.87 ± 0.20 | 4.09 ± 0.43 | 88.8 ± 0.8 | 84.7 ± 1.7 | 5 ± 0 |
| bilstm | static | 2.62 ± 0.22 | 3.50 ± 0.60 | 89.8 ± 0.8 | 87.2 ± 2.3 | 0 ± 0 |
| bilstm | monthly | 2.49 ± 0.05 | 2.59 ± 0.06 | 90.2 ± 0.2 | 90.2 ± 0.3 | 9 ± 0 |
| bilstm | constant | 2.39 ± 0.10 | 2.25 ± 0.18 | 90.6 ± 0.4 | 91.7 ± 0.7 | 255 ± 0 |
| bilstm | triggered | 2.73 ± 0.46 | 3.01 ± 0.63 | 89.6 ± 1.6 | 89.0 ± 2.4 | 5 ± 0 |
| bilstm | matched_budget | 2.82 ± 0.14 | 3.77 ± 0.17 | 89.1 ± 0.5 | 86.0 ± 0.6 | 5 ± 0 |
| attention_lstm | static | 2.76 ± 0.11 | 4.03 ± 0.21 | 89.2 ± 0.4 | 85.2 ± 0.8 | 0 ± 0 |
| attention_lstm | monthly | 2.32 ± 0.05 | 2.26 ± 0.13 | 90.8 ± 0.2 | 91.6 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.20 ± 0.07 | 2.34 ± 0.14 | 91.3 ± 0.3 | 91.4 ± 0.5 | 255 ± 0 |
| attention_lstm | triggered | 2.46 ± 0.22 | 3.20 ± 0.28 | 90.4 ± 0.7 | 88.2 ± 1.1 | 5 ± 0 |
| attention_lstm | matched_budget | 2.38 ± 0.08 | 3.15 ± 0.18 | 90.6 ± 0.3 | 88.3 ± 0.7 | 5 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.08 | 0.28 | 2 of 5 |
| bilstm | -0.09 | 0.51 | 3 of 5 |
| lstm | -0.17 | 0.49 | 3 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 01-07 |
| 1 | all models | 01-24 |
| 2 | all models | 01-07 |
| 3 | all models | 01-19 |
| 4 | all models | 01-05 |

