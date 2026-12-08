# Run 20261111_1712

Target `week` (days t+1..t+7), dataset v3; 128 units, dropout 0.2; KSWIN {'window_size': 90, 'stat_size': 21, 'alpha': 0.001}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 5, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.75 ± 0.35 | 3.92 ± 0.87 | 89.3 ± 1.3 | 85.6 ± 3.3 | 0 ± 0 |
| lstm | monthly | 2.40 ± 0.09 | 2.39 ± 0.19 | 90.5 ± 0.3 | 91.0 ± 0.7 | 9 ± 0 |
| lstm | constant | 2.37 ± 0.06 | 2.67 ± 0.14 | 90.7 ± 0.2 | 90.1 ± 0.5 | 255 ± 0 |
| lstm | triggered | 2.42 ± 0.24 | 3.07 ± 0.39 | 90.6 ± 0.8 | 88.7 ± 1.5 | 5 ± 0 |
| lstm | matched_budget | 3.06 ± 0.12 | 4.66 ± 0.24 | 88.0 ± 0.4 | 82.5 ± 0.9 | 5 ± 0 |
| bilstm | static | 2.62 ± 0.22 | 3.50 ± 0.60 | 89.8 ± 0.8 | 87.2 ± 2.3 | 0 ± 0 |
| bilstm | monthly | 2.50 ± 0.03 | 2.51 ± 0.08 | 90.1 ± 0.1 | 90.6 ± 0.3 | 9 ± 0 |
| bilstm | constant | 2.34 ± 0.08 | 2.51 ± 0.20 | 90.8 ± 0.3 | 90.7 ± 0.7 | 255 ± 0 |
| bilstm | triggered | 2.34 ± 0.21 | 2.83 ± 0.26 | 90.9 ± 0.8 | 89.7 ± 1.0 | 5 ± 0 |
| bilstm | matched_budget | 3.14 ± 0.05 | 4.80 ± 0.15 | 87.7 ± 0.2 | 82.0 ± 0.6 | 5 ± 0 |
| attention_lstm | static | 2.76 ± 0.11 | 4.03 ± 0.21 | 89.2 ± 0.4 | 85.2 ± 0.8 | 0 ± 0 |
| attention_lstm | monthly | 2.24 ± 0.05 | 2.21 ± 0.06 | 91.1 ± 0.2 | 91.8 ± 0.3 | 9 ± 0 |
| attention_lstm | constant | 2.19 ± 0.04 | 2.40 ± 0.10 | 91.3 ± 0.2 | 91.1 ± 0.4 | 255 ± 0 |
| attention_lstm | triggered | 2.26 ± 0.09 | 3.05 ± 0.16 | 91.1 ± 0.3 | 88.8 ± 0.5 | 5 ± 0 |
| attention_lstm | matched_budget | 2.64 ± 0.03 | 3.77 ± 0.06 | 89.6 ± 0.1 | 85.9 ± 0.2 | 5 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.38 | 0.09 | 5 of 5 |
| bilstm | -0.79 | 0.17 | 5 of 5 |
| lstm | -0.64 | 0.33 | 5 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 01-07 |
| 1 | all models | 01-24 |
| 2 | all models | 01-07 |
| 3 | all models | 01-19 |
| 4 | all models | 01-05 |

