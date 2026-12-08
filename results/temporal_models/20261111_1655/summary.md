# Run 20261111_1655

Target `week` (days t+1..t+7), dataset v3; 128 units, dropout 0.2; KSWIN {'window_size': 90, 'stat_size': 21, 'alpha': 0.001}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 3.19 ± 0.33 | 4.48 ± 0.64 | 87.5 ± 1.3 | 83.3 ± 2.4 | 0 ± 0 |
| lstm | monthly | 2.44 ± 0.16 | 2.52 ± 0.26 | 90.4 ± 0.6 | 90.6 ± 0.9 | 9 ± 0 |
| lstm | constant | 2.36 ± 0.07 | 2.58 ± 0.19 | 90.7 ± 0.3 | 90.5 ± 0.7 | 255 ± 0 |
| lstm | triggered | 2.51 ± 0.19 | 3.14 ± 0.40 | 90.1 ± 0.8 | 88.3 ± 1.6 | 3 ± 0 |
| lstm | matched_budget | 2.53 ± 0.08 | 3.16 ± 0.29 | 90.0 ± 0.4 | 88.2 ± 1.1 | 3 ± 0 |
| bilstm | static | 3.32 ± 0.19 | 4.60 ± 0.34 | 86.9 ± 0.8 | 82.8 ± 1.3 | 0 ± 0 |
| bilstm | monthly | 2.50 ± 0.05 | 2.52 ± 0.14 | 90.1 ± 0.2 | 90.5 ± 0.5 | 9 ± 0 |
| bilstm | constant | 2.42 ± 0.06 | 2.48 ± 0.08 | 90.5 ± 0.2 | 90.8 ± 0.3 | 255 ± 0 |
| bilstm | triggered | 2.65 ± 0.15 | 3.36 ± 0.32 | 89.5 ± 0.6 | 87.4 ± 1.3 | 3 ± 0 |
| bilstm | matched_budget | 2.61 ± 0.06 | 3.23 ± 0.11 | 89.6 ± 0.3 | 87.9 ± 0.5 | 3 ± 0 |
| attention_lstm | static | 3.66 ± 0.35 | 5.30 ± 0.61 | 85.6 ± 1.4 | 80.1 ± 2.3 | 0 ± 0 |
| attention_lstm | monthly | 2.28 ± 0.08 | 2.51 ± 0.18 | 91.0 ± 0.3 | 90.6 ± 0.7 | 9 ± 0 |
| attention_lstm | constant | 2.26 ± 0.04 | 2.50 ± 0.09 | 91.0 ± 0.1 | 90.7 ± 0.3 | 255 ± 0 |
| attention_lstm | triggered | 2.89 ± 0.10 | 3.80 ± 0.45 | 88.6 ± 0.4 | 85.7 ± 1.8 | 3 ± 0 |
| attention_lstm | matched_budget | 2.77 ± 0.11 | 3.70 ± 0.29 | 89.0 ± 0.4 | 86.1 ± 1.1 | 3 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.12 | 0.05 | 0 of 5 |
| bilstm | +0.04 | 0.11 | 2 of 5 |
| lstm | -0.02 | 0.13 | 3 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 01-07 |
| 1 | all models | 01-24 |
| 2 | all models | 01-07 |
| 3 | all models | 01-19 |
| 4 | all models | 01-05 |

