# Run 20261117_0919

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; KSWIN {'window_size': 60, 'stat_size': 14, 'alpha': 0.005}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 3.14 ± 1.06 | 4.85 ± 1.66 | 87.9 ± 4.3 | 82.3 ± 6.4 | 0 ± 0 |
| lstm | monthly | 2.68 ± 0.05 | 3.00 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.52 ± 0.04 | 2.99 ± 0.08 | 90.4 ± 0.2 | 89.2 ± 0.3 | 255 ± 0 |
| lstm | triggered | 2.97 ± 0.25 | 4.11 ± 0.70 | 88.6 ± 1.0 | 85.0 ± 2.6 | 5 ± 3 |
| lstm | matched_budget | 2.75 ± 0.31 | 3.38 ± 0.41 | 89.5 ± 1.1 | 87.8 ± 1.5 | 5 ± 3 |
| bilstm | static | 2.42 ± 0.12 | 3.50 ± 0.34 | 90.7 ± 0.4 | 87.4 ± 1.3 | 0 ± 0 |
| bilstm | monthly | 2.67 ± 0.10 | 3.08 ± 0.13 | 89.8 ± 0.4 | 89.0 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.46 ± 0.12 | 2.98 ± 0.04 | 90.6 ± 0.4 | 89.3 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 2.47 ± 0.29 | 3.35 ± 0.58 | 90.5 ± 1.0 | 88.0 ± 2.1 | 5 ± 3 |
| bilstm | matched_budget | 2.63 ± 0.40 | 3.29 ± 0.54 | 89.9 ± 1.4 | 88.1 ± 1.9 | 5 ± 3 |
| attention_lstm | static | 2.69 ± 0.14 | 4.27 ± 0.29 | 89.7 ± 0.5 | 84.6 ± 1.1 | 0 ± 0 |
| attention_lstm | monthly | 2.46 ± 0.09 | 2.77 ± 0.19 | 90.5 ± 0.3 | 89.9 ± 0.7 | 9 ± 0 |
| attention_lstm | constant | 2.28 ± 0.03 | 2.75 ± 0.06 | 91.1 ± 0.1 | 90.0 ± 0.2 | 255 ± 0 |
| attention_lstm | triggered | 2.83 ± 0.44 | 4.04 ± 0.61 | 89.3 ± 1.6 | 85.4 ± 2.3 | 5 ± 3 |
| attention_lstm | matched_budget | 2.63 ± 0.25 | 3.56 ± 0.20 | 89.9 ± 0.9 | 87.1 ± 0.8 | 5 ± 3 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | +0.21 | 0.51 | 1 of 5 |
| bilstm | -0.16 | 0.53 | 2 of 5 |
| lstm | +0.22 | 0.42 | 2 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 02-28, 04-16 |
| 1 | all models | 04-12 |
| 2 | all models | 04-10 |
| 3 | all models | 04-11 |
| 4 | all models | 12-27, 02-21, 04-16 |

