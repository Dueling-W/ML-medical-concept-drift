# Run 20261117_1131

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 8, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 5, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 3.14 ± 1.06 | 4.85 ± 1.66 | 87.9 ± 4.3 | 82.3 ± 6.4 | 0 ± 0 |
| lstm | monthly | 2.68 ± 0.05 | 3.00 ± 0.13 | 89.9 ± 0.1 | 89.3 ± 0.5 | 9 ± 0 |
| lstm | constant | 2.52 ± 0.04 | 2.99 ± 0.08 | 90.4 ± 0.2 | 89.2 ± 0.3 | 255 ± 0 |
| lstm | triggered | 2.29 ± 0.38 | 2.89 ± 0.53 | 91.1 ± 1.7 | 89.5 ± 2.2 | 15 ± 0 |
| lstm | matched_budget | 2.81 ± 0.08 | 3.03 ± 0.09 | 89.3 ± 0.3 | 89.1 ± 0.3 | 15 ± 0 |
| bilstm | static | 2.42 ± 0.12 | 3.50 ± 0.34 | 90.7 ± 0.4 | 87.4 ± 1.3 | 0 ± 0 |
| bilstm | monthly | 2.67 ± 0.10 | 3.08 ± 0.13 | 89.8 ± 0.4 | 89.0 ± 0.4 | 9 ± 0 |
| bilstm | constant | 2.46 ± 0.12 | 2.98 ± 0.04 | 90.6 ± 0.4 | 89.3 ± 0.1 | 255 ± 0 |
| bilstm | triggered | 2.05 ± 0.06 | 2.56 ± 0.14 | 92.1 ± 0.2 | 90.9 ± 0.5 | 15 ± 0 |
| bilstm | matched_budget | 2.68 ± 0.09 | 3.00 ± 0.08 | 89.6 ± 0.4 | 89.2 ± 0.3 | 15 ± 0 |
| attention_lstm | static | 2.69 ± 0.14 | 4.27 ± 0.29 | 89.7 ± 0.5 | 84.6 ± 1.1 | 0 ± 0 |
| attention_lstm | monthly | 2.46 ± 0.09 | 2.77 ± 0.19 | 90.5 ± 0.3 | 89.9 ± 0.7 | 9 ± 0 |
| attention_lstm | constant | 2.28 ± 0.03 | 2.75 ± 0.06 | 91.1 ± 0.1 | 90.0 ± 0.2 | 255 ± 0 |
| attention_lstm | triggered | 2.11 ± 0.05 | 2.79 ± 0.07 | 91.8 ± 0.2 | 89.9 ± 0.3 | 15 ± 0 |
| attention_lstm | matched_budget | 2.62 ± 0.04 | 2.81 ± 0.06 | 89.8 ± 0.2 | 89.8 ± 0.2 | 15 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.51 | 0.06 | 5 of 5 |
| bilstm | -0.64 | 0.07 | 5 of 5 |
| lstm | -0.52 | 0.38 | 4 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-26, 02-12, 04-04 |
| 1 | all models | 12-26, 02-12, 04-04 |
| 2 | all models | 12-26, 02-12, 04-04 |
| 3 | all models | 12-26, 02-12, 04-04 |
| 4 | all models | 12-26, 02-12, 04-04 |

