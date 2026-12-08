# Run 20261117_1124

Target `month` (days t+1..t+30), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 8, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 2.45 ± 0.29 | 3.29 ± 0.57 | 90.7 ± 1.1 | 87.5 ± 2.2 | 0 ± 0 |
| lstm | monthly | 2.07 ± 0.08 | 2.27 ± 0.15 | 92.1 ± 0.3 | 91.2 ± 0.6 | 8 ± 0 |
| lstm | constant | 1.81 ± 0.08 | 2.16 ± 0.12 | 93.0 ± 0.3 | 91.5 ± 0.5 | 232 ± 0 |
| lstm | triggered | 1.73 ± 0.08 | 1.98 ± 0.38 | 93.2 ± 0.3 | 92.2 ± 1.5 | 9 ± 0 |
| lstm | matched_budget | 1.93 ± 0.06 | 2.04 ± 0.20 | 92.6 ± 0.2 | 92.0 ± 0.8 | 9 ± 0 |
| bilstm | static | 2.30 ± 0.29 | 3.02 ± 0.64 | 91.2 ± 1.1 | 88.5 ± 2.5 | 0 ± 0 |
| bilstm | monthly | 1.96 ± 0.03 | 2.14 ± 0.11 | 92.4 ± 0.1 | 91.7 ± 0.4 | 8 ± 0 |
| bilstm | constant | 1.72 ± 0.03 | 1.98 ± 0.08 | 93.3 ± 0.1 | 92.2 ± 0.3 | 232 ± 0 |
| bilstm | triggered | 1.64 ± 0.08 | 1.81 ± 0.34 | 93.5 ± 0.3 | 92.9 ± 1.4 | 9 ± 0 |
| bilstm | matched_budget | 1.83 ± 0.07 | 1.97 ± 0.16 | 92.9 ± 0.2 | 92.4 ± 0.6 | 9 ± 0 |
| attention_lstm | static | 2.21 ± 0.09 | 3.02 ± 0.12 | 91.6 ± 0.3 | 88.5 ± 0.5 | 0 ± 0 |
| attention_lstm | monthly | 1.75 ± 0.04 | 2.03 ± 0.11 | 93.2 ± 0.2 | 92.1 ± 0.4 | 8 ± 0 |
| attention_lstm | constant | 1.63 ± 0.05 | 1.83 ± 0.09 | 93.7 ± 0.2 | 92.8 ± 0.3 | 232 ± 0 |
| attention_lstm | triggered | 1.42 ± 0.05 | 1.59 ± 0.08 | 94.3 ± 0.2 | 93.7 ± 0.3 | 9 ± 0 |
| attention_lstm | matched_budget | 1.86 ± 0.07 | 2.17 ± 0.20 | 92.8 ± 0.3 | 91.6 ± 0.8 | 9 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.44 | 0.06 | 5 of 5 |
| bilstm | -0.19 | 0.09 | 5 of 5 |
| lstm | -0.20 | 0.05 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-26, 02-12, 04-04 |
| 1 | all models | 12-26, 02-12, 04-04 |
| 2 | all models | 12-26, 02-12, 04-04 |
| 3 | all models | 12-26, 02-12, 04-04 |
| 4 | all models | 12-26, 02-12, 04-04 |

