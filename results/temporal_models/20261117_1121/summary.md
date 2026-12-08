# Run 20261117_1121

Target `day1` (days t+1..t+1), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 8, 'rearm_days': 28}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.90 ± 0.29 | 6.43 ± 0.64 | 81.7 ± 1.1 | 78.1 ± 2.2 | 0 ± 0 |
| lstm | monthly | 4.89 ± 0.12 | 5.75 ± 0.29 | 81.8 ± 0.3 | 80.2 ± 0.9 | 9 ± 0 |
| lstm | constant | 4.85 ± 0.21 | 5.78 ± 0.23 | 82.0 ± 0.5 | 80.1 ± 0.8 | 261 ± 0 |
| lstm | triggered | 4.64 ± 0.05 | 5.44 ± 0.12 | 82.7 ± 0.2 | 81.3 ± 0.4 | 9 ± 0 |
| lstm | matched_budget | 4.93 ± 0.14 | 5.60 ± 0.21 | 81.7 ± 0.5 | 80.7 ± 0.7 | 9 ± 0 |
| bilstm | static | 4.72 ± 0.21 | 5.92 ± 0.60 | 82.4 ± 0.8 | 79.8 ± 2.1 | 0 ± 0 |
| bilstm | monthly | 5.04 ± 0.09 | 6.13 ± 0.24 | 81.3 ± 0.3 | 79.3 ± 0.8 | 9 ± 0 |
| bilstm | constant | 4.81 ± 0.08 | 5.93 ± 0.06 | 82.1 ± 0.3 | 79.9 ± 0.2 | 261 ± 0 |
| bilstm | triggered | 4.74 ± 0.07 | 5.39 ± 0.19 | 82.4 ± 0.3 | 81.6 ± 0.6 | 9 ± 0 |
| bilstm | matched_budget | 4.98 ± 0.10 | 5.53 ± 0.07 | 81.6 ± 0.4 | 81.0 ± 0.2 | 9 ± 0 |
| attention_lstm | static | 4.73 ± 0.11 | 6.09 ± 0.27 | 82.3 ± 0.4 | 79.2 ± 0.9 | 0 ± 0 |
| attention_lstm | monthly | 5.02 ± 0.11 | 5.34 ± 0.15 | 81.0 ± 0.3 | 81.7 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 4.50 ± 0.06 | 5.19 ± 0.05 | 83.0 ± 0.3 | 82.2 ± 0.2 | 261 ± 0 |
| attention_lstm | triggered | 4.67 ± 0.20 | 5.65 ± 0.45 | 82.7 ± 0.6 | 80.8 ± 1.4 | 9 ± 0 |
| attention_lstm | matched_budget | 4.78 ± 0.10 | 5.14 ± 0.09 | 82.0 ± 0.2 | 82.3 ± 0.3 | 9 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.11 | 0.29 | 3 of 5 |
| bilstm | -0.24 | 0.16 | 5 of 5 |
| lstm | -0.29 | 0.14 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 12-26, 02-12, 04-04 |
| 1 | all models | 12-26, 02-12, 04-04 |
| 2 | all models | 12-26, 02-12, 04-04 |
| 3 | all models | 12-26, 02-12, 04-04 |
| 4 | all models | 12-26, 02-12, 04-04 |

