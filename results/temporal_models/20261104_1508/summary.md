# Run 20261104_1508

Target `t7` (days t+7..t+7), dataset v2; 32 units, dropout 0.2; KSWIN {'window_size': 60, 'stat_size': 14, 'alpha': 0.005}; window 42, 15 epochs at LR 5e-05; episode {'every_k': 7, 'updates': 3, 'cooldown': 14, 'delay': 0}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| lstm | static | 4.64 ± 0.04 | 5.61 ± 0.17 | 81.2 ± 0.2 | 79.4 ± 0.7 | 0 ± 0 |
| lstm | monthly | 4.70 ± 0.02 | 5.81 ± 0.03 | 81.0 ± 0.1 | 78.7 ± 0.1 | 9 ± 0 |
| lstm | constant | 4.53 ± 0.02 | 5.29 ± 0.03 | 81.6 ± 0.1 | 80.4 ± 0.1 | 232 ± 0 |
| lstm | triggered | 4.64 ± 0.08 | 5.62 ± 0.26 | 81.2 ± 0.3 | 79.4 ± 1.0 | 3 ± 2 |
| lstm | matched_budget | 4.66 ± 0.02 | 5.70 ± 0.12 | 81.1 ± 0.1 | 79.1 ± 0.5 | 3 ± 2 |
| bilstm | static | 4.56 ± 0.03 | 5.28 ± 0.10 | 81.5 ± 0.1 | 80.7 ± 0.4 | 0 ± 0 |
| bilstm | monthly | 4.69 ± 0.05 | 5.73 ± 0.13 | 81.0 ± 0.2 | 78.9 ± 0.5 | 9 ± 0 |
| bilstm | constant | 4.57 ± 0.01 | 5.39 ± 0.05 | 81.5 ± 0.0 | 80.0 ± 0.2 | 232 ± 0 |
| bilstm | triggered | 4.58 ± 0.07 | 5.35 ± 0.24 | 81.4 ± 0.3 | 80.4 ± 0.9 | 3 ± 2 |
| bilstm | matched_budget | 4.61 ± 0.05 | 5.49 ± 0.14 | 81.3 ± 0.2 | 79.9 ± 0.5 | 3 ± 2 |
| attention_lstm | static | 4.58 ± 0.02 | 5.42 ± 0.06 | 81.4 ± 0.1 | 80.2 ± 0.2 | 0 ± 0 |
| attention_lstm | monthly | 4.67 ± 0.01 | 5.68 ± 0.04 | 81.1 ± 0.0 | 79.2 ± 0.2 | 9 ± 0 |
| attention_lstm | constant | 4.58 ± 0.03 | 5.35 ± 0.02 | 81.5 ± 0.1 | 80.2 ± 0.1 | 232 ± 0 |
| attention_lstm | triggered | 4.59 ± 0.04 | 5.44 ± 0.12 | 81.4 ± 0.2 | 80.1 ± 0.4 | 3 ± 2 |
| attention_lstm | matched_budget | 4.61 ± 0.02 | 5.51 ± 0.05 | 81.4 ± 0.1 | 79.8 ± 0.2 | 3 ± 2 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.01 | 0.03 | 3 of 5 |
| bilstm | -0.03 | 0.08 | 3 of 5 |
| lstm | -0.02 | 0.07 | 3 of 5 |


## KSWIN alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 0 | all models | 01-10 |
| 1 | all models | 11-22, 05-09 |
| 3 | all models | 01-06 |
| 4 | all models | 01-12, 05-10 |

