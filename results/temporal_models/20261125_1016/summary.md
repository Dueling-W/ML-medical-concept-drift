# Run 20261125_1016

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 14}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(13.280688820016657)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| attention_lstm | static | 2.46 ± 0.12 | 3.63 ± 0.36 | 90.6 ± 0.4 | 87.0 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 2.47 ± 0.03 | 2.80 ± 0.14 | 90.5 ± 0.1 | 89.8 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.41 ± 0.07 | 2.95 ± 0.29 | 90.7 ± 0.3 | 89.3 ± 1.1 | 255 ± 0 |
| attention_lstm | triggered | 2.18 ± 0.18 | 2.51 ± 0.12 | 91.5 ± 0.8 | 91.2 ± 0.3 | 6 ± 1 |
| attention_lstm | matched_budget | 2.73 ± 0.30 | 3.55 ± 0.07 | 89.5 ± 1.0 | 87.1 ± 0.2 | 6 ± 1 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.55 | 0.33 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-14, 03-12, 03-31 |
| 2 | all models | 12-18, 02-14, 03-12, 03-31 |
| 3 | all models | 12-18, 02-14, 03-12, 03-31 |
| 4 | all models | 12-18, 02-14, 03-12, 03-31 |
| 5 | all models | 12-18, 02-14, 03-12, 03-31 |

