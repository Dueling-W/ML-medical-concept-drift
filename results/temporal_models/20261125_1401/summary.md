# Run 20261125_1401

Target `week` (days t+1..t+7), dataset v4; 128 units, dropout 0.2; detector cusum {'k': 0.5, 'h': 4, 'rearm_days': 14}; window 42, 25 epochs at LR 0.001; episode {'every_k': 7, 'updates': 4, 'cooldown': 14, 'delay': 7, 'err_window': 7, 'rec_thresh': np.float64(13.288450549175412)}.

## Mean ± SD over 5 seeds

MAE per day = MAE of the target window / its days. Accuracy: 100 · (1 − |a − f| / max(a, f)).

| model | condition | mae_per_day | mae_dec_feb_per_day | acc | acc_dec_feb | n_updates |
|---|---|---|---|---|---|---|
| attention_lstm | static | 2.46 ± 0.12 | 3.63 ± 0.36 | 90.6 ± 0.4 | 87.0 ± 1.3 | 0 ± 0 |
| attention_lstm | monthly | 2.47 ± 0.03 | 2.80 ± 0.14 | 90.5 ± 0.1 | 89.8 ± 0.5 | 9 ± 0 |
| attention_lstm | constant | 2.43 ± 0.09 | 3.07 ± 0.20 | 90.6 ± 0.3 | 88.9 ± 0.7 | 255 ± 0 |
| attention_lstm | triggered | 2.25 ± 0.18 | 2.47 ± 0.12 | 91.2 ± 0.8 | 91.3 ± 0.3 | 6 ± 0 |
| attention_lstm | matched_budget | 2.98 ± 0.06 | 3.62 ± 0.09 | 88.7 ± 0.2 | 86.9 ± 0.3 | 6 ± 0 |


## Triggered − matched budget, MAE per day, paired by seed (negative = triggered better)

| model | mean | SD | seeds where triggered wins |
|---|---|---|---|
| attention_lstm | -0.73 | 0.22 | 5 of 5 |


## Drift alarms (triggered run; MM-DD)

| seed | model | alarms |
|---|---|---|
| 1 | all models | 12-18, 02-14, 03-12, 03-31 |
| 2 | all models | 12-18, 02-14, 03-12, 03-31 |
| 3 | all models | 12-18, 02-14, 03-12, 03-31 |
| 4 | all models | 12-18, 02-14, 03-12, 03-31 |
| 5 | all models | 12-18, 02-14, 03-12, 03-31 |

