# Week 6 Summary: Tuning, New Targets and New Features

*As of 2026-11-12. Details and run-by-run notes are in `week6_plan.md`. Main runs:
`results/temporal_models/20261111_1558` (weekly target), `20261111_1635` (30-day target) and
`20261111_1310` (t+7 target, dataset v2); all three models, 5 seeds, matched budget.*

## What changed since Week 5

| | Week 5 | Week 6 (main runs) |
|---|---|---|
| Forecast target | daily count on t+7 | **sum of t+1 … t+7** (also t+1 and sum of t+1 … t+30) |
| Inputs (channels) | P&I as-of, weekday, temperature normal (9) | + all-cause admissions, census, patient glucose, patient temperature (**13**, dataset v3) |
| Model | 1 layer, 64 units, dropout 0.1, pre-train LR 1e-2 | 1 layer, **128 units, dropout 0.2**, pre-train LR 3e-3, ≤ 50 epochs |
| KSWIN (window / test window / α) | 60 / 14 / 0.005 | **90 / 21 / 0.001** |
| Fine-tuning | last 42 samples, 25 epochs, LR 1e-3; episode of 3 updates, 7 days apart | unchanged |

Accuracy below is the per-day accuracy from the ICMI work, 100 · (1 − |actual − forecast| /
max(actual, forecast)), averaged over days. MAE is given **per day** for every target (a weekly
MAE divided by 7, a 30-day MAE by 30), so targets can be compared.

## Task 1: Pre-training

**Summer holds no learnable signal at the daily level.** The 76 summer days vary no more than
counting noise (SD 4.29 vs 4.72 for a Poisson count), the correlations at lags 7–13 are within
noise, and ridge regression on every input loses to a flat mean over 3 validation blocks (3.12 vs
3.07). Model size was then fixed by rule, not tuned on the stream.

**Size sensitivity (t+7, v2), LSTM:** triggered beat matched budget only at 16 units (−0.08 per
day, 4 of 4 seeds); at 32 and 64 units matched budget won (+0.17 to +0.19, 0 of 4). Smaller
models move less per update, which favours three updates in a row. Size matters only through
fine-tuning.

**On dataset v3 (weekly target)** ridge still loses to the flat mean over 3 blocks (8.68 vs 7.26
per week). The best Hyperband setting (128 units, dropout 0.2, LR 3e-3) beat the flat mean on
the last validation block (5.48 vs 7.44 per week), and it is the setting used in the main runs.
Longer pre-training (up to 80 epochs, run `20261111_1655`) made the static model worse (3.19 vs
2.75 per day).

## Task 2: KSWIN

A grid of 120 settings was scored on detection only (100 KSWIN seeds on the real stream; 100
shuffled no-drift streams for false alarms), never on stream MAE.

| Setting | Alarm in Dec–Jan | Median delay after Dec 1 | False alarm, no-drift season | Alarm Mar–May |
|---|---|---|---|---|
| Week 5: 60 / 14 / 0.005 | 67% | 32 days (Jan 2) | 42% | 71% |
| **Week 6: 90 / 21 / 0.001** | **87%** | **43 days (Jan 13)** | **5%** | **1%** |

- **Reliability is fixed:** every seed now fires (seed 2 never did in Week 5), and false alarms
  fell from 42% to 5% of no-drift seasons.
- **The delay is not:** about 29 days after Dec 1 is the floor for this monitor. It reads the
  count of day t−7 (the newest complete one), and the test window must then fill with high counts.
- **A 7-day mean monitor is unusable:** neighbouring values share 6 of 7 days, and KS then rejects
  constantly (false alarms in 100% of no-drift seasons).

## Task 4: Targets

| Target | Label usable from | Pre-train / gap / stream samples | Counting noise vs mean |
|---|---|---|---|
| t+7 (Weeks 5–6) | t + 14 | 76 / 0 / 268 | ~21% |
| t+1 | t + 8 | 82 / 0 / 268 | ~21% |
| Sum of t+1 … t+7 | t + 14 | 76 / 6 / 262 | ~8% |
| Sum of t+1 … t+30 | t + 37 | 53 / 29 / 239 | ~4% |

- Samples are split by their whole target window. Windows that straddle Aug → Sep ("gap") are
  never pre-trained on or scored, so the stream is never scored on labels seen in pre-training.
- Every target is scaled in per-day units: (sum ÷ days − daily mean) ÷ daily SD.
- The 30-day target trains for a fixed 10 epochs (no early stopping: a 30-day validation gap
  would leave about 9 training samples).

## Task 5: Features (dataset v3)

| Channel | Known after | Dec–Jan vs Jun–Aug (summer daily SDs) |
|---|---|---|
| P&I count (existing) | 7 days | +0.88 |
| All-cause admissions | same day | −0.26 |
| Census at noon | same day | −0.35 |
| Patient glucose (first 48 h, mean over that day's admissions) | 2 days | **+0.71** |
| Patient temperature (same definition) | 2 days | +0.13 |

Glucose is the only new input that follows the P&I season (high Dec–Feb, back by May; it starts
rising in November). All-cause admissions and census are flat (the ICU runs near capacity), so
the P&I *share* rises in winter (15% → 18–19%) while total admissions do not. Patient
temperature is flat in degrees (36.89–36.95 °C), but May's +0.05 °C is about 0.8 summer SD.

## Results

Stream MAE per day, mean ± SD over 5 seeds, with Dec–Feb accuracy in brackets.

### Weekly target (sum of t+1 … t+7), dataset v3, run `20261111_1558`

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 2.75 ± 0.35 (85.4%) | 2.40 ± 0.09 (91.1%) | 2.37 ± 0.06 (90.2%) | **2.27 ± 0.13** (89.9%) | 2.51 ± 0.21 (87.3%) |
| BiLSTM | 2.62 ± 0.22 (87.0%) | 2.50 ± 0.03 (90.7%) | 2.34 ± 0.08 (90.8%) | **2.24 ± 0.10** (90.7%) | 2.47 ± 0.16 (88.3%) |
| Attention-LSTM | 2.76 ± 0.11 (85.1%) | 2.24 ± 0.05 (91.9%) | **2.19 ± 0.04** (91.2%) | 2.25 ± 0.07 (89.6%) | 2.55 ± 0.07 (87.5%) |
| Updates used | 0 | 9 | 255 | 3 | 3 |

Persistence (the same 7-day window ending on day t; optimistic, since day t is not complete
until t + 7): 2.62 per day.

**LSTM, MAE per day by month of the window's last day:**

| | Sep | Oct | Nov | Dec | Jan | Feb | Mar | Apr | May |
|---|---|---|---|---|---|---|---|---|---|
| Static | 1.32 | 1.52 | 2.14 | 2.89 | 3.74 | **5.26** | 2.73 | 2.77 | 2.23 |
| Constant | 1.30 | 1.33 | 3.04 | 3.21 | 2.86 | 1.88 | 3.33 | 1.27 | 2.87 |
| Triggered | 1.32 | 1.52 | 2.14 | **2.89** | 3.56 | 1.81 | 2.55 | 1.82 | 2.58 |
| Matched budget | 1.59 | 1.58 | 2.22 | 4.14 | 3.40 | 2.79 | 2.40 | 2.42 | 1.74 |

### 30-day target (sum of t+1 … t+30), dataset v3, run `20261111_1635`

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 2.29 ± 0.39 (86.8%) | 2.02 ± 0.08 (87.4%) | 1.76 ± 0.01 (90.1%) | 1.94 ± 0.23 (89.7%) | **1.32 ± 0.03** (92.4%) |
| BiLSTM | 2.13 ± 0.32 (87.5%) | 2.03 ± 0.05 (88.8%) | 1.82 ± 0.03 (89.7%) | 2.10 ± 0.18 (89.6%) | **1.45 ± 0.07** (91.9%) |
| Attention-LSTM | 2.02 ± 0.09 (87.8%) | 2.18 ± 0.04 (87.1%) | 1.97 ± 0.04 (88.5%) | 2.18 ± 0.03 (89.8%) | **1.48 ± 0.05** (90.5%) |

Persistence (optimistic, as above): 1.54 per day.

### t+7 target, dataset v2, 16 units, run `20261111_1310` (Week 5 setup with the new KSWIN)

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 4.87 ± 0.24 (80.1%) | 4.52 ± 0.07 (83.4%) | **4.39 ± 0.03** (84.2%) | 4.72 ± 0.11 (82.6%) | 4.61 ± 0.09 (82.6%) |
| BiLSTM | 4.64 ± 0.19 (82.9%) | 4.49 ± 0.06 (84.0%) | **4.37 ± 0.02** (84.6%) | 4.57 ± 0.05 (84.2%) | 4.49 ± 0.10 (84.1%) |
| Attention-LSTM | 4.82 ± 0.21 (80.6%) | 4.61 ± 0.08 (82.9%) | **4.49 ± 0.06** (83.6%) | 4.71 ± 0.13 (82.6%) | 4.62 ± 0.12 (82.4%) |

### Triggered minus matched budget, paired by seed (MAE per day; negative = triggered better)

| Target | LSTM | BiLSTM | Attention-LSTM | Seeds where triggered wins |
|---|---|---|---|---|
| t+7 (v2) | +0.11 | +0.08 | +0.09 | 0 of 15 |
| **Weekly (v3)** | **−0.24** | **−0.22** | **−0.31** | **15 of 15** |
| 30-day (v3) | +0.63 | +0.65 | +0.71 | 0 of 15 |

### When updates happen (all targets; the monitor is the same in every dataset)

| Seed | KSWIN alarm | Triggered updates | Matched budget, weekly (30-day) |
|---|---|---|---|
| 0 | Jan 7 | Jan 7, 14, 21 | Aug 31, Jan 9, May 19 (Aug 31, Dec 28, Apr 26) |
| 1 | Jan 24 | Jan 24, 31, Feb 7 | same |
| 2 | Jan 7 | Jan 7, 14, 21 | same |
| 3 | Jan 19 | Jan 19, 26, Feb 2 | same |
| 4 | Jan 5 | Jan 5, 12, 19 | same |

One alarm per seed, all in January; no alarm marks the fall-off in March–May.

## Findings

1. **Summing the target makes the effect of retraining visible.** From static to triggered, the
   LSTM's Dec–Feb accuracy rises by 2.5 points on the t+7 target (80.1% → 82.6%) and by 4.5
   points on the weekly target (85.4% → 89.9%). Its Dec–Feb MAE falls by 13% and 31%. Triggered
   beats static in all 15 model × seed pairs on the weekly target.
2. **On the weekly target, triggered retraining beats matched budget in every seed and model**
   (by 0.22–0.31 per day), and it is as good as constant retraining (2.27 vs 2.37 for the LSTM)
   with 3 updates instead of 255. Part of the reason: with only 3 updates, the matched schedule
   (Aug 31, Jan 9, May 19) puts one inside the season, while triggered puts all three there.
3. **The comparison flips with the target.** On t+7 (v2) matched budget still wins slightly
   (+0.08 to +0.11). On the 30-day target matched budget wins clearly: its Dec 28 update is the
   earliest in-season update, and the 37-day label delay means a January episode trains on
   labels from early December at the latest.
4. **December is lost.** No condition updates before the first alarm (Jan 5–24), so triggered
   equals static through December (weekly LSTM December MAE 2.89 per day for both). Recovery
   comes in February (5.26 → 1.81). An earlier alarm is the clearest way to improve triggered.
5. **The static model still only knows the summer level.** Static is worse than the optimistic
   persistence baseline on both sum targets (weekly 2.75 vs 2.62, 30-day 2.29 vs 1.54 per day),
   and its error varies most across seeds. The new features did not change this: summer holds no
   seasonal rise in any input.
6. **Changing the episode on the test stream did not help** (exploratory, weekly target): 5
   updates per episode gave 2.42 per day (vs 2.27 with 3); a 14-day delay with LR 5e-3 and
   window 45 gave 2.69. These runs were not used to choose settings.

## Open issues carried into Week 7

- KSWIN fires 5–8 weeks after the December uptick and never marks the fall-off.
- The static model is a flat summer mean, so "triggered beats static" is a weak bar. A
  pre-training set that contains a flu season is needed (era split, Week 7).
- Fine-tuning window and episode size are still the Week 5 defaults, and any tuning on this
  stream would be tuning on the test set.
- Each run writes about 250 log files and 21 figures.
