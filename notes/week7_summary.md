# Week 7 Summary: Simulated P&I Dates and CUSUM Drift Detection

*As of 2026-11-17. Details are in `week7_plan.md`. Main runs, all on dataset v4 with three models,
5 seeds and matched budget: `results/temporal_models/20261117_1114` (weekly target),
`20261117_1124` (30-day target) and `20261117_1121` (next-day target).*

## What changed since Week 6

| | Week 6 | Week 7 (main runs) |
|---|---|---|
| Dataset | v3: P&I count on MIMIC's (shifted) dates | **v4: P&I stays re-dated along the ILINet trend** within their season and weekday; all stay-based inputs follow |
| Drift detector | KSWIN 90 / 21 / 0.001 on the P&I count (day t−7) | **two-sided CUSUM** on the same monitor (k = 0.5, h = 8, 28-day re-reference) |
| Updates in the triggered run | 3 (one alarm, Jan 5–24) | **9** (three alarms: Dec 26, Feb 12, Apr 4) |
| Era split (CareVue → MetaVision) | planned | **dropped** (see Task 3) |
| Result files | ~250 files and 21 figures per run | 9 files and 3 figures per run |
| Model, inputs, fine-tuning | 128 units, dropout 0.2; 13 channels; last 42 samples, 25 epochs, episodes of 3 updates 7 days apart | unchanged |

Accuracy is the per-day accuracy from the ICMI work, 100 · (1 − |actual − forecast| /
max(actual, forecast)), averaged over days. MAE is given **per day** for every target (a weekly MAE
divided by 7, a 30-day MAE by 30), so targets can be compared.

## Task 1: Result files

Done early (2026-11-12). Each run writes `config.json`, `results.csv`, `summary.md`, `monthly.csv`,
`events.csv`, `daily.csv.gz` and three figures; all earlier runs were converted and re-scored
identically.

## Dataset v4: simulated P&I dates

**Why.** MIMIC shifts every patient's dates but keeps the season and the weekday. Only two facts
about a P&I admission's date can be trusted: its meteorological season and its weekday. In v3 the
season totals therefore appeared as steps, with a sharp jump on Dec 1.

**How.**

- **Trend:** CDC ILINet %ILI for HHS Region 1 (which includes Massachusetts), seasons 2001-02 to
  2011-12, median by week. The median keeps a typical season: the mean put the 2009 H1N1 wave in
  early November.
- **Scaling:** %ILI is far more seasonal than P&I admissions (Feb ~6× summer vs ~1.3×), so the
  trend is a + b · %ILI, fitted to the four season totals (a = 19.6, b = 5.0). A smooth scale
  removes the steps at season boundaries.
- **Re-dating:** each P&I stay moves to a day of the same season and weekday, drawn in proportion
  to the trend. Season totals and season × weekday counts are kept exactly, counts stay integers
  (counting noise kept), and 92% of P&I stays move. Their admission, discharge and ICU-out times
  move by whole weeks, so all-cause admissions, census and the patient-level means follow.

**Result.** The P&I trend now rises gradually: +4% over summer on Dec 1, +10% on Dec 20 and +20%
on Jan 21, peaking on Feb 21 (29.7 per day) and back to the summer level by May. Daily variation
around a 7-day mean is unchanged (SD 4.72 vs 4.68), and the weekend dip (Saturday and Sunday about
10% below weekdays) comes from the data.

March stays high (25.3 per day, vs 23.7 on MIMIC's dates) because ILINet's March is still
elevated. Massachusetts ILINet for 2010-11 to 2015-16 agrees: March %ILI is 0.83× February and
2.4× July (v4: 0.86× February).

## Task 2: Drift detection

On v4, KSWIN on the P&I count alarmed mostly in February (the peak) or April, rarely in December.
A +10% shift is about 0.5 SD of daily counting noise, and a KS test on 14–30 recent values needs
about 1 SD.

A detection-only search (`monitor_search.py`) tried P&I, patient glucose and all-cause admissions,
alone and in pairs, with KSWIN and CUSUM (85 settings per stream; 100 real runs; 100 shuffled
no-drift streams for false alarms; patient temperature as a no-drift control). Census was left out:
it is strongly autocorrelated and drops on its own from August to September. The rule was fixed
before results: an alarm Nov 1 – Jan 31 in ≥ 60% of runs, Sep–Oct alarms ≤ 20%, false alarms ≤ 40%.

| Detector (on v4) | First alarm | Alarm Nov–Jan | False alarm, no-drift season | Alarm Mar–May |
|---|---|---|---|---|
| Week 6 setting: KSWIN 90 / 21 / 0.001 on P&I | median Apr 22 (none in 10% of runs) | 0% | 4% | 76% |
| Best KSWIN setup (P&I + glucose, 120 / 30 / 0.001 each) | median Jan 2 | 55% | 25% | 32% |
| **CUSUM on P&I, k 0.5, h 8** | **Dec 26** | **100%** | **9%** | **100% (Apr 4)** |

- No KSWIN setup passes the rule. CUSUM sums small, persistent shifts instead of comparing two
  windows, which suits a gradual rise.
- CUSUM alarms on **Dec 26 (rise), Feb 12 (rise) and Apr 4 (fall-off)**, stays quiet on the
  temperature control, and is deterministic: every seed sees the same alarms.
- Glucose alone alarms earlier (Dec 17) but was not chosen: only P&I stays were re-dated, so glucose
  keeps MIMIC's within-season dates and partly sees the Dec 1 season boundary.

## Task 3: Era split

**Dropped.** On v4 the summer series has structure the model can learn: the best pre-training
epoch is now often well above 1 (weekly BiLSTM: 11–24), where in Week 6 summer held no learnable
signal. The summer-trained static model is a fairer baseline than before.

## Task 4: Fine-tuning procedure (window size, updates per episode)

*Not started. To be filled in if reached.*

| Setting | Now | Grid |
|---|---|---|
| Window N (last labelled samples) | 42 | 28, 42, 56 |
| Updates per episode M | 3 | 2, 3, 5 |
| Days between updates k | 7 | 7, 14 |

Tuning stream: with the era split dropped, a second v4 realization (another simulation seed: same
ILINet trend, independent counts) can serve for tuning, keeping the main stream untouched.

## Results

Stream MAE per day, mean ± SD over 5 seeds, with accuracy (all stream days / Dec–Feb) in brackets.

### Weekly target (sum of t+1 … t+7), run `20261117_1114`

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 3.14 ± 1.06 (87.9 / 82.3%) | 2.68 ± 0.05 (89.9 / 89.3%) | 2.52 ± 0.04 (90.4 / 89.2%) | **2.24 ± 0.41** (91.2 / 89.5%) | 3.02 ± 0.11 (88.6 / 88.0%) |
| BiLSTM | 2.42 ± 0.12 (90.7 / 87.4%) | 2.67 ± 0.10 (89.8 / 89.0%) | 2.46 ± 0.12 (90.6 / 89.3%) | **2.00 ± 0.07** (92.3 / 91.0%) | 2.98 ± 0.05 (88.7 / 87.8%) |
| Attention-LSTM | 2.69 ± 0.14 (89.7 / 84.6%) | 2.46 ± 0.09 (90.5 / 89.9%) | **2.28 ± 0.03** (91.1 / 90.0%) | 2.31 ± 0.09 (91.0 / 89.1%) | 2.80 ± 0.04 (89.3 / 87.8%) |
| Updates used | 0 | 9 | 255 | 9 | 9 |

Persistence (the same 7-day window ending on day t; optimistic, since day t is not complete until
t + 7): 2.12 per day (91.7%). LSTM seed 4 stopped pre-training at epoch 1 (static 4.99 per day);
without it, LSTM triggered is 2.06 ± 0.04.

### 30-day target (sum of t+1 … t+30), run `20261117_1124`

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 2.45 ± 0.29 (90.7 / 87.5%) | 2.07 ± 0.08 (92.1 / 91.2%) | 1.81 ± 0.08 (93.0 / 91.5%) | **1.73 ± 0.08** (93.2 / 92.2%) | 1.93 ± 0.06 (92.6 / 92.0%) |
| BiLSTM | 2.30 ± 0.29 (91.2 / 88.5%) | 1.96 ± 0.03 (92.4 / 91.7%) | 1.72 ± 0.03 (93.3 / 92.2%) | **1.64 ± 0.08** (93.5 / 92.9%) | 1.83 ± 0.07 (92.9 / 92.4%) |
| Attention-LSTM | 2.21 ± 0.09 (91.6 / 88.5%) | 1.75 ± 0.04 (93.2 / 92.1%) | 1.63 ± 0.05 (93.7 / 92.8%) | **1.42 ± 0.05** (94.3 / 93.7%) | 1.86 ± 0.07 (92.8 / 91.6%) |
| Updates used | 0 | 8 | 232 | 9 | 9 |

Persistence (optimistic, as above): 1.93 per day (92.7%).

### Next-day target (t+1), run `20261117_1121`

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 4.90 ± 0.29 (81.7 / 78.1%) | 4.89 ± 0.12 (81.8 / 80.2%) | 4.85 ± 0.21 (82.0 / 80.1%) | **4.64 ± 0.05** (82.7 / 81.3%) | 4.93 ± 0.14 (81.7 / 80.7%) |
| BiLSTM | **4.72 ± 0.21** (82.4 / 79.8%) | 5.04 ± 0.09 (81.3 / 79.3%) | 4.81 ± 0.08 (82.1 / 79.9%) | 4.74 ± 0.07 (82.4 / 81.6%) | 4.98 ± 0.10 (81.6 / 81.0%) |
| Attention-LSTM | 4.73 ± 0.11 (82.3 / 79.2%) | 5.02 ± 0.11 (81.0 / 81.7%) | **4.50 ± 0.06** (83.0 / 82.2%) | 4.67 ± 0.20 (82.7 / 80.8%) | 4.78 ± 0.10 (82.0 / 82.3%) |
| Updates used | 0 | 9 | 261 | 9 | 9 |

Persistence (optimistic): 5.88 per day (78.5%).

### Triggered against each condition, paired by seed (seeds where triggered has the lower MAE, of 15)

| Target | vs static | vs monthly | vs constant | vs matched budget |
|---|---|---|---|---|
| Next-day | 11 | 14 | 7 | 13 |
| **Weekly** | **15** | 13 | 10 | **15** |
| **30-day** | **15** | **15** | **13** | **15** |

Triggered − matched budget, mean MAE per day: weekly −0.78 / −0.98 / −0.49 (LSTM / BiLSTM /
Attention-LSTM), 30-day −0.20 / −0.19 / −0.44, next-day −0.29 / −0.24 / −0.11.

### When updates happen (every seed and target)

| Condition | Updates |
|---|---|
| Triggered | Dec 26, Jan 2, Jan 9 · Feb 12, 19, 26 · Apr 4, 11, 18 |
| Matched budget (weekly) | Aug 31, Oct 3, Nov 4, Dec 7, Jan 9, Feb 10, Mar 15, Apr 16, May 19 |
| Matched budget (30-day) | Aug 31, Sep 30, Oct 29, Nov 28, Dec 28, Jan 27, Feb 26, Mar 27, Apr 26 |
| Monthly | the 1st of each month, Sep – May |

### LSTM, weekly target: MAE per day by month of the window's last day

| | Sep | Oct | Nov | Dec | Jan | Feb | Mar | Apr | May |
|---|---|---|---|---|---|---|---|---|---|
| Static | 1.33 | 1.57 | 1.64 | 3.00 | 4.10 | **7.72** | 4.93 | 1.66 | 2.11 |
| Constant | 1.19 | 1.39 | 1.46 | 2.53 | 1.40 | 5.26 | 4.12 | 3.26 | 1.92 |
| Triggered | 1.33 | 1.57 | 1.64 | 3.00 | 1.48 | 4.30 | **3.05** | 2.24 | **1.41** |
| Matched budget | 1.31 | 1.31 | 1.47 | 2.45 | 2.05 | 5.67 | 5.46 | 4.55 | 2.76 |

## Theoretical accuracy: the counting-noise ceiling

Even a forecaster that knew the exact expected count of every window (the ILINet trend and the
weekday pattern) would not be 100% accurate: the actual count is random around its expectation.
For a Poisson count with expectation λ the typical relative error is about 0.8 / √λ, so the ceiling
depends only on how many admissions a window holds. The table scores that ideal forecaster on the
same stream windows as the models, with Poisson actual counts (4,000 draws per window).

| Target | Expected count per window | Noise SD ÷ mean | Ceiling accuracy, all (Dec–Feb) | Ceiling MAE per day | Best run: accuracy | Gap to ceiling |
|---|---|---|---|---|---|---|
| Next-day | ~24 | 21% | **85.2%** (85.9%) | 3.88 | 83.0% (Attention-LSTM, constant) | 2.2 points |
| Weekly | ~167 | 7.8% | **94.1%** (94.4%) | 1.47 | 92.3% (BiLSTM, triggered) | 1.8 points |
| 30-day | ~723 | 3.7% | **97.1%** (97.2%) | 0.71 | 94.3% (Attention-LSTM, triggered) | 2.8 points |

- **Next-day accuracy cannot exceed about 85%** for any model. That is why every next-day result
  sits at 81–83% and the conditions differ little: most of the remaining error is noise no model
  can remove.
- **Summing over a window is what makes high accuracy possible**, not a better model: the ceiling
  rises from 85% (1 day) to 94% (7 days) and 97% (30 days). The best weekly and 30-day runs are
  within 2–3 points of their ceilings.
- On this particular dataset the ideal forecaster would score slightly higher (85.8 / 94.6 / 97.9%),
  because the simulation keeps season × weekday totals fixed, which makes counts a little less
  variable than Poisson. The Poisson figures are the general bound.

## Findings

1. **CUSUM fixes the timing.** The first alarm moves from Jan 5–24 (Week 6, KSWIN, v3) to Dec 26,
   and two more alarms mark the peak (Feb 12) and the fall-off (Apr 4). January error for the LSTM
   (weekly) falls from 4.10 per day (static) to 1.48 (triggered).
2. **Triggered retraining beats matched budget in every seed and model** on the weekly and 30-day
   targets (30 of 30 pairs), by 0.19–0.98 per day, with the same 9 updates. Matched budget spends
   its updates evenly through the quiet autumn and late spring; triggered spends all nine inside
   the season.
3. **Triggered matches or beats constant retraining with 9 updates instead of 232–261:** better in
   13 of 15 seeds on the 30-day target and 10 of 15 on the weekly target (LSTM and BiLSTM better,
   Attention-LSTM equal: 2.31 vs 2.28 per day).
4. **Weekly and 30-day accuracy exceed 90%** for triggered (91.0–92.3% weekly, 93.2–94.3% 30-day),
   within 2–3 points of the counting-noise ceiling. Next-day results (81–83%) are bounded by an 85%
   ceiling.
5. **The fall-off is now handled.** After the Apr 4 alarm the LSTM's weekly error in March–May is
   the lowest of any condition in March and May (3.05 and 1.41 per day); without it, constant and
   matched budget stay high into April (3.26 and 4.55).
6. **December is still partly lost.** The first update is Dec 26 and its newest labels are from
   mid-December (weekly labels arrive 14 days after the origin), so triggered equals static through
   December (LSTM 3.00 per day). February, the peak, remains the hardest month for every condition.
7. **The static model learns more from summer than before** (pre-training stops later), but it
   still has never seen a season: its February error is the largest of any condition (LSTM 7.72
   per day), and it is worse than optimistic persistence on the weekly and 30-day targets. Static
   is also the least stable across seeds (LSTM seed 4 stopped pre-training at epoch 1).

## Open issues

- **One simulated realization.** All runs use simulation seed 0. CUSUM is deterministic, so its
  alarm dates are fixed for this realization; how much they move with other seeds is not yet tested.
- **Only P&I stays are re-dated.** Other stays keep MIMIC's within-season dates, so non-P&I inputs
  (e.g. glucose) can still show steps at season boundaries.
- **Fine-tuning window and episode size are still the Week 5 defaults** (Task 4), and need a tuning
  stream separate from the main one.
- **The static baseline has seen only summer**, now that the era split is dropped.
