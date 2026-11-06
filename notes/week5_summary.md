# Week 5 Summary: LSTM Stream Pipeline with KSWIN Drift Detection

*As of 2026-11-06. Results are from run `results/temporal_models/20261104_1635` (all three models, 5 seeds).*

## Goal

The task is to forecast daily pneumonia and influenza (P&I) ICU admissions 7 days ahead, then
compare four ways of keeping the model up to date as the flu season arrives:

| Condition | When the model is fine-tuned |
|---|---|
| **Static** | Never (pre-trained weights only) |
| **Monthly** | On the 1st of each month |
| **Constant** | Every day a new label arrives |
| **Triggered** | When a KSWIN drift alarm fires (a short fine-tuning episode follows) |
| **Matched budget** | A control: periodic updates, using the same number of updates as the triggered run, spaced evenly |

The question is whether drift-triggered retraining matches frequent retraining at a fraction of
the cost, and whether it beats a periodic schedule that has the same budget.

## Dataset

**Source.** MIMIC-III adult ICU stays, 2001–2012: 53,359 stays, about 16% coded P&I
(ICD-9 480–488 and 466).

**Composite year.** All 12 years are pooled into one year of 364 slots (ISO week × weekday).
Slot 0 is May 28 and slot 363 is May 26. Each slot is the total P&I admissions on that calendar
day across all years.

**Split.**

| Part | Data days | Forecast origins | Samples |
|---|---|---|---|
| Pre-train (summer) | May 28 – Aug 31 (96 days) | Jun 10 – Aug 24 | **76** |
| Stream (Sep → May) | — | Aug 25 – May 19 (targets Sep 1 – May 26) | **268** |

Each sample needs 14 days of history and a target 7 days ahead, so a 96-day summer block gives
96 − 13 − 7 = 76 samples.

**Shapes.** `X` is (samples, 14 days, 9 channels), and `y` is one value per sample.

### Input features (9 channels per day)

| Channel | What it is | Delay |
|---|---|---|
| `pi_asof` | P&I admission count, as known on the forecast day | A case's P&I status is known **7 days after ICU admission**, so in the 14-day window days t−13..t−7 are complete and days t−6..t are 0 |
| `weekday_mon` … `weekday_sun` | Day of week, one-hot (7 channels) | None (calendar) |
| `temp_normal` | Boston daily mean temperature normal (climatology, not observed weather) | None (fixed yearly curve) |

**Target and label timing.** The target `y` is the final P&I count on day t+7. Its label can be
used for training from day **t+14** (7-day horizon plus 7-day identification delay). The first
stream label arrives on Sep 8.

**Scaling.** Counts use the pre-train mean and SD (22.11 and 4.18). Temperature is scaled over
the full year (52.2 °F and 15.3 °F). Summer temperatures only span 63–75 °F, so scaling on
summer alone would put January at −12 SD. This is the one documented exception to the no-leak
check, and it is harmless: the normals are a fixed calendar curve known in advance.

### Dataset versions

| | v1 (backup) | **v2 (current)** |
|---|---|---|
| When P&I status is known | At discharge coding, cut off at 30 days | 7 days after ICU admission |
| Label usable from | t + 37 days | **t + 14 days** |
| Effect | Monthly retraining was *worse* than static in every model and seed (labels too stale) | Monthly beats static |

## Architectures

All three models use one recurrent layer with 64 units and dropout 0.1, then a single linear
output. They are trained with Adam and MSE loss.

| Model | Structure | Parameters |
|---|---|---|
| **LSTM** | LSTM(64) → Dropout → Dense(1) | 19,009 |
| **BiLSTM** | Bidirectional LSTM(64) → Dropout → Dense(1) | 38,017 |
| **Attention-LSTM** | LSTM(64) over all 14 days → learned score per day → softmax → weighted sum → Dropout → Dense(1) | 19,074 |

The BiLSTM reads the 14-day input window in both directions. It only sees past days, so it
cannot leak future data.

## Training procedure

1. **Pre-training (summer).** Early stopping on the last 14 summer origins, after a 7-day gap,
   picks the number of epochs. The model is then rebuilt and refit on all 76 samples for that
   many epochs. Settings: learning rate 1e-2, batch 32, patience 8, up to 300 epochs.
2. **Streaming (Sep → May).** Each condition starts from a copy of the same pre-trained weights
   with a fresh optimizer. Every day, the model forecasts day t+7, and that forecast is logged
   before any training that day (prequential scoring).
3. **Fine-tuning.** Each update trains on the last 42 labelled samples, at learning rate 1e-3,
   for 25 epochs. Constant retraining uses 1 epoch per update, which is one pass per new label.
   An update is skipped if no new label has arrived.
4. **KSWIN drift monitor.** KSWIN watches the freshest complete P&I count (day t−7), with
   window 60, statistical window 14 and α = 0.005. It is warmed up on the summer values.
5. **Triggered episode.** An alarm starts an episode of 3 updates, 7 days apart, beginning on the
   alarm day. A 14-day cooldown follows, during which alarms are ignored.

## Results

### Stream MAE (admissions per day), mean ± SD over 5 seeds

| Model | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| LSTM | 4.70 ± 0.12 | 4.43 ± 0.04 | **4.33 ± 0.02** | 4.52 ± 0.13 | 4.39 ± 0.18 |
| BiLSTM | 4.67 ± 0.16 | 4.48 ± 0.04 | **4.41 ± 0.02** | 4.60 ± 0.11 | 4.43 ± 0.07 |
| Attention-LSTM | 4.65 ± 0.01 | 4.54 ± 0.02 | **4.44 ± 0.05** | 4.56 ± 0.10 | 4.52 ± 0.09 |
| Updates used | 0 | 9 | 255 | 5 ± 3 | 5 ± 3 |

Baselines for reference: a flat summer mean scores **4.73**. Persistence scores 5.75, but it is
optimistic because it uses day t's count, which is not yet known on day t. It is a sanity check
only.

### LSTM MAE by month of the target day (mean over 5 seeds)

| | Sep | Oct | Nov | Dec | Jan | Feb | Mar | Apr | May |
|---|---|---|---|---|---|---|---|---|---|
| Mean actual count | 21.3 | 21.5 | 21.9 | 25.4 | 26.4 | 27.8 | 23.7 | 23.2 | 23.0 |
| Static | 3.71 | 4.03 | 4.44 | 4.83 | 4.85 | **6.89** | 4.49 | 4.35 | 4.91 |
| Constant | 3.76 | 4.01 | 4.52 | 4.70 | 3.95 | 5.12 | 4.77 | 3.57 | 4.68 |
| Triggered | 3.71 | 4.03 | 4.44 | 4.83 | 4.39 | 5.61 | 4.83 | 4.04 | 4.91 |
| Matched budget | 3.71 | 4.07 | 4.60 | 4.22 | 4.00 | 5.69 | 4.70 | 3.98 | 4.68 |

### When updates happen (LSTM)

| Seed | KSWIN alarms | Triggered updates |
|---|---|---|
| 0 | Dec 30, Mar 26 | Dec 30, Jan 6, Jan 13 · Mar 26, Apr 2, Apr 9 |
| 1 | Jan 6, May 1 | Jan 6, 13, 20 · May 1, 8, 15 |
| 2 | **none** | none (identical to static) |
| 3 | Dec 29, May 1 | Dec 29, Jan 5, Jan 12 · May 1, 8, 15 |
| 4 | Dec 29, Mar 26 | Dec 29, Jan 5, Jan 12 · Mar 26, Apr 2, Apr 9 |

The matched-budget run updates on **Aug 25, Oct 17, Dec 10, Feb 1, Mar 27 and May 19**. Its
Dec 10 update comes about three weeks before the first triggered update, which explains its
lower December error (4.22 vs 4.83).

## Findings

1. **Pre-training learns little more than the summer mean.** Early stopping picks 1–7 epochs,
   and the static model (4.70) is no better than a flat mean (4.73). Every fine-tuning update
   improves on it, so the comparison between conditions is mostly a comparison of how soon and
   how often the model leaves this flat starting point.
2. **Triggered and matched budget are within seed noise of each other.** Changing the episode
   delay (0, 7, 14 days), window (21), epochs (15) or updates per episode (6) flips the winner
   without a clear gap. With a model that starts at the mean, any few updates give most of the
   gain, so timing matters little for now. The episode settings were left at their defaults on
   purpose, to avoid tuning on the test stream.
3. **KSWIN detects the season, but late.** Across 100 seeds, compared with a shuffled stream,
   alarms fall in Dec–Jan 67% of the time (11% shuffled), in late March 26% (4%) and in Apr–May
   45% (12%). The estimated onset is about Dec 29, while the counts start rising in early
   December. One of the five seeds never fires.
4. **The fine-tuning learning rate matters.** The 5e-5 rate carried over from the earlier project
   was a no-op: 3 updates moved forecasts by at most 0.3 admissions. At 1e-3, adaptation works.
5. **The earlier ridge proxy was not a fair bar.** Its large gap between static and triggered came
   from a broken static ridge, whose lag coefficients summed to −1.12. It forecast *down* as
   counts rose (February MAE 11.6, worse than a flat mean at 7.0).
6. **Label delay decides whether periodic retraining helps.** With v1's 37-day label lag,
   monthly retraining was worse than static. With v2's 14-day lag, it beats static.

## Open issues carried into Week 6

- Pre-training needs to learn more than the summer mean.
- KSWIN alarms come about 3–4 weeks after the uptick, and one seed never fires.
- The daily t+7 target is close to its noise floor in winter (see the Week 6 plan).
- Only one data feature (P&I count) carries information about the season. All-cause admissions
  and census builders exist but are not yet used.
- Code in `temporal_models/`, `data-processing/pi_dataset/` and `results/` is not yet committed
  to git.
