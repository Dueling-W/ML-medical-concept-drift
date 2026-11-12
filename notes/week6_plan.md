# Week 6: Planning and Tasks

*Drafted 2026-11-06 after the advisor meeting. Week 5 results are in `week5_summary.md`.*

## Priorities, in order

| # | Task | Why now | Depends on |
|---|---|---|---|
| 1 | Improve pre-training (grid search) — **concluded 2026-11-09** | The static model only learns the summer mean. Outcome: at the daily level the summer holds nothing more to learn; revisit after tasks 4–5 (see section 1) | — |
| 2 | Tune KSWIN (grid search) — **concluded 2026-11-11** | Alarms come about 3–4 weeks after the uptick, and one seed never fires. Outcome: 90 / 21 / 0.001 fixes reliability and false alarms but not the delay; revisit after tasks 4–5 (see section 2) | — (cheap; can run alongside 1) |
| 3 | Re-run triggered vs matched budget | The main comparison of the project; it has to be re-run on the improved setup | 1, 2 |
| 4 | Pivot the forecast target to daily, weekly and 30-day sums, and reduce noise — **concluded 2026-11-11** (datasets built; see section 4) | The daily t+7 target is close to its noise floor in winter | Decision on order (see open questions) |
| 5 | Add input features (all-cause admissions, census, patient glucose and temperature) — **concluded 2026-11-11** (dataset v3; see section 5) | Better seasonal signal for the model; extra streams for KSWIN | — |
| 6 | Full grid: BiLSTM, attention-LSTM, 5 seeds, sensitivity | Robustness of the main result | 1–3 |
| 7 | Cleanup and commit | Nothing in the stream pipeline is in git yet | — (do first, before tuning) |

## 1. Pre-training improvement

**Problem.** Early stopping stops after 1–7 epochs, and the static model scores 4.70 MAE against
4.73 for a flat summer mean. In the forecast plots, every triggered update visibly improves the
forecast, so the starting model is the weak link.

**Plan.** Run a grid search on the pre-train set only: the 76 summer samples, using the existing
validation split (the last 14 origins after a 7-day gap). The stream must not be used to choose
settings. Candidate settings to search: learning rate, units, layers, dropout, the optional dense
layer, batch size and early-stopping patience.

**Known limit.** The summer holds no seasonal rise and its temperatures span only 63–75 °F, so no
pre-training setting can teach the model the winter effect. The aim is a model that tracks
day-to-day structure (weekday cycle, recent counts) instead of a flat mean. The winter effect
still has to come from fine-tuning.

### Outcome (concluded 2026-11-09)

With the daily t+7 target and the current features, summer pre-training can only learn the
average level. No model, LSTM or linear, beats a flat mean on summer validation in a way that
carries over to the stream. Model size therefore matters only through fine-tuning.

**Search.** A keras tuner (Hyperband) search on the summer samples covered 16–128 units, 1–3
layers, dropout 0–0.2, an optional dense layer and learning rates 1e-4 to 1e-2. Three runs over a
narrower space picked 64 units, dropout 0.2 and learning rate 1e-3. The widest run picked
16 units, no dropout and learning rate 3e-3. Early stopping still ends at epoch 1–3 in most seeds.

**Re-run with 16 units** (run `20261106_1603`, compared with `20261104_1635` at 64 units). LSTM
stream MAE, mean of 5 seeds:

| | Static | Monthly | Constant | Triggered | Matched budget |
|---|---|---|---|---|---|
| 64 units (Nov 4) | 4.70 | 4.43 | 4.33 | 4.52 | 4.39 |
| 16 units (Nov 6) | 4.87 | 4.52 | 4.39 | 4.55 | 4.61 |

- **Static is a flat line in both runs.** The forecasts vary by only 0.1–0.7 admissions and sit at
  21–23, while December–January averages 26.7. Most of the static increase is one seed, whose
  line landed at 20.8 (MAE 5.29).
- **The 16-unit model moves less per fine-tuning update.** From Dec 10 to Jan 31, matched-budget
  forecasts rose 0.5–2.2 above static (1.9–3.8 at 64 units), and triggered forecasts rose 1.8–2.8
  (2.1–2.9). The fine-tuning settings (learning rate 1e-3, 25 epochs) were chosen with 64 units.
- **Triggered now beats matched budget because matched budget got worse.** Triggered makes three
  updates in a row, which makes up for the smaller steps; matched budget's single Dec 10 update no
  longer does. Which condition wins depends on how far one update moves the model.

**Why the summer offers nothing more to learn at the daily level.**

- The 76 summer days have SD 4.29 around a mean of 22.3. Pure counting (Poisson) noise at that
  mean would give SD 4.72, so the summer varies no more than chance alone.
- The correlations at the lags the model sees (7–13 days) are −0.35, 0.11, 0.00, −0.17, 0.15,
  −0.26 and 0.08. The noise band is ±0.23; two negative values outside it among seven is about
  what chance gives.
- A ridge regression on every input loses to the flat mean, averaged over three summer validation
  blocks (14 samples each, 7-sample gap):

  | Ridge penalty | Val MAE | Flat mean |
  |---|---|---|
  | 1 | 3.89 | 3.07 |
  | 10 | 3.60 | 3.07 |
  | 100 | 3.12 | 3.07 |

- LSTM trials do score 0.1–0.3 below the mean on summer validation. But each score takes the best
  epoch on the same 14 samples, and the best of many trials, so it is optimistic. The gain does not
  appear on the stream either: static scores 4.70 against 4.73 for the flat mean.
- Across the whole Sep–May stream, the correlations at lags 7–13 are only 0.02–0.12. Even with the
  flu season included, day-to-day noise swamps the seasonal rise in daily counts. This supports
  the move to weekly and 30-day sums (section 4).

**Decisions.**

1. **Do not tune on the stream months.** They are the test set, and pre-training on winter months
   would also remove the drift being studied.
2. **Fix the main model size by a stated rule** (for example, the design doc's 32 units). Run 16,
   32 and 64 units through `run_experiment.py` as a sensitivity check: does the triggered vs
   matched-budget result hold across sizes? *Done 2026-11-09: it does not (see the table below).*
3. **Revisit pre-training** after the weekly/30-day targets and the new features are in. Run
   `pretrain_search.py --baselines-only` first. A search is only worth running if ridge beats the
   flat mean.
4. **Later, if the full pipeline should be tuned:** tune model size together with the fine-tuning
   learning rate and epochs on one set of years, and test on another (the `"mv"` era, 2008–2012).

### Model-size sensitivity (2026-11-09)

Stream MAE in admissions per day, mean ± SD over 5 seeds. The last column is triggered minus
matched budget, paired by seed, over the 4 seeds where KSWIN fired. Negative means triggered is
better; the count in brackets is the seeds where triggered won.

| Units | Model | Static | Monthly | Constant | Triggered | Matched budget | Triggered − matched |
|---|---|---|---|---|---|---|---|
| 16 | LSTM | 4.87 ± 0.24 | 4.52 ± 0.07 | 4.39 ± 0.03 | 4.55 ± 0.11 | 4.61 ± 0.06 | −0.08 ± 0.09 (4/4) |
| 16 | BiLSTM | 4.64 ± 0.19 | 4.49 ± 0.06 | 4.37 ± 0.02 | 4.58 ± 0.22 | 4.53 ± 0.25 | +0.06 ± 0.12 (1/4) |
| 16 | Attention-LSTM | 4.82 ± 0.21 | 4.61 ± 0.08 | 4.49 ± 0.06 | 4.55 ± 0.12 | 4.64 ± 0.01 | −0.10 ± 0.13 (3/4) |
| **32 (main)** | LSTM | 4.68 ± 0.15 | 4.46 ± 0.06 | 4.33 ± 0.02 | 4.60 ± 0.18 | 4.44 ± 0.25 | +0.19 ± 0.07 (0/4) |
| **32 (main)** | BiLSTM | 4.52 ± 0.04 | 4.51 ± 0.05 | 4.38 ± 0.03 | 4.56 ± 0.13 | 4.41 ± 0.07 | +0.19 ± 0.11 (0/4) |
| **32 (main)** | Attention-LSTM | 4.67 ± 0.15 | 4.56 ± 0.03 | 4.40 ± 0.03 | 4.55 ± 0.06 | 4.53 ± 0.10 | +0.03 ± 0.09 (2/4) |
| 64 | LSTM | 4.71 ± 0.12 | 4.51 ± 0.01 | 4.39 ± 0.03 | 4.57 ± 0.12 | 4.43 ± 0.20 | +0.17 ± 0.09 (0/4) |
| 64 | BiLSTM | 4.71 ± 0.13 | 4.56 ± 0.03 | 4.46 ± 0.02 | 4.65 ± 0.12 | 4.62 ± 0.12 | +0.04 ± 0.12 (2/4) |
| 64 | Attention-LSTM | 4.63 ± 0.12 | 4.61 ± 0.08 | 4.55 ± 0.04 | 4.65 ± 0.12 | 4.60 ± 0.11 | +0.06 ± 0.03 (0/4) |

- **Constant retraining is best in every row** (4.33–4.55).
- **Triggered beats matched budget only at 16 units.** At 32 and 64 units, matched budget is as
  good or better, and for the plain LSTM it wins in every seed, by 0.17–0.19. The 16-unit "win"
  reported on Nov 6 came from model size, not from better drift detection: smaller models move
  less per update, which favours three updates in a row.
- **Static stays at 4.5–4.9 at every size**, as expected when pre-training only learns the level.
- **With the current KSWIN settings, triggered retraining has no advantage over evenly spaced
  updates.** The alarms come Dec 29 – Jan 6, while the matched-budget run updates on Dec 10. This
  makes KSWIN tuning (Task 2) the next lever.
- **KSWIN never fires for seed 2 in any run.** For that seed, triggered and matched budget make no
  updates and equal static, so it is left out of the last column. Every other seed uses 6 updates.

Runs: `20261109_1434` (16 units), `20261109_1425` (32), `20261109_1429` (64). Only the size
differs: 1 layer, no dropout, pre-training learning rate 3e-3 with at most 50 epochs; fine-tuning
on the last 42 samples, 25 epochs at learning rate 1e-3; KSWIN window 60, statistical window 14,
α 0.005. The 16-unit run reproduces the Nov 6 run exactly. The 64-unit run differs from Nov 4,
which also used dropout 0.1 and pre-training learning rate 1e-2.

**`pretrain_search.py` is ready to reuse** on future datasets:

- Validation uses `split_pretrain`'s split (the last 14 samples, 7-sample gap) instead of
  `validation_split=0.15`, which took the last 12 samples with no gap.
- Each trial runs 3 times from different initial weights, and its score is the mean.
- The results file lists every trial's score in counts per day, next to the flat mean.
- A ridge vs mean check, averaged over 3 validation blocks, runs before the search and flags when
  the search would only rank noise.
- The dataset loads once, instead of once per trial.

## 2. KSWIN tuning

**Problem.**

- Counts start rising in **early December**, but the first alarms come on **Dec 29 – Jan 6**
  (4 of 5 seeds). The matched-budget run happens to update on **Dec 10**, so it adapts about
  three weeks earlier. This is likely the main reason matched budget usually beats triggered.
- Seed 2 never fires, so its triggered run is identical to static.

**Where the delay comes from.**

1. KSWIN reads day t−7's count, the freshest one that is complete. That puts it 7 days behind
   from the start.
2. The 14-value test window has to fill with high counts before the test rejects.
3. α = 0.005 is strict. All alarms so far have the same statistic (D = 9/14, p = 0.0024). With a
   14-value window, D moves in steps of 1/14, so many α values give identical alarms. The α grid
   should target those steps.

**Grid.** Window size, statistical window size, α and the monitor lag (7–13). A smoothed
monitor, such as a rolling 7-day sum, is also worth trying (see section 4). Each setting runs in
seconds, because KSWIN does not need the model.

**How to score the grid.** Use detection metrics only: weeks from Dec 1 to the first alarm, the
false-alarm rate on shuffled streams (the existing 100-seed check) and the share of seeds that
fire. Do not use stream MAE, so that KSWIN is not tuned on the forecasting test results. The
settings should be fixed before step 3 is re-run.

**Fallback if one stream is not enough.** After the new features (task 5) are in, run KSWIN on
several streams (P&I, all-cause, census) and raise an alarm if any stream rejects at α / m,
where m is the number of streams (Bonferroni correction).

### Results:
*as of 11/9/26*

1. Created `kswin_search.py`. Run over full grid (120 total settings) takes ~10 minutes on my PC. 
2. Started with null rate <= 0.3 and fire rate >= 0.7. Only one setting passed, but its median_delay_days was 43, higher than the current KSWIN settings. 

| Configuration | monitor | window_size | stat_size | alpha | fire_rate | median_delay_days | early_rate | null_rate | offset_rate | alarms_per_run |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Current Setting** | asof | 60 | 14 | 0.005 | 0.67 | 32 | 0.05 | 0.42 | 0.71 | 1.43 |
| **Best Current Run** | asof | 90 | 21 | 0.001 | 0.87 | 43 | 0.00 | 0.05 | 0.01 | 0.89 |

![alt text](image.png)

### Outcome (concluded 2026-11-11, pending dataset changes)

**Chosen setting: window 90, statistical window 21, α 0.001** (asof monitor, lag 7), now in
`config_train.KSWIN`. It was the only setting to pass the selection rule (null rate ≤ 0.3, on-time
fire rate ≥ 0.7). A later, looser look (0.4 / 0.6) let 10 settings through but did not change the
choice. Run `20261109_1715`.

| Setting | On-time fire rate | Median delay after Dec 1 | Early rate | Null rate | Offset rate |
|---|---|---|---|---|---|
| Week 5: 60 / 14 / 0.005 | 0.67 | 32 days (Jan 2) | 0.05 | 0.42 | 0.71 |
| **Chosen: 90 / 21 / 0.001** | **0.87** | **43 days (Jan 13)** | **0.00** | **0.05** | **0.01** |
| Fastest reliable: 60 / 21 / 0.005 | 0.98 | 29 days (Dec 30) | 0.00 | 0.36 | 0.23 |

**It fixes the Week 5 problems:** the on-time fire rate rises from 0.67 to 0.87 (a seed that never
fires becomes rare). False alarms on no-drift streams fall from 42% of seasons to 5%. Early and
offset alarms almost disappear.

**It does not fix the delay, and no setting can on this monitor.**

- The fastest reliable settings alarm about 29 days after Dec 1 (Dec 30); 29 days is also the
  median delay across all asof settings. The delay is built in: the monitor reads day t−7, the
  statistical window then has to fill with high counts, and each value is one noisy daily count.
- The grid only trades false alarms against reliability. Getting 2 weeks faster (60 / 21 / 0.005)
  costs a false alarm in a third of no-drift seasons.

**The 7-day mean monitor is unusable.** Every `mean7` setting has a null rate of 1.00 and an early
rate of 1.00. Neighbouring 7-day means share 6 of 7 days, and the KS test assumes independent
values, so it rejects constantly. A smoothed monitor needs values that do not overlap, such as
one weekly sum per week (task 4).

**What this means for task 3.** Alarms now come around Jan 13, after the matched-budget update on
Dec 10. Triggered retraining cannot win on timing; it can only win by spending its updates better.
Expect matched budget to keep its edge on the daily target.

**Revisit after tasks 4–5** with a better monitor, not more tuning: a non-overlapping weekly sum,
or several streams (P&I, all-cause, census) with the Bonferroni fallback above. Re-run
`kswin_search.py` on the new monitor with the selection rule fixed first.


## 3. Triggered vs matched budget, re-run

Re-run once the pre-training and KSWIN settings are fixed. The matched-budget control must keep
the exact same number of updates as the triggered run, seed by seed. This is how the runner
already works.

## 4. Forecast target pivot and noise reduction

### Why

The daily counts are about as noisy as pure counting noise. In the feasibility check, the summer
SD was 0.91 times that of a Poisson count. For a Poisson count with a December–February mean of
25–28 per day, even a perfect forecast of the mean has an MAE of about 4.0–4.2, or about 3.7–3.8
at the 0.91 ratio. The best current Dec–Feb MAE is 4.57 (constant), and January (3.95) is already
at the floor. There is little room left at the daily level, which is why the conditions differ
by only tenths.

### Three targets

| Target | Label | Label usable from | Noise relative to the mean (Poisson, ~26/day) | Pre-train samples |
|---|---|---|---|---|
| Next day | count on t+1 | t + 8 | ~20% | 82 |
| Next week | sum of t+1 … t+7 | t + 14 (same as now) | ~7% | 76 |
| Next "month" | sum of t+1 … t+30 | t + 37 | ~4% | 53 |

Points to keep in mind:

- **Next day is not really one day ahead.** The newest complete count is day t−7, so a t+1
  forecast is 8 days past the newest data, compared with 14 for t+7. It should be somewhat
  easier, but its noise is the same as today's target.
- **The 30-day label arrives 37 days late.** That is the same lag that made monthly retraining
  worse than static on dataset v1. Retraining on this target will react slowly.
- **Fewer pre-train samples.** With the 30-day target, the summer block yields 53 samples
  instead of 76.
- **Errors are not directly comparable across targets.** MAE grows with the size of the sum.
  Compare targets on percent error, or on MAE relative to a simple baseline.
- **Overlapping sums.** Neighbouring weekly targets share 6 of 7 days, so their errors are
  strongly correlated, and the stream has fewer independent points than samples.
- The weekday one-hot matters less for weekly and 30-day sums, which cancel the weekday cycle.

### Noise reduction (outlier flattening)

The plan is to flatten isolated day-to-day spikes, for example by clipping values that fall far
from a rolling median, without smoothing the series down to its trend.

- Use **past days only** when deciding whether a day is an outlier, so no future data enters the
  inputs.
- Always report errors against the **raw** counts as well. Scoring only against cleaned labels
  would overstate accuracy, which is the concern raised in the meeting.
- Most of the day-to-day variation is counting noise rather than outliers, so flattening alone
  will lower the floor only modestly. The weekly and 30-day sums are the larger lever.

### Outcome (concluded 2026-11-11)

Three new datasets are built next to v2 (`results/pi_dataset/all`, the t+7 target):
`all_day1`, `all_week` and `all_month`. Inputs are identical across all four. Only the label,
its scale and its label delay differ. `config_train.TARGET` picks one (`"t7"` stays the default).

| Target | Label | Label usable from | Pre-train | Gap | Stream | Stream targets |
|---|---|---|---|---|---|---|
| t+7 (v2) | count on t+7 | t + 14 | 76 | 0 | 268 | Sep 1 – May 26 |
| Next day | count on t+1 | t + 8 | 82 | 0 | 268 | Sep 1 – May 26 |
| Next week | sum of t+1 … t+7 | t + 14 | 76 | 6 | 262 | windows starting Sep 1 – May 20 |
| Next 30 days | sum of t+1 … t+30 | t + 37 | 53 | 29 | 239 | windows starting Sep 1 – Apr 27 |

**Split by the whole target window.** A sample is pre-train only if its whole window is in
summer, and stream only if its whole window is in Sep–May. Windows that straddle Aug → Sep go to
a "gap" set: they are neither pre-trained on nor scored. Without this, the first monthly stream
window would share 29 of its 30 days with the last pre-train window, so the model would be scored
on labels it was trained on. Gap samples stay in the pool, so the KSWIN monitor sees every day
(it is identical across all four datasets), and fine-tuning may use them once their labels arrive.

**Scaling in per-day units.** Every target is scaled as (sum ÷ days − daily mean) ÷ daily SD,
using the daily count scale fitted on summer days. Each sum's own summer SD would not work:
summer sums of overlapping windows barely vary (monthly SD 10.7, against 26 from counting noise
alone), which would put January's monthly sum 11 SDs above the summer mean. In per-day units every
target, like the as-of input, sits near +1 in January.

**Noise reduction.** The sums do it: counting noise relative to the mean falls from ~21% (daily)
to ~8% (weekly) and ~4% (30-day), so the sums are not smoothed further. Outlier flattening of the
daily target was not implemented; it is deferred, with open question 4.

**Pre-training the 30-day target.** No early stopping: a validation gap as long as the window
would leave about 9 of the 53 summer samples to train on. It trains for a fixed 10 epochs
(`PRETRAIN_FIXED_EPOCHS`), set by rule because early stopping ended at epochs 1–7 on the daily
targets, not by stream MAE.

**Persistence baseline** (forecast = the same-length window ending on day t; optimistic, since
day t is not complete until t + 7), stream MAE:

| Target | MAE per window | MAE per day |
|---|---|---|
| t+7 | 5.75 | 5.75 |
| Next day | 6.00 | 6.00 |
| Next week | 18.4 | 2.62 |
| Next 30 days | 46.1 | 1.54 |

**Checks.** `validate.check_target` rebuilds every window sum from the reporting triangle and
checks the inputs, label days, scale and split; `data_io` checks the loaded dataset. Planted bugs
in the label sums, the split and the loaded arrays are all caught. The v2 rebuild is
byte-identical to the original.

**Still open.** Result tables report MAE per window for the sum targets; a per-day column is
needed to compare targets. Errors are grouped by the window's last day.

## 5. More input features

Add all-cause ICU admissions and census. The builders already exist in
`data-processing/pi_dataset/`. These give the model more seasonal signal, and they give KSWIN
extra streams for the Bonferroni fallback in section 2.

### Outcome (concluded 2026-11-11)

Dataset v3 (`results/pi_dataset/v3/`, all four targets) adds four input channels to v2, for 13 in
all. v2 is kept unchanged, so every earlier result stays reproducible; `config_train.DATASET_VERSION`
picks the version.

| Channel | What it is | Known after | Source |
|---|---|---|---|
| `all_cause` | adult ICU admissions that day | same day | ICUSTAYS (all 53,359 stays) |
| `census` | ICU patients present at noon | same day | ICUSTAYS |
| `pt_glucose` | mean glucose over the first 48 h of the stays admitted that day | 2 days | feasibility per-stay table |
| `pt_temp` | mean body temperature, same definition | 2 days | feasibility per-stay table |

**Patient-level features.** Each is a daily mean over *all* ICU stays admitted that day. A mean
over P&I patients only would leak the label, since P&I status is known only 7 days later. The
values come from the per-stay table of the feasibility study (`seasonal_drift_checks.py`: first
48 h, stays of at least 48 h that pass the MIMIC-III benchmark filters). That table covers 21,140
of the 53,359 stays, at least 10 and about 58 per calendar slot. It is joined to the dataset's
stays by ICU stay ID, so the age and era rules match the counts. The 2-day lag is when a stay's
first 48 h are complete. On the first two summer days nothing is known yet, so they hold the
summer mean, which adds no information beyond what the scaler already uses.

**The two patient features were chosen as one drifting feature and one control.** Among all ICU
stays, glucose had the largest seasonal shift in the feasibility study (winter vs summer
+0.10 SD per stay, BH p 2.5e-7). Patient temperature had essentially none (+0.01 SD).

**How each input moves across the year** (daily values, monthly means):

| Month | Jun | Aug | Oct | Dec | Jan | Feb | Mar | May |
|---|---|---|---|---|---|---|---|---|
| P&I admissions | 22.4 | 21.8 | 21.5 | 25.4 | 26.4 | 27.8 | 23.7 | 22.9 |
| All-cause admissions | 144 | 152 | 144 | 142 | 144 | 149 | 148 | 146 |
| Census | 614 | 669 | 613 | 623 | 627 | 632 | 613 | 614 |
| Patient glucose (mg/dL) | 137.2 | 137.4 | 137.7 | 140.9 | 140.8 | 139.8 | 138.4 | 136.7 |
| Patient temperature (°C) | 36.89 | 36.91 | 36.92 | 36.92 | 36.90 | 36.91 | 36.91 | 36.95 |

Dec–Jan minus Jun–Aug, in summer daily SDs: P&I +0.88, **glucose +0.71**, patient temperature
+0.13, all-cause −0.26, census −0.35.

- **Glucose is the only new input that follows the P&I season**: it rises in December, stays up
  through February and is back at its summer level by May. It does start earlier, though: it is
  already above summer in November, before the P&I counts rise.
- **All-cause admissions and census do not rise in winter**; they dip slightly. The ICU runs near
  capacity all year, so the P&I share of admissions rises (14–15% in summer, 18–19% in Dec–Feb)
  while total admissions do not. These two give the model level and capacity context, not a
  seasonal signal, and are unlikely to make KSWIN alarm earlier.
- **Patient temperature is flat in absolute terms** (36.89–36.95 °C every month), but its
  day-to-day spread is so small (summer SD 0.08 °C) that May's +0.05 °C equals about 0.8 summer
  SD. As a KSWIN stream it may raise late-spring alarms, which a control should not. Check this
  in the multi-stream search before using it as the no-drift control.

**Expectations for the next steps.**

- **Pre-training.** Summer holds no seasonal rise in any of the inputs, so the new channels give
  pre-training more inputs but not the winter effect. With 82 summer samples and 13 channels, run
  the ridge-vs-mean check first.
- **KSWIN.** The P&I count is still the only sharp seasonal signal, and it arrives 7 days late.
  Glucose drifts more gradually and starts earlier. The extra streams are more likely to help
  detect the fall-off (glucose declines over Feb–May) than to move the onset alarm much earlier.

**Checks.** `validate.check_feature_lags` rebuilds the patient features with pandas and checks
each feature's lag shift, the summer fill and that no value is missing. The leak checks
(`check_no_leak`, `check_target`) pass on all four v3 datasets. The feature tests (10) pass on the
real stays, and planted bugs are caught.

## 6. Full grid (Week 6 extension)

- LSTM, BiLSTM and attention-LSTM, 5 seeds each, with matched budget.
- Sensitivity grid over the fine-tuning window N, the update spacing k in an episode, and the
  KSWIN settings.

## 7. Cleanup

- Commit the current state of `temporal_models/`, `data-processing/pi_dataset/` and the results
  before tuning starts.
- Move the tests still inside `pretrain.py`, `models.py` and `data_io.py` into
  `temporal_models/tests/`.

## Open questions

1. **Order of the target pivot and pre-training tuning.** *Resolved 2026-11-09:* pre-training is
   revisited after the pivot and the new features (section 1, Outcome).
2. **Which target or targets go in the paper**: all three, or one main target plus the others as
   a sensitivity check?
3. **Tuning on the same season.** KSWIN and episode settings are chosen on the same composite
   year they are tested on. Scoring only on detection metrics limits this, but it remains a
   limitation. Splitting by era would remove it: tune on the older years, then test on the
   MetaVision years (2008–2012, already an era option `"mv"` in the dataset config). The cost is
   fewer admissions per slot.
4. **Scoring after outlier flattening**: report raw-only results, or raw and cleaned side by side?
