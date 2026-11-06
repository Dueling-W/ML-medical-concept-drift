# Week 6: Planning and Tasks

*Drafted 2026-11-06 after the advisor meeting. Week 5 results are in `week5_summary.md`.*

## Priorities, in order

| # | Task | Why now | Depends on |
|---|---|---|---|
| 1 | Improve pre-training (grid search) | The static model only learns the summer mean, so every later comparison starts from a weak model | — |
| 2 | Tune KSWIN (grid search) | Alarms come about 3–4 weeks after the uptick, and one seed never fires. Moved up from later in Week 6 | — (cheap; can run alongside 1) |
| 3 | Re-run triggered vs matched budget | The main comparison of the project; it has to be re-run on the improved setup | 1, 2 |
| 4 | Pivot the forecast target to daily, weekly and 30-day sums, and reduce noise | The daily t+7 target is close to its noise floor in winter | Decision on order (see open questions) |
| 5 | Add input features (all-cause admissions, census) | Better seasonal signal for the model; extra streams for KSWIN | — |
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

## 5. More input features

Add all-cause ICU admissions and census. The builders already exist in
`data-processing/pi_dataset/`. These give the model more seasonal signal, and they give KSWIN
extra streams for the Bonferroni fallback in section 2.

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

1. **Order of the target pivot and pre-training tuning.** Changing the target changes the
   pre-training problem, so settings tuned on daily t+7 may not carry over. The pre-training
   grid is cheap (76 samples), so one option is to write it independent of the target and re-run
   it after the pivot.
2. **Which target or targets go in the paper**: all three, or one main target plus the others as
   a sensitivity check?
3. **Tuning on the same season.** KSWIN and episode settings are chosen on the same composite
   year they are tested on. Scoring only on detection metrics limits this, but it remains a
   limitation. Splitting by era would remove it: tune on the older years, then test on the
   MetaVision years (2008–2012, already an era option `"mv"` in the dataset config). The cost is
   fewer admissions per slot.
4. **Scoring after outlier flattening**: report raw-only results, or raw and cleaned side by side?
