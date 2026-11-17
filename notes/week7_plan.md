# Week 7: Planning and Tasks

*Drafted 2026-11-12. Week 6 results are in `week6_summary.md`.*

## Where Week 6 left off

- On the weekly target, triggered retraining beats static and matched budget in every seed, and
  matches constant retraining with 3 updates instead of 255.
- Its weak spot is timing: the one KSWIN alarm per seed comes on Jan 5–24, so December is
  forecast by the summer model, and nothing marks the fall-off in March–May.
- The static model only knows the summer level, so "triggered beats static" is a weak bar.
- Each run writes about 250 files and 21 figures.

## Priorities, in order

| # | Task | Why | Depends on |
|---|---|---|---|
| 1 | Aggregate the result files — **done early, 2026-11-12** | Every run added ~270 files to git; now 9 per run | — |
| 2 | Improve KSWIN timing — **done 2026-11-17: replaced by CUSUM** (see section 2, outcome) | December is lost; no fall-off alarm | — (detection only, no model) |
| 3 | Era split: pre-train on CareVue, stream MetaVision — **dropped 2026-11-17** | A static model that has seen a flu season is the meaningful bar | — |
| 4 | Tune fine-tuning (window size, updates per episode) — **next** | Last untuned part of the procedure; finishes all fine-tuning choices | a tuning stream (see section 4) |
| 5 | Robustness run | Final grid with every setting fixed: 3 models, 5 seeds, all conditions | 1–4 |

## 1. Result files

**Done 2026-11-12.** `temporal_models/results_io.py` writes the layout below, and
`run_experiment.py` uses it. All 13 earlier runs were converted in place: each was re-scored from
its logs and matched its old table exactly before the old files were deleted. Old weights moved to
`results/temporal_models/_weights_archive/` (git-ignored). `daily.csv.gz` is committed after all
(about 0.5 MB per run), so every figure can be redrawn from git.

**Now:** for each model × seed × condition, three CSV logs (daily, updates, alarms) and a figure
per model × seed. 3 models × 5 seeds × 5 conditions gives 225 logs, plus 21 figures, weights and
tables.

**Target: about 7 files and 3 figures per run.**

| File | Contents |
|---|---|
| `config.json` | grid, every setting, run info (as now) |
| `results.csv` | one row per model × condition × seed: every metric (MAE per window and per day, Dec–Feb MAE and accuracy, updates, alarms, onset and offset delay) |
| `summary.md` | mean ± SD over seeds per model × condition, and triggered − matched paired by seed |
| `monthly.csv` | MAE and accuracy per model × condition × month, mean and SD over seeds |
| `events.csv` | every alarm and update: model, seed, condition, day, date, kind |
| `daily.csv.gz` | all daily logs in one compressed file, enough to redraw any figure later |
| `figures/` | (1) forecast vs actual, mean over seeds with a band, one panel per model; (2) MAE by month per condition; (3) alarm and update timeline across seeds |

- Weights only with `--save-weights`, into a git-ignored folder.
- Git-ignore `daily.csv.gz` and weights; commit the rest.
- Optional: a one-off script that converts this week's runs to the new layout, then deletes the
  per-seed logs.

## 2. KSWIN timing

### Outcome (2026-11-17)

Dataset v4 (P&I stays re-dated along the ILINet trend, `results/pi_dataset/v4/`) replaced the sharp
December step with a gradual rise: the P&I trend is +4% over summer on Dec 1, +10% on Dec 20 and
+20% on Jan 21, peaking Feb 21. KSWIN on P&I alone then alarmed mostly in February or April.

`temporal_models/monitor_search.py` searched P&I (lag 7), patient glucose and all-cause admissions,
alone and in pairs, with KSWIN and a two-sided CUSUM (85 settings per stream, 100 real and 100
shuffled runs; patient temperature as a no-drift control; census left out: autocorrelation 0.77 and
its own Aug → Sep drop). Rule fixed before results: on time = Nov 1 – Jan 31, Sep–Oct alarms ≤ 20%,
null ≤ 40%, on-time ≥ 60%.

- No KSWIN setup passes: best on-time rate 0.55, median first alarm Jan 2. A +10% shift is ~0.5 SD of
  daily counting noise, and a KS test on 14–30 recent values needs ~1 SD.
- Chosen: **CUSUM on the P&I monitor, k = 0.5, h = 8, re-reference over 28 days after an alarm**
  (`config_train.DETECTOR = "cusum"`). Alarms **Dec 26 (rise), Feb 12 (rise), Apr 4 (fall-off)**;
  9% of shuffled no-drift streams alarm; quiet on the temperature control. Deterministic, so every
  seed sees the same alarms. The fall-off is now marked.
- Glucose alarms earlier (Dec 17) but was not chosen: only P&I stays were re-dated, so the glucose
  series still has MIMIC's within-season dates and partly sees the Dec 1 season boundary.
- Check run (LSTM, seed 0, weekly target): MAE/day triggered 2.05, static 2.45, constant 2.50,
  matched budget 2.91, with 9 updates. One seed only.

### Goals (set before looking at results)

| Goal | Measure (100 KSWIN seeds on the real stream; 100 shuffled no-drift streams) | Target | Now (90 / 21 / 0.001) |
|---|---|---|---|
| Onset fires reliably | alarm on Dec 1 – Jan 31 | ≥ 90% | 87% |
| Onset earlier | median first on-time alarm | ≤ Dec 28 (stretch: Dec 20) | Jan 13 |
| Fall-off marked | alarm on Mar 15 – May 15 | ≥ 60% | 1% |
| False alarms | any alarm in a no-drift season | ≤ 30% (looser than now: an extra retrain is cheap) | 5% |
| No early alarms | alarm in Sep–Nov | ≤ 20% | 0% |

Settings are chosen on these measures only, never on stream MAE.

### Why it is late and why it misses the fall-off

1. **The P&I monitor runs 7 days behind.** It reads the newest complete count (day t−7), and
   the 21-value test window then has to fill with high counts. About 29 days after Dec 1 was the
   floor for this monitor in the Week 6 search.
2. **The detector is blind for about 10 weeks after an alarm.** On an alarm this KSWIN keeps only
   its newest 21 values and cannot test again until the 90-value window refills: a January alarm
   leaves it blind until mid-March. With window 60 the blind spell is about 6 weeks.
3. **The fall-off is gradual** (daily P&I 27.8 in Feb, 23.7 in Mar, 23.2 in Apr), which a test of
   21 recent values against older ones picks up slowly.

### Attempts, in order

1. **Re-score the grid with the new goals.** Add the fall-off window (Mar 15 – May 15) and the
   Sep–Nov rate to `kswin_search.py`, then re-run the 120 settings with the new selection rule.
   This shows what a single P&I stream can do, including smaller windows (shorter blind spell).
2. **Re-arm after an alarm.** Option: after an alarm keep the newest `window − stat` values
   instead of only `stat`, so testing resumes once the cooldown ends. It changes the KSWIN rule,
   so it would be reported as a variant.
3. **Several streams.** Monitor the P&I count (lag 7) and patient glucose (lag 2; rises
   Nov–Dec, declines Feb–May); also try all-cause admissions and census. Alarm if any stream
   rejects. Two ways to set α:
   - **Bonferroni:** α / m for m streams. Simple, but conservative, and it costs power on the
     P&I stream.
   - **Measured:** shuffle the days of all streams together (keeping them aligned), and pick the
     per-stream α whose combined false-alarm rate meets the ≤ 30% goal.

   Report both. Patient temperature is the no-drift control. It should rarely alarm, but its May
   bump (+0.8 summer SD) may cause alarms there, so check it first.
4. **Optional baseline: a mean-shift detector** (Page-Hinkley or ADWIN) on the same streams. If
   it alarms much earlier, the KS test, not the monitor, is the bottleneck.

### Expectations

Dec 20 is 19 days after Dec 1. With the P&I count alone, that is below the 29-day floor. The best
chance is glucose: it is known after 2 days and rises before the P&I counts. Its daily noise is
large, though (summer SD 5.3 mg/dL against a winter shift of 3.8). Late December is a realistic
goal; a fall-off alarm in late March to early May is likely with a shorter blind spell.

## 3. Era split: pre-train on CareVue, stream MetaVision

**Dropped 2026-11-17.** With the v4 series, pre-training on the summer now finds learnable structure
(best pre-train epochs of 15–22 instead of 1), so a summer-only static model is a fairer baseline than
in Week 6. The notes below are kept for reference.

**Idea.** Pre-train on the full CareVue composite year, including its flu season, then stream the
MetaVision composite year from June to May. The static model then knows the season, and the
question becomes how much careful retraining adds to a model that has already seen a flu season.

| Era | Stays | P&I stays | P&I per slot | Weekly sum | Counting noise vs mean, weekly (30-day) |
|---|---|---|---|---|---|
| CareVue | 29,517 | 4,800 | 13.2 | ~92 | 8.3% (4.0%) |
| MetaVision | 23,530 | 3,654 | 10.0 | ~70 | 9.5% (4.6%) |

(136 stays are labelled "both" and would be dropped.) The era is set by `DBSOURCE`, not by year,
since MIMIC shifts dates per patient.

### Decisions to make first

1. **Feasibility check before building.** Plot the CareVue and MetaVision weekly P&I curves on
   one chart. If MetaVision's season is CareVue's season at a lower level, a CareVue-trained
   static model will be strong and retraining gains small. That is still a valid result, but it
   decides how the paper frames this experiment.
2. **Level.** MetaVision has 24% fewer P&I admissions per slot (fewer stays, not fewer cases per
   stay). Options:
   - (a) keep raw counts and treat the level shift as real drift; KSWIN would alarm early in the
     summer;
   - (b) forecast the P&I share of admissions instead of the count;
   - (c) scale each era by its own all-cause volume.
3. **Calendar inputs become a season clock.** With a full year in pre-training, the temperature
   normal (and weekday) let the static model predict the season from the date alone. That is a
   realistic baseline (climatology), but it should be stated, and a run without `temp_normal`
   shows how much of the static model's skill comes from it.
4. **Noise ceiling.** With about 70 admissions per week, counting noise alone puts the best
   possible weekly MAE near 9.5% of the mean, which is an accuracy ceiling near 90%. About 95% is
   possible on the 30-day target, which still has its 37-day label delay. 95% weekly accuracy is
   unlikely on MetaVision alone.
5. **Tuning stream.** CareVue alone can reproduce the Week 6 setup (summer pre-train, Sep–May
   stream). It is the natural place to tune KSWIN and fine-tuning settings (task 4), leaving the
   MetaVision stream as an untouched test. This also resolves the Week 6 open question about
   tuning on the test season.

## 4. Fine-tuning procedure

Tune what is still at the Week 5 defaults, then freeze the procedure.

| Setting | Now | Grid |
|---|---|---|
| Window N (last labelled samples) | 42 | 28, 42, 56 |
| Updates per episode M | 3 | 2, 3, 5 |
| Days between updates k | 7 | 7, 14 |

- Score on the CareVue tuning stream (section 3, decision 5), LSTM, 5 seeds, triggered with
  matched budget. Choose by triggered MAE, then check that the ranking against matched budget
  holds.
- If the era split is not ready, do not tune on the MetaVision or combined stream. Report a
  sensitivity table around the defaults instead.
- **2026-11-17, era split dropped:** a tuning stream is still needed so the test stream is not
  tuned on. Option: a second v4 realization (same build, another `SIMULATION["seed"]`): the same
  ILINet trend with independent counting noise. Tune on it, report on seed 0. To decide.
- Week 6 hint (exploratory, test stream): 5 updates did not beat 3, and a 14-day delay with
  LR 5e-3 was worse.

## 5. Robustness run

All settings fixed: 3 models × 5 seeds × all conditions with matched budget, on the main target
(weekly; 30-day as a second target) and the era split. One run, written in the new result layout.

## Open questions

1. **Main dataset for the paper:** the combined composite year (Week 6 setup) or the era split?
   Or both: combined as the development setting, era split as the main test.
2. **Which target is the headline:** weekly (best triggered result, ~90% ceiling on MetaVision)
   or 30-day (higher accuracy, but 37-day label delay)?
3. **Era level shift:** keep raw counts (option a) or normalize (b, c)? This decides whether the
   first MetaVision alarm is a level alarm in summer.
4. **KSWIN variant:** if re-arming (attempt 2) is needed for the fall-off, it is a change to the
   published rule and should be described as such.
