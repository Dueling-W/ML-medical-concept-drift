# Handoff: LSTM + KSWIN stream pipeline (state on 2026-11-06)

Paste or point a new chat at this file. It covers what was built in the Week 5 phase, the
decisions behind it, the current results, and what is open. Design source: the PDF
"LSTM Stream Pipeline — Design" (Nov 3, 2026).

## Project in one paragraph

MIMIC-III (2001–2012, adult ICU) pooled into one **composite year** of 364 slots (ISO week ×
weekday; slot 0 = May 28). Task: forecast daily P&I (pneumonia & influenza, ICD-9 480–488, 466)
ICU admissions 7 days ahead. Pre-train once on summer (Jun–Aug), then stream Sep → May
day by day, under four retraining conditions: **static** (never), **monthly** (1st of each
month), **constant** (every day), **triggered** (a KSWIN drift alarm starts a short fine-tuning
episode). Plus a **matched-budget** periodic run with the triggered run's update count. Scoring
is prequential: each day's forecast is logged before any training that day.

## How we work (keep this split)

- The user writes the core logic (marked "You write" in the design); Claude gives skeletons with
  numbered pseudo-code, hand-check values and toy tests verified against a scratch reference,
  points out bugs with hints and line links, and fixes only when asked.
- Claude writes the "AI drafts" parts in full, tested on real data plus sabotage tests.
- One file per back-and-forth.
- **Modules stay clean: tests go in `temporal_models/tests/test_<module>.py`, never in the module.**
  (Exception, not yet moved: `pretrain.py`, `models.py`, `data_io.py` still have their tests in `__main__`.)
- Run Python with the venv: `.venv/bin/python` (the bare shell `python` has no numpy).

## Layout

```
data-processing/pi_dataset/        dataset pipeline (user-owned); config.py = settled decisions
  data/boston_temperature_normals.csv   daily normal high/low/mean °F, 365 rows
results/pi_dataset/all/            dataset v2 (current): dataset.npz, metadata.json, features.csv
results/pi_dataset/all_v1_discharge/   dataset v1 backup (discharge-coded labels, 30-day delay)
temporal_models/                   stream pipeline
  config_train.py   all settings
  data_io.py        load_dataset (+ checks), pretrain_set, to_counts/from_counts      [AI]
  models.py         build_lstm [user], build_bilstm, build_attention_lstm, fresh_copy  [AI]
  pretrain.py       split_pretrain, find_epochs, pretrain                            [user]
  drift.py          KSWIN, make_detector, MatchedBudgetPolicy, make_policy           [AI]
                    monitor_value + Static/Monthly/Constant/TriggeredPolicy           [user]
  stream.py         select_window, fine_tune, run_stream                             [user]
  metrics.py        monthly_table, peak_timing_error, detection_delay,
                    persistence_log, score_run, summarize, format_summary           [AI]
  plots.py          forecast_vs_actual, monthly_mae, cost_vs_accuracy                [AI]
  run_experiment.py the whole grid -> results/temporal_models/<tag>/                [AI]
  tests/            test_drift, test_stream, test_metrics, test_plots, test_run_experiment
```

Run:
```
.venv/bin/python temporal_models/run_experiment.py --checkpoint            # lstm, seed 0, 4 conditions (~20 s)
.venv/bin/python temporal_models/run_experiment.py --models lstm           # 5 seeds + matched budget
.venv/bin/python temporal_models/run_experiment.py                         # full grid (~5 min)
.venv/bin/python data-processing/pi_dataset/build_dataset.py               # rebuild the dataset
```
Flags: `--models --seeds --conditions --tag --out --reuse-weights --[no-]matched-budget`.
Output: `config.json` (all settings + git commit), `weights/`, `logs/<model>_s<seed>_<cond>_{daily,updates,alarms}.csv`,
`per_run.csv`, `summary.csv`, `summary_table.md`, `monthly.csv`, `figures/`.

## Dataset v2 (built 2026-11-04) — the current one

- **Delay model "identification"** (pi_dataset `config.DELAY_MODEL`): P&I status assumed known
  **7 days after ICU admission** (semi-real-time identification), not at discharge coding.
  Built from `series.identification_triangle` (every admission on day s known on day s+7), so the
  as-of, label and leak-check code is unchanged. `DELAY_MODEL = "discharge"` rebuilds v1
  byte-for-byte (verified).
- Label y = **full final count** of day t+7; usable for training from `label_available = t + 14`.
  Pre-train labels count as complete (`label_day` = 88 for all summer samples; stream `label_day`
  = `label_available`). First stream label arrives on day 103 (Sep 8).
- X = 14 days × **9 channels**: `pi_asof` (complete counts for days t−13..t−7, **0 for t−6..t**),
  7 weekday one-hot, `temp_normal`.
- `temp_normal` = Boston daily mean normal (climatology, lag None). **Scaled over the full year**
  (mean 52.2 °F, SD 15.3), not on pre-train days: summer only spans 63–75 °F and would put
  January at −12 SD. This is the one documented exception in `validate.check_no_leak`.
  Static models cannot learn the cold effect from summer; fine-tuned ones can.
- Count scaler (pre-train only): mean 22.11, SD 4.18. 76 pre-train + 268 stream samples.
- Stream day t = origin, 89 (Aug 25) .. 356 (May 19); targets Sep 1 .. May 26.

## Settled decisions (stream pipeline)

- Pre-training: early stopping on the last 14 summer origins after a 7-day gap picks the epoch
  count; then reseed, rebuild, refit on all 76 samples for that many epochs.
- Every condition starts from a fresh copy of the same pre-trained weights and a new optimizer
  (`models.fresh_copy`); the runner asserts all conditions give the same first forecast.
- Fine-tuning = `train_on_batch` on the whole window, fixed epochs. Window = last N samples with
  `label_day <= t`. Updates are skipped when the window is unchanged (logged as `trained=False`).
- `FINETUNE_BY_CONDITION = {"constant": {"epochs": 1}}` — one pass per new label (rule-based,
  not tuned on the stream). Entries may also set `lr` and `window_n`.
- KSWIN watches `MONITOR = "asof"` with `MONITOR_LAG = 7` (freshest complete count), window 60,
  stat 14, alpha 0.005, warmed up on summer. The policy gets `(t, alarm)`; KSWIN lives outside it.
- Triggered: watching → alarm → adapting (update on alarm day + `delay`, then every k days, M
  updates) → cooldown C days → watching. `EPISODE = {every_k 7, updates 3, cooldown 14, delay 0}`.
- Errors grouped by month of the **target** day; detection delay in weeks vs Dec 1 / Mar 1.
- Persistence is a sanity check only (optimistic: uses day t's count), not for the paper.
- Pre-training expansion into earlier May: **on hold** (it would cut the stream before May 1 and
  lose about half the offset alarms).

## Current config_train values (user is tuning these)

MODEL: 1 layer, 64 units, dropout 0.1, dense off (dense_units 32, relu). PRETRAIN_LR 1e-2,
batch 32, max 300 epochs, patience 8. WINDOW_N 42, FINETUNE_EPOCHS 25, FINETUNE_LR 1e-3.
SEEDS 0–4.

## Findings so far

1. **Fine-tuning LR 5e-5 (from the visibility project) was a no-op**: 3 updates moved forecasts by
   ≤0.3 counts. At 1e-3 adaptation works.
2. **The ridge proxy's big static-vs-triggered gap was a broken static ridge**: its lag coefficients
   summed to −1.12, so it forecast *down* as counts rose (Feb: 17 vs actual 28, MAE 11.6, worse
   than a flat mean's 7.0). Not a fair bar.
3. **Pre-training learns the summer mean**: early stopping picks epochs 1–7; static ≈ flat summer
   mean (4.72 vs 4.73 on v2). The user is grid-searching pre-training next.
4. **v2, LSTM, 5 seeds** (32 units, dropout 0.2, E 45 — the previous config):
   static 4.72 ± 0.14 · monthly 4.45 ± 0.05 · constant (1 epoch) **4.33 ± 0.02** ·
   triggered 4.59 ± 0.11 · matched budget 4.41 ± 0.20 · persistence 5.75 · flat mean 4.73.
5. **Triggered ≈ matched budget**: across delay 0/7/14, window 21, epochs 15, M = 6, the winner
   flips and gaps are within seed noise. With a mean-predicting start, any few updates give most
   of the gain, so timing barely matters yet. EPISODE left at defaults on purpose (no tuning on
   the test stream). Revisit after pre-training improves. KSWIN seed 2 never fires (triggered = static).
6. **KSWIN on the v2 monitor** (100 seeds vs shuffled stream): alarm in Dec–Jan 67% vs 11%
   shuffled; late March 26% vs 4%; Apr–May 45% vs 12%. Onset ≈ Dec 29; offset alarms are real.
7. On v1, monthly was worse than static in every model and seed (stale 37-day labels).

## Open next steps

- Pre-training improvement / grid search on the pre-train set (user).
- Re-run the triggered vs matched-budget comparison after that.
- More features: all-cause admissions, census (builders exist in pi_dataset).
- Week 6 plan: 5 seeds, matched budget, BiLSTM + attention-LSTM, sensitivity grid (N, k, KSWIN).
- Optional: move the tests still inside `pretrain.py`, `models.py`, `data_io.py` into `tests/`.
- Nothing in `temporal_models/`, `data-processing/pi_dataset/` or `results/` is committed to git yet.

## Gotchas

- Saved weights only load into the same MODEL settings; changing units/dense/layers means
  pre-training again (`--reuse-weights` will fail with a load error otherwise).
- `models.fresh_copy` and the builders bind `cfg.MODEL` as a default at import; to change it
  in-process, mutate the dict (`cfg.MODEL.update(...)`), don't reassign it.
- Tests hold dataset-v2 hand values (e.g. as-of at t=89 lag 13 = 18.0, first label day 27,
  constant trains 255 / skips 13); rebuilding with other settings means updating them.
- TensorFlow prints oneDNN/CUDA log lines on every run; harmless.
