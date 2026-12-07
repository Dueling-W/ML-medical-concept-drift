# Temporal Models

## Forecasting Task

Two horizons: 
- P&I ICU patient load over the next 7days
- P&I ICU patient load over the next 30 days

True P&I patient count is delayed by 7-days for added realism. Real-world hospital require the patient to be tested and the test result to be entered into a database. 

## Active Configuration

Current model configuration file: [v4 model configuration](../temporal_models/config_train.py)
- **Set forecasting target** (line 18): `day1`, `week`, or `month`. Note that `day1` (next day forecast) was used in prior runs, but discarded due to significant day-to-day noise. 
- **Set models** (line 29): currently just `MODELS = ["attention_lstm"]`. Other options are regular LSTM: `"lstm"` or Bidirectional LSTM: `"bilstm"`.
- **Set seeds** (line 182): currently set to `SEEDS = [1, 2, 3, 4, 5]`. Change if you wish to add different/more random seeds. 
- The other conditions are hyperparameters for LSTM/CUSUM/KSWIN as well as the grid searches employed by `monitor_search.py`, `pretrain_search.py`, and the CUSUM parameter search in `plot_cusum_drift.py`.
    - Change these settings if you wish to experiment with different hyperparameters.

Current five-seed result (weekly): [v4 weekly attention-LSTM summary](../results/temporal_models/20261125_1016/summary.md).

Current five-seed result (monthly): [v4 monthly attention-LSTM summary](../results/temporal_models/20261125_1014/summary.md).

## Experiment Conditions

Five overall experiment conditions (training policies) were considered, which are all detailed in the `drift.py` file as distinct classes:
- **Static policy**: never train, retains pre-train weights.
- **Triggered policy**: train based on CUSUM alarm. Subsequent updates are based on rolling model forecast error.
- **Matched budget**: exact same number of updates as triggered, but evenly spaced from a random starting point from early Fall. 
- **Constant**: train every single stream day.
- **Monthly**: train on the first day of every month.

## Run with Current Config

```bash
.venv/bin/python temporal_models/run_experiment.py
```

## Outputs

Per configuration: [v4 model configuration](../temporal_models/config_train.py), the default output is `OUT_DIR = REPO / "results" / "temporal_models"`. This changed be changed to whatever you want. 