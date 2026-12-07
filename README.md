# Patient Load Forecasting with Temporal Deep Learning Under Drift Conditions

## Research Question

Influenza and viral pneumonia spike significantly during winter months. This fact is collaborated by data from the CDC:

![alt text](WHONPHL46.gif)

Citation: [CDC Flu-View](https://www.cdc.gov/fluview/surveillance/2026-week-46.html)

A relevant ML/DL application involves P&I patient load forecasting in real-time. Clear options include training static models on larger datasets (limited adaptability) or constant (e.g., hourly or daily) retraining, which severely increases compute overhead.

This project evalutes the following research question: "When data drift is detected (Fall $\to$ Winter, Winter $\to$ Spring), does retraining an LSTM forecaster recover lost performance.

## Study Overview

To answer this research question, a suitable dataset must be selected:
- We chose the MIMIC-III dataset, found [here](https://physionet.org/content/mimiciii/1.4/).
- It contains ICU patient data from the Beth Israel Deaconess Medical Center in Boston, Massachusetts from 2001-2012.
- Cohort selection was straightforward: only P&I patients (ICD-9 codes 480-488 + 466), adults, and stays lasting longer than 48 hours.
- Two forecasting horizons were evaluated: weekly (7-day) sum and monthly (30-day) sum. 

We also tested multiple LSTM models and training regimes:
- LSTM architectures: vanilla LSTM, bidirectional LSTM, and LSTM with attention mechanism. 
- Training regimes: triggered (train based on drift), constant (daily), monthly, static (pre-trained during the summer), and matched budget (evenly space the triggered model's updates). 
- The Cumulative Sum Control Chart (CUSUM) algorithm is utilized for monitoring change in the data. 
    - A two-sided CUSUM is used to detect both upward and downward shifts. 


## Main Result

Accuracy performance against the static and matched budget training policies are summarized in two tables, for both weekly and monthly forecasts. All major results use the Attention-LSTM, as we found that architecture clearly performed the strongest. 

**WEEKLY PERFORMANCE**

| **Training Policy** | **MAE** | **MAE (Winter)** | **Overall Acc** | **Winter Acc** |
| --- | --- | --- | --- | --- |
| **Static** | 17.22 (±0.84) | 25.41 (±2.52) | 90.6% (±0.4) | 87.0% (±1.3) |
| **Matched Budget** | 19.11 (±2.1) | 24.85 (±0.49) | 89.5% (±1.0) | 87.1% (±0.2) |
| **Triggered** | 15.26 (±1.26) | 17.57 (±0.84) | 91.5% (±0.8) | 91.2% (±0.3)|

**MONTHLY PERFORMANCE**

| **Training Policy** | **MAE** | **MAE (Winter)** | **Overall Acc** | **Winter Acc** |
| --- | --- | --- | --- | --- |
| **Static** | 66.3 (±2.7) | 90.6 (±3.6) | 91.6% (±0.3) | 88.5% (±0.5) |
| **Matched Budget** | 61.8 (±4.8) | 68.1 (±7.2) | 92.1% (±0.5) | 91.2% (±0.7) |
| **Triggered** | 39.3 (±1.2) | 42.9 (±2.1) | 94.7% (±0.2) | 94.3% (±0.3)|

Clearly, the triggered training policy outperforms both static and matched budget, and gains considerable performance during those violate winter months. 

The next two tables compare the triggered policy against the constant policy, showing the substantial performance and accuracy improvement. 

**WEEKLY COMPARISON**

| **Training Policy** | **Weekly: *Fall*** | **Weekly: *Winter*** | **Weekly: *Spring*** | **Monthly: *Fall*** | **Monthly: *Winter*** | **Monthly: *Spring*** |
| --- | --- | --- | --- | --- | --- | --- |
| **Constant** | 91 | 90 | 80 | 91 | 90 | 57 |
| **Triggered** | 0 | 3 (±1) | 3 (±0) | 0 | 5 (±0) | 2 (±2)|

**MONTHLY COMPARISON**

| **Training Policy** | **Weekly: *Overall Acc*** | **Weekly: *Winter Acc*** | **Monthly: *Overall Acc*** | **Monthly: *Winter Acc*** |
| --- | --- | --- | --- | --- |
| **Constant** | 90.7% (±0.3) | 89.3% (±1.1) | 92.8% (±0.2) | 91.8% (±0.2) |
| **Triggered** | 91.5% (±0.8) | 91.2% (±0.3) | 94.7% (±0.2) | 94.3% (±0.3)|

## Reproduction

Environment setup:
- Recommended language: `python 3.14.5`
- Recommended operating system: native Linux or Windows WSL2 for Tensorflow
- Virtual environment (venv in VSCode recommended): for Windows create with `python -m venv .venv`
    - Mac/Linux: `python3 -m venv .venv`
    - And activate: `source tf/bin/activate`
- Install Tensorflow:
    - For GPU users: `pip install tensorflow[and-cuda]`
    - For CPU users: `pip install tensorflow`
- Install various supporting packages:
    - Keras tuner: `pip install -q -U keras-tuner`
    - Matplotlib: `pip install matplotlib`
    - pandas: `pip install pandas`
    - sklearn: `pip install -U scikit-learn`
    - scipy: `pip install scipy`

## Repository Guide

| Path | Purpose |
|---|---|
| `data-processing/pi_dataset/` | Build and validate the forecasting dataset |
| `temporal_models/` | Pre-training, drift monitoring, adaptation, and evaluation |
| `results/` | Generated datasets, experiment outputs, and feasibility analyses |

## Limitations

The main limitations of the project are summarized:
- Due to true patient admit data obfuscation by MIMIC, only the seasonality (Spring, Summer, Fall, or Winter) and day of the week features are preserved. Therefore, all 12 years of patients must be pooled into a singular composite year, as true admission year is unknown.
    - So, this study attempts to forecast along a seasonal trend for this composite year. 
    - To avoid complete randomness within a given season, a linear least squares approach is used along with a true %ILI (influenza) trend, thus increasing realism. But, there is still some data simulation occuring. 
- Lack of transformer architectures.
    - This study evaluated three LSTM architectures, but no transformers were utilized. For future work, a highly recommended direction would be the use of a TFT (temporal fusion transformer).
- Only one hospital is used in the MIMIC dataset.
    - Future studies should investigate multiple hospitals across diverse locations to evaluate the generalization capabilities of the models and approach. 

## Report

Along with this repository is an accompanying 16-page report, providing high-level diagrams, detailed algorithms, and technical explanations. It can be found (also through GitHub) here: https://github.com/Dueling-W/SciML-GirardW-Fall26/blob/main/Final%20Paper/GirardW_FinalPaper_MTH602.pdf. 
