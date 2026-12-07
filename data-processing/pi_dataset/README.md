# P&I Dataset Pipeline

## Inputs and Access

MIMIC-III requires training and dataset access approval, therefore, this project cannot legally supply you with the raw MIMIC files. The general acquisition process is detailed below:
- You must: be a credentialed user on PhysioNet, complete the required CITI Data or Specimens Only Research, and sign the data use agreement per [MIMIC datapage](https://physionet.org/content/mimiciii/1.4/).
- Download the files using your preferred method (e.g., cloud or wget through terminal).
- Set your proper input directory in the [dataset config](../pi_dataset/config.py) on line 16: 
    - E.g., if on Linux: `/home/{username}/Documents/physionet.org/files/mimiciii/1.4/`
- Once downloaded, extract all files to raw `.csv` files in the same folder. 
- We use the `ADMISSIONS, ICU_STAYS, DIAGNOSES_ICD, and PATIENTS` tables, as detailed in `io_mimic.py`.

## Calendar and Cohort

Since MIMIC obfuscates true patient dates, the resultant dataset is a composite of all 12 years. 
- The dataset pools admissions onto a 52-week 2001-2002 reference year, which stretches from May 28, 2001 through May 26, 2002. May 27 is excluded to prevent wrap-around.
- For P&I forecasting purposes, MIMIC only really provides the true P&I count across four seasons, with day of the week preserved. 
    - So %influenza (%ILI) data from ILINet was linearly rescaled before it was used to reconstruct the daily distribution of admissions. 
    - Seasonal total and day of week total within each season was properly preserved. 

## Dataset Versions

Historical data builds are summarized as follows:
- `v2`: only used P&I as-of, weekday, and temperature normal as features. Only performed next 7-day forecast.
- `v3`: added all-cause admissions, census, and average patient temperature/glucose. Expanded to 7-day and 30-day sum forecasts as well.
- `v4`: same features but P&I stays are re-dated along the ILINet trend within their season and weekday. 

When building the dataset, it is highly recommended to use `v4`, as it is the most-recent and what all results in the accompanying paper are based upon. 

## Build with Current Config (v4)

```bash
python data-processing/pi_dataset/build_dataset.py
```
