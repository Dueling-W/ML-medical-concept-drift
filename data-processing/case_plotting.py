import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 




if __name__ == "__main__":

    root = "/home/wgirard/Documents/physionet.org/files/mimiciii/1.4/"
    dx = pd.read_csv(f"{root}/DIAGNOSES_ICD.csv.gz", usecols=["HADM_ID", "ICD9_CODE"], dtype={"ICD9_CODE": str})
    adm = pd.read_csv(f"{root}/ADMISSIONS.csv.gz", usecols=["HADM_ID", "ADMITTIME"], parse_dates=["ADMITTIME"])

    print(len(dx))
    print(len(adm))    

    # 487: influenza
    # 488: influenza due to identified avian influenza virus
    # 480: viral pneumonia
    # 466: Acute bronchitis and bronchiolitis
    # 482: other bacterial pneumonia
    flu_hadm = dx.loc[dx.ICD9_CODE.str.startswith(("487", "488", "480", "466"), na=False), "HADM_ID"].unique() # flu
    adm["month"] = adm.ADMITTIME.dt.month
    adm["flu"] = adm.HADM_ID.isin(flu_hadm)

    print(len(flu_hadm))


    by_month = adm.groupby("month").agg(total=("HADM_ID", "size"), flu=("flu", "sum"))
    print(by_month)
    by_month["flu_rate"] = by_month.flu / by_month.total

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    by_month.flu.plot.bar(ax=ax[0], title="Viral illness admissions by month")
    by_month.flu_rate.plot.bar(ax=ax[1], title="Viral illness share of admissions by month")

    plt.tight_layout()
    plt.savefig('figures/viral_infections_chart.png')
    plt.show()

