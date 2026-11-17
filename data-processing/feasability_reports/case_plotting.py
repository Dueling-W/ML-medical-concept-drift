import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 




if __name__ == "__main__":

    root = "/home/wgirard/Documents/physionet.org/files/mimiciii/1.4/"
    dx = pd.read_csv(f"{root}/DIAGNOSES_ICD.csv.gz", usecols=["HADM_ID", "ICD9_CODE"], dtype={"ICD9_CODE": str})
    adm = pd.read_csv(f"{root}/ADMISSIONS.csv.gz", usecols=["HADM_ID", "ADMITTIME"], parse_dates=["ADMITTIME"])

    # 487: influenza
    # 488: influenza due to identified avian influenza virus
    # 480: viral pneumonia
    # 466: Acute bronchitis and bronchiolitis
    # 482: other bacterial pneumonia
    """
    prefixes = tuple(str(i) for i in range(480, 489)) + ("466",) # "480".."488", "466"
    print(prefixes)
    """
    prefixes = ("487", "488")
    flu_hadm = dx.loc[dx.ICD9_CODE.str.startswith(prefixes, na=False), "HADM_ID"].unique()
    adm["month"] = adm.ADMITTIME.dt.month
    adm["flu"] = adm.HADM_ID.isin(flu_hadm)

    print(len(flu_hadm))
    by_month = adm.groupby("month").agg(total=("HADM_ID", "size"), flu=("flu", "sum"))
    by_month["flu_rate"] = by_month.flu / by_month.total

    print(by_month)

    

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))

    by_month.flu.plot.bar(ax=ax[0], title="Pnuemonia admissions by month")
    by_month.flu_rate.plot.bar(ax=ax[1], title="Pnuemonia share of admissions by month")

    plt.tight_layout()
    plt.savefig('figures/viral_infections_chart.png')
    plt.show()


