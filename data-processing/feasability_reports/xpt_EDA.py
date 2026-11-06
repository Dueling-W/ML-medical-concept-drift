"""
program for coverting and viewing xpt files found from the NHANES dataset/survey
also investigating xpt files to find basic feature drift
NHANES: https://wwwn.cdc.gov/nchs/nhanes/
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from river import drift
import random

def convert_xpt_csv(folder, file):

    df = pd.read_sas(f'{folder}/{file}.xpt')

    out_file = file + ".csv"
    df.to_csv(f'{folder}/{out_file}', index=False)


def data_explore():

    # read in earlier dataset
    df_1 = pd.read_csv('raw-data/bmx_99_00.csv') 
    bmi_1 = df_1['BMXBMI']
    bmi_1.dropna(inplace=True)
    bmi_1_values = bmi_1.values.tolist()  # extract raw values

    rng = np.random.default_rng(seed=42)   # modern API
    rng.shuffle(bmi_1_values) # shuffles in-place

    print(len(bmi_1_values))

    # later dataset
    df_2 = pd.read_csv('raw-data/bmx_17_18.csv')
    bmi_2 = df_2['BMXBMI']
    bmi_2.dropna(inplace=True)
    bmi_2_values = bmi_2.values.tolist() 

    rng.shuffle(bmi_2_values) # shuffles in-place
    print(len(bmi_2_values))


    bmi_list = bmi_1_values + bmi_2_values

    rng = random.Random(12345)
    kswin = drift.KSWIN(alpha=0.0007, seed=42)

    for i, val in enumerate(bmi_list):
        kswin.update(val)
        if kswin.drift_detected:
            print(f"Change detected at index {i}, input value: {val}")

    """
    plt.figure()
    plt.hist(bmi_values)
    plt.axvline(mean, color='red', linestyle='--', linewidth=1.5, label=f'Mean = {mean:.2f}')
    plt.xlabel("BMI (Body Mass Index)")
    plt.ylabel("Count")
    plt.title("BMI Histogram")
    plt.legend()
    plt.show()
    """


def main():

    data_explore()

if __name__=="__main__":
    main()