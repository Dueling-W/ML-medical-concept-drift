# Notes

A file dedicated to rough notes throughout the project, dated week-by-week. While the notes could be in my Obsidian-Notes repository, this file exists here for convienence. 

A more detailed week-by-week schedule can be found in Google Docs, titled: ["Fall Semester Research Syllabus."](https://docs.google.com/document/d/1dBlJ5mqStiVoW9EY7WzaO2PCpJDEHYXMS9PI9Y2Razk/edit?tab=t.0)
## Week 2: September 7th through September 13th

### Main Goals:
1. Research into concept drift detection
2. Dataset access to NHANES
3. Continue PyTorch course (goal --> hour 5 in video, up to basic model construction)

### Weekly Notes:
- NHANES access seems straight forward through here: https://wwwn.cdc.gov/nchs/nhanes/
- Idea is to download two cycles (so like 2017-2018 and 2011-2012)
- Try to use basic statistics to quantify drift/changes
    - So really just averages, distributions, etc.
    - Target features related to diabetes (BMI, glucose, blood pressure, sugar intake)
- Data for a cycle can be in different categories:
    - The concept drift diabetes paper targeted the following data sources: Demographics, Examination, Lab Results, Diet, Questionnaire, and Medical
- Data is in the XPT format
    - Probably can use pandas
    ``` python
    import pandas as pd
    
    df = pd.read_sas('file_name.xpt')

    # print df and write to csv
    print(df.head())
    df.to_csv("out.csv", index=False)
    ```

## Week 5: October 5th through October 11th

### Main Goals:
1. Download MIMIC-III and confirm seasonality with a chart. Want to observe a spike in influenza admissions through December-February.
2. Clone over the [mimic3-benchmarks repository](https://github.com/YerevaNN/mimic3-benchmarks). 
3. (if time) Formalize current KSWIN code into an actual module. Add support for *n* modules. Apply Bonferroni correction to the resultant p-values. Not sure if KSWIN can supply their exact p-values or if I can simply calculate it.


### Weekly Notes:
1. Run required code to download MIMIC per their documentation: `wget -r -N -c -np --user wgirard --ask-password https://physionet.org/files/mimiciii/1.4/`
    1. This will take a bit of time since it is 7GB compressed csv files.
    2. [MIMIC-III Docs](https://physionet.org/content/mimiciii/1.4/)
2. Run code to plot the flu-cases by month
