# Notes

A file dedicated to rough notes throughout the project, dated week-by-week. While the notes could be in my Obsidian-Notes repository, this file exists here for convienence. 

A more detailed week-by-week schedule can be found in Google Docs, titled: ["Fall Semester Research Syllabus."](https://docs.google.com/document/d/1NAZbm_kf0CLTPFoJF5wyjPCsL0te4U_ZrEI82xWCD1o/edit?usp=sharing)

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