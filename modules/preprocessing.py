import pandas as pd

def dataset_summary(df):
    summary = {}

    summary["Rows"] = df.shape[0]
    summary["Columns"] = df.shape[1]
    summary["Missing Values"] = df.isnull().sum().sum()
    summary["Duplicate Rows"] = df.duplicated().sum()

    summary["Numeric Columns"] = len(df.select_dtypes(include="number").columns)
    summary["Categorical Columns"] = len(df.select_dtypes(include="object").columns)

    return summary