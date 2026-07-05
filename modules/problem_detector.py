import pandas as pd

def analyze_target(target_series):
    """
    Analyze the selected target column.
    """

    info = {}

    # Remove missing values
    clean_target = target_series.dropna()

    info["Missing Values"] = target_series.isnull().sum()
    info["Unique Values"] = clean_target.nunique()
    info["Data Type"] = str(clean_target.dtype)

    # Detect problem type
    if clean_target.dtype == "object":
        info["Problem Type"] = "Classification"
    elif clean_target.nunique() <= 10:
        info["Problem Type"] = "Classification"
    else:
        info["Problem Type"] = "Regression"

    # Store class distribution
    if info["Problem Type"] == "Classification":
        info["Classes"] = clean_target.value_counts().to_dict()

    return info