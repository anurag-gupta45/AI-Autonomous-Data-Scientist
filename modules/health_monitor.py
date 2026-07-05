import pandas as pd


def calculate_health_score(df, target):

    score = 100
    report = []

    # Missing values
    missing = int(df.isnull().sum().sum())

    if missing == 0:
        report.append(("✅ Missing Values", "Excellent"))
    else:
        score -= min(missing, 20)
        report.append(("⚠ Missing Values", f"{missing} missing values"))

    # Duplicate rows
    duplicates = int(df.duplicated().sum())

    if duplicates == 0:
        report.append(("✅ Duplicate Rows", "Excellent"))
    else:
        score -= min(duplicates, 10)
        report.append(("⚠ Duplicate Rows", f"{duplicates} duplicates"))

    # Constant columns
    constant_cols = [
        col for col in df.columns
        if df[col].nunique() <= 1
    ]

    if len(constant_cols) == 0:
        report.append(("✅ Constant Columns", "None"))
    else:
        score -= len(constant_cols) * 5
        report.append(("⚠ Constant Columns", ", ".join(constant_cols)))

    # Target balance (classification only)
    if target in df.columns:

        counts = df[target].value_counts()

        if len(counts) > 1:

            ratio = counts.min() / counts.max()

            if ratio > 0.5:
                report.append(("✅ Target Balance", "Balanced"))
            else:
                score -= 10
                report.append(("⚠ Target Balance", "Imbalanced"))

    score = max(score, 0)

    return score, report