import pandas as pd


def generate_ai_insights(df, results, target):

    insights = []

    # Dataset info
    rows, cols = df.shape

    insights.append(f"📊 Dataset contains **{rows} rows** and **{cols} columns**.")

    # Missing values
    missing = df.isnull().sum().sum()

    if missing == 0:
        insights.append("✅ No missing values detected.")
    else:
        insights.append(f"⚠ Dataset contains **{missing} missing values**.")

    # Duplicate rows
    duplicates = df.duplicated().sum()

    if duplicates == 0:
        insights.append("✅ No duplicate rows found.")
    else:
        insights.append(f"⚠ {duplicates} duplicate rows detected.")

    # Target information
    unique = df[target].nunique()

    insights.append(
        f"🎯 Target column has **{unique} unique classes/values**."
    )

    # Best Model
    best = results.iloc[0]

    metric = results.columns[1]

    insights.append(
        f"🏆 Best Model: **{best['Model']}**"
    )

    insights.append(
        f"📈 {metric}: **{best[metric]:.4f}**"
    )

    # Recommendations

    if missing > 0:
        insights.append(
            "💡 Recommendation: Handle missing values before training."
        )

    if duplicates > 0:
        insights.append(
            "💡 Recommendation: Remove duplicate records."
        )

    if rows < 100:
        insights.append(
            "💡 Dataset is small. More data may improve performance."
        )

    if unique > 20:
        insights.append(
            "💡 Regression problem detected or many target classes."
        )

    return insights