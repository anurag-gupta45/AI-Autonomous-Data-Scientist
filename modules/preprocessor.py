import os
import joblib
import pandas as pd
from pandas.api.types import is_numeric_dtype


def preprocess_data(df, target):
    """
    Preprocess dataset for training
    """

    # Remove unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    X = df.drop(columns=[target]).copy()
    y = df[target].copy()

    # Remove rows where target is missing
    mask = y.notna()
    X = X.loc[mask]
    y = y.loc[mask]

    # -----------------------------
    # Handle datetime columns
    # -----------------------------

    for col in X.columns:

        if X[col].dtype == "object":

            try:
                dt = pd.to_datetime(X[col])

                X[col + "_year"] = dt.dt.year
                X[col + "_month"] = dt.dt.month
                X[col + "_day"] = dt.dt.day
                X[col + "_hour"] = dt.dt.hour

                X.drop(columns=[col], inplace=True)

            except Exception:
                pass

    # -----------------------------
    # Missing values
    # -----------------------------

    numeric_cols = X.select_dtypes(include="number").columns
    X[numeric_cols] = X[numeric_cols].fillna(
        X[numeric_cols].median()
    )

    categorical_cols = X.select_dtypes(include="object").columns
    X[categorical_cols] = X[categorical_cols].fillna(
        "Unknown"
    )

    # -----------------------------
    # Encode categorical features
    # -----------------------------

    X = pd.get_dummies(X)

    # -----------------------------
    # Encode target
    # -----------------------------

    os.makedirs("models", exist_ok=True)

    print("=" * 60)
    print("TARGET COLUMN :", target)
    print("TARGET DTYPE  :", y.dtype)
    print("=" * 60)

    if not is_numeric_dtype(y):

        categories = list(
            y.astype("category").cat.categories
        )

        print("Detected Categories:")
        print(categories)

        mapping = dict(enumerate(categories))

        joblib.dump(
            mapping,
            "models/label_mapping.pkl"
        )

        print("✅ label_mapping.pkl saved")

        y = y.astype("category").cat.codes

    else:

        print("Target is numeric.")
        print("No label mapping required.")

    return X, y


def preprocess_prediction(df):
    """
    Preprocess dataset for prediction
    """

    # Remove unnamed columns
    df = df.loc[:, ~df.columns.str.contains("^Unnamed")]

    X = df.copy()

    # -----------------------------
    # Handle datetime columns
    # -----------------------------

    for col in X.columns:

        if X[col].dtype == "object":

            try:
                dt = pd.to_datetime(X[col])

                X[col + "_year"] = dt.dt.year
                X[col + "_month"] = dt.dt.month
                X[col + "_day"] = dt.dt.day
                X[col + "_hour"] = dt.dt.hour

                X.drop(columns=[col], inplace=True)

            except Exception:
                pass

    # -----------------------------
    # Missing values
    # -----------------------------

    numeric_cols = X.select_dtypes(include="number").columns
    X[numeric_cols] = X[numeric_cols].fillna(
        X[numeric_cols].median()
    )

    categorical_cols = X.select_dtypes(include="object").columns
    X[categorical_cols] = X[categorical_cols].fillna(
        "Unknown"
    )

    # -----------------------------
    # Encode features
    # -----------------------------

    X = pd.get_dummies(X)

    # -----------------------------
    # Match feature columns
    # -----------------------------

    feature_file = "models/feature_columns.pkl"

    if os.path.exists(feature_file):

        feature_columns = joblib.load(feature_file)

        # Add missing columns
        for col in feature_columns:
            if col not in X.columns:
                X[col] = 0

        # Remove extra columns
        X = X.reindex(columns=feature_columns, fill_value=0)

    return X