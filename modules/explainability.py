import os
import joblib
import shap
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.linear_model import LogisticRegression, LinearRegression


MODEL_PATH = "models/best_model.pkl"


def load_model():

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found.")

    return joblib.load(MODEL_PATH)


def get_feature_importance(X):

    model = load_model()

    if hasattr(model, "feature_importances_"):

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": model.feature_importances_
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        return importance

    elif hasattr(model, "coef_"):

        importance = pd.DataFrame({
            "Feature": X.columns,
            "Importance": abs(model.coef_[0])
        })

        importance = importance.sort_values(
            by="Importance",
            ascending=False
        )

        return importance

    return None


def get_explainer(model, X):

    if isinstance(model, (
        RandomForestClassifier,
        RandomForestRegressor,
        DecisionTreeClassifier,
        DecisionTreeRegressor
    )):

        return shap.TreeExplainer(model)

    elif isinstance(model, (
        LogisticRegression,
        LinearRegression
    )):

        return shap.LinearExplainer(model, X)

    else:

        return shap.Explainer(model.predict, X)


def create_shap_summary(X):

    model = load_model()

    explainer = get_explainer(model, X)

    shap_values = explainer(X)

    fig = plt.figure(figsize=(10,6))

    shap.summary_plot(
        shap_values,
        X,
        show=False
    )

    return fig


def create_waterfall(X, row):

    model = load_model()

    explainer = get_explainer(model, X)

    shap_values = explainer(X)

    fig = plt.figure(figsize=(10, 6))

    # Multi-class classification
    if len(shap_values.values.shape) == 3:

        # Explain first class
        shap.plots.waterfall(
            shap_values[row, :, 0],
            show=False
        )

    else:

        shap.plots.waterfall(
            shap_values[row],
            show=False
        )

    return fig


def explain_single_prediction(X, row):

    model = load_model()

    explainer = get_explainer(model, X)

    shap_values = explainer(X)

    values = pd.DataFrame({
        "Feature": X.columns,
        "Contribution": shap_values.values[row]
    })

    values["Absolute"] = values["Contribution"].abs()

    values = values.sort_values(
        by="Absolute",
        ascending=False
    )

    return values.drop(columns="Absolute")