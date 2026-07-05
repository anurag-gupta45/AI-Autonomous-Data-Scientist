import pandas as pd
import joblib
import json
import os

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


def evaluate_model(X, y):

    metadata = json.load(
        open("models/model_metadata.json")
    )

    problem_type = metadata["problem_type"]

    model = joblib.load("models/best_model.pkl")

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    prediction = model.predict(X_test)

    if problem_type == "Classification":

        metrics = {
            "Accuracy": accuracy_score(y_test, prediction),
            "Precision": precision_score(
                y_test,
                prediction,
                average="weighted",
                zero_division=0
            ),
            "Recall": recall_score(
                y_test,
                prediction,
                average="weighted",
                zero_division=0
            ),
            "F1 Score": f1_score(
                y_test,
                prediction,
                average="weighted",
                zero_division=0
            )
        }

        cm = confusion_matrix(y_test, prediction)

        report = classification_report(
            y_test,
            prediction,
            output_dict=True
        )

        report = pd.DataFrame(report).transpose()

        return metrics, cm, report

    else:

        metrics = {
            "MAE": mean_absolute_error(y_test, prediction),
            "RMSE": mean_squared_error(
                y_test,
                prediction,
                squared=False
            ),
            "R² Score": r2_score(
                y_test,
                prediction
            )
        }

        return metrics, None, None