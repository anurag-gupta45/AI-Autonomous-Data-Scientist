import os
import json


def dashboard_summary(df):

    summary = {}

    summary["Rows"] = df.shape[0]
    summary["Columns"] = df.shape[1]
    summary["Missing"] = int(df.isnull().sum().sum())
    summary["Duplicates"] = int(df.duplicated().sum())

    summary["Problem Type"] = "Not Trained"
    summary["Best Model"] = "Not Available"

    metadata_file = "models/model_metadata.json"

    if os.path.exists(metadata_file):

        try:

            with open(metadata_file, "r") as f:
                metadata = json.load(f)

            summary["Problem Type"] = metadata.get(
                "problem_type",
                "Unknown"
            )

            summary["Best Model"] = (
                metadata.get("model_name")
                or metadata.get("best_model")
                or metadata.get("model")
                or "Unknown"
            )

        except Exception:
            pass

    return summary