import os
import joblib
import pandas as pd

from modules.preprocessor import preprocess_prediction


MODEL_PATH = "models/best_model.pkl"
LABEL_PATH = "models/label_mapping.pkl"


def predict_dataset(df):
    """
    Predict using the saved model.
    """

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("No trained model found.")

    # Load trained model
    model = joblib.load(MODEL_PATH)

    # Preprocess dataset
    X = preprocess_prediction(df)

    # Predict
    predictions = model.predict(X)

    # Convert numeric predictions back to labels
    if os.path.exists(LABEL_PATH):

        mapping = joblib.load(LABEL_PATH)

        predictions = [
            mapping.get(int(pred), pred)
            for pred in predictions
        ]

    # Create output
    result = df.copy()

    result["Prediction"] = predictions

    return result