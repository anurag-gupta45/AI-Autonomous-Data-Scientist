import joblib
import json
import os

from sklearn.model_selection import GridSearchCV

# Classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression

# Regression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.linear_model import Ridge


def optimize_model(X, y):

    with open("models/model_metadata.json", "r") as f:
        metadata = json.load(f)

    problem = metadata["problem_type"]
    model_name = metadata["model_name"]

    if problem == "Classification":

        if model_name == "Random Forest":

            model = RandomForestClassifier(random_state=42)

            params = {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 5, 10, 20],
                "min_samples_split": [2, 5]
            }

        elif model_name == "Decision Tree":

            model = DecisionTreeClassifier(random_state=42)

            params = {
                "max_depth": [None, 5, 10, 20],
                "criterion": ["gini", "entropy"]
            }

        else:

            model = LogisticRegression(max_iter=2000)

            params = {
                "C": [0.01, 0.1, 1, 10, 100]
            }

        scoring = "accuracy"

    else:

        if model_name == "Random Forest":

            model = RandomForestRegressor(random_state=42)

            params = {
                "n_estimators": [50, 100, 200],
                "max_depth": [None, 5, 10]
            }

        elif model_name == "Decision Tree":

            model = DecisionTreeRegressor(random_state=42)

            params = {
                "max_depth": [None, 5, 10]
            }

        else:

            model = Ridge()

            params = {
                "alpha": [0.1, 1, 10, 100]
            }

        scoring = "r2"

    grid = GridSearchCV(
        model,
        params,
        cv=5,
        scoring=scoring,
        n_jobs=-1
    )

    grid.fit(X, y)

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        grid.best_estimator_,
        "models/optimized_model.pkl"
    )

    return (
        grid.best_estimator_,
        grid.best_score_,
        grid.best_params_
    )