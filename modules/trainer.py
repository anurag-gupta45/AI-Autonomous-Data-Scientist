import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, r2_score

# Classification
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.svm import SVC

# Regression
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor


def train_models(X, y, problem_type):

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    if problem_type == "Classification":

        models = {
            "Logistic Regression": LogisticRegression(max_iter=1000),
            "Decision Tree": DecisionTreeClassifier(random_state=42),
            "Random Forest": RandomForestClassifier(random_state=42),
            "KNN": KNeighborsClassifier(),
            "Naive Bayes": GaussianNB(),
            "SVM": SVC()
        }

        scoring = "accuracy"

    else:

        models = {
            "Linear Regression": LinearRegression(),
            "Decision Tree": DecisionTreeRegressor(random_state=42),
            "Random Forest": RandomForestRegressor(random_state=42),
            "Ridge": Ridge(),
            "Lasso": Lasso()
        }

        scoring = "r2"

    results = []

    best_model = None
    best_score = float("-inf")
    best_name = ""

    for name, model in models.items():

        # ---------- Cross Validation ----------
        cv_scores = cross_val_score(
            model,
            X,
            y,
            cv=5,
            scoring=scoring
        )

        cv_mean = cv_scores.mean()
        cv_std = cv_scores.std()

        # ---------- Train/Test ----------
        model.fit(X_train, y_train)

        prediction = model.predict(X_test)

        if problem_type == "Classification":
            score = accuracy_score(y_test, prediction)
        else:
            score = r2_score(y_test, prediction)

        results.append({

            "Model": name,

            "Score": round(score, 4),

            "CV Mean": round(cv_mean, 4),

            "CV Std": round(cv_std, 4)

        })

        if score > best_score:

            best_score = score
            best_model = model
            best_name = name

    result_df = pd.DataFrame(results)

    result_df = result_df.sort_values(
        by="Score",
        ascending=False
    )

    os.makedirs("models", exist_ok=True)

    joblib.dump(best_model, "models/best_model.pkl")
    joblib.dump(list(X.columns), "models/feature_columns.pkl")

    metadata = {

        "problem_type": problem_type,

        "model_name": best_name,

        "best_score": float(best_score)

    }

    with open("models/model_metadata.json", "w") as f:

        json.dump(metadata, f, indent=4)

    print("✅ Best model saved")
    print("✅ Feature columns saved")
    print("✅ Metadata saved")

    return result_df, best_model