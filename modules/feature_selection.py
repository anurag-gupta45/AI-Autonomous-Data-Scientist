import pandas as pd

from sklearn.feature_selection import (
    SelectKBest,
    mutual_info_classif,
    mutual_info_regression
)


def select_best_features(X, y, problem_type, k=10):
    """
    Select top-k important features.
    """

    if problem_type == "Classification":
        selector = SelectKBest(
            score_func=mutual_info_classif,
            k=min(k, X.shape[1])
        )
    else:
        selector = SelectKBest(
            score_func=mutual_info_regression,
            k=min(k, X.shape[1])
        )

    selector.fit(X, y)

    scores = pd.DataFrame({
        "Feature": X.columns,
        "Score": selector.scores_
    })

    scores = scores.sort_values(
        by="Score",
        ascending=False
    )

    selected = scores.head(k)

    return selected