"""K-nearest neighbours on the synthetic habitat map."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler

from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.habitats import SPECIES, true_probabilities

NEIGHBOURS = [1, 3, 5, 7, 11, 15, 21, 31, 45, 65, 101, 151, 251, 401]
#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7


def folds() -> StratifiedKFold:
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def knn(n_neighbors: int, scaled: bool = True) -> Pipeline:
    """KNN with Euclidean distance, optionally after standardising the features."""
    scaler = StandardScaler() if scaled else "passthrough"
    return Pipeline([("scaler", scaler), ("model", KNeighborsClassifier(n_neighbors))])


def tuned_knn(scaled: bool = True) -> GridSearchCV:
    """KNN whose number of neighbours is chosen by cross-validated accuracy."""
    return GridSearchCV(
        knn(5, scaled), {"model__n_neighbors": NEIGHBOURS}, cv=folds(), return_train_score=True
    )


def build_models() -> dict[str, BaseEstimator]:
    """Models compared in the study."""
    return {
        "Baseline (most common species)": DummyClassifier(strategy="most_frequent"),
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "KNN, unscaled features": tuned_knn(scaled=False),
        "KNN, scaled features": tuned_knn(scaled=True),
    }


def score_models(
    fitted: dict[str, BaseEstimator], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Accuracy and macro F1, plus the best possible rule as a reference."""
    predictions = {name: model.predict(X_test) for name, model in fitted.items()}
    best = np.array(SPECIES, dtype=object)[true_probabilities(X_test).argmax(axis=1)]
    predictions["Best possible rule"] = best
    return pd.DataFrame(
        [
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predicted),
                "macro_f1": f1_score(y_test, predicted, average="macro"),
            }
            for name, predicted in predictions.items()
        ]
    )


def irrelevant_feature_effect(
    X: pd.DataFrame, y: pd.Series, counts=(0, 1, 2, 5, 10, 20, 50), n_neighbors: int = 21
) -> pd.DataFrame:
    """Cross-validated accuracy after adding columns of pure noise."""
    noise = np.random.default_rng(RANDOM_STATE).normal(size=(len(X), max(counts)))
    rows = []
    for count in counts:
        features = np.column_stack([X.to_numpy(), noise[:, :count]])
        for name, model in {
            "KNN": knn(n_neighbors),
            "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        }.items():
            accuracy = cross_val_score(model, features, y, cv=folds()).mean()
            rows.append({"noise_features": count, "model": name, "accuracy": accuracy})
    return pd.DataFrame(rows)
