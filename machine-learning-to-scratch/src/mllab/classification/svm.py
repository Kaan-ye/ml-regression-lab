"""Support vector machines on the synthetic inspection data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.inspection import true_probability

C_GRID = [0.01, 0.1, 1.0, 10.0, 100.0, 1_000.0]
GAMMA_GRID = [0.01, 0.1, 1.0, 10.0, 100.0]
#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7


def svm(kernel: str = "rbf", **parameters) -> Pipeline:
    """Standardised features followed by a support vector classifier."""
    return Pipeline([("scaler", StandardScaler()), ("model", SVC(kernel=kernel, **parameters))])


def build_models() -> dict[str, BaseEstimator]:
    """Baseline and one tuned SVM per kernel."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    small_c = [c for c in C_GRID if c <= 100]
    return {
        "Baseline (most common result)": DummyClassifier(strategy="most_frequent"),
        "Linear SVM": GridSearchCV(svm("linear"), {"model__C": small_c}, cv=cv),
        "Polynomial SVM (degree 2)": GridSearchCV(
            svm("poly", degree=2, coef0=1.0), {"model__C": small_c}, cv=cv
        ),
        "RBF SVM": GridSearchCV(
            svm("rbf"), {"model__C": C_GRID, "model__gamma": GAMMA_GRID}, cv=cv
        ),
    }


def support_vector_count(model: BaseEstimator) -> int | None:
    """Number of training points that define the border, if the model is an SVM."""
    pipeline = getattr(model, "best_estimator_", model)
    return int(pipeline["model"].n_support_.sum()) if isinstance(pipeline, Pipeline) else None


def score_models(
    fitted: dict[str, BaseEstimator], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Accuracy and macro F1, plus the best possible rule as a reference."""
    predictions = {name: model.predict(X_test) for name, model in fitted.items()}
    predictions["Best possible rule"] = (true_probability(X_test) >= 0.5).astype(int)
    return pd.DataFrame(
        [
            {
                "model": name,
                "accuracy": accuracy_score(y_test, predicted),
                "macro_f1": f1_score(y_test, predicted, average="macro"),
                "support_vectors": support_vector_count(fitted[name]) if name in fitted else None,
            }
            for name, predicted in predictions.items()
        ]
    ).astype({"support_vectors": "Int64"})


def grid_scores(search: GridSearchCV) -> pd.DataFrame:
    """Validation accuracy of the RBF search as a table of gamma by C."""
    result = pd.DataFrame(search.cv_results_)
    return result.astype({"param_model__C": float, "param_model__gamma": float}).pivot(
        index="param_model__gamma", columns="param_model__C", values="mean_test_score"
    )


def margin_width(model: SVC) -> float:
    """Distance between the two margin lines of a linear SVM."""
    return float(2 / np.linalg.norm(model.coef_))
