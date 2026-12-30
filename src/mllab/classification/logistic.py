"""Logistic regression on the synthetic churn data."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.churn import TRUE_COEFFICIENTS
from .metrics import average_cost, classification_metrics

#: L2 penalty strengths. Older scikit-learn versions use C = 1 / alpha instead.
ALPHAS = np.logspace(-3, 3, 13)


def folds() -> StratifiedKFold:
    """Shuffled folds that keep the churn rate equal."""
    return StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)


def build_model() -> GridSearchCV:
    """Scaled logistic regression whose alpha is chosen by cross-validated log loss."""
    pipeline = Pipeline(
        [("scaler", StandardScaler()), ("model", LogisticRegression(max_iter=1_000))]
    )
    return GridSearchCV(pipeline, {"model__alpha": ALPHAS}, scoring="neg_log_loss", cv=folds())


def out_of_fold_probability(fitted: GridSearchCV, X: pd.DataFrame, y: pd.Series) -> np.ndarray:
    """Training probabilities, each predicted by a model that did not see that row."""
    return cross_val_predict(
        fitted.best_estimator_, X, y, cv=folds(), method="predict_proba"
    )[:, 1]


def coefficient_table(fitted: GridSearchCV, features: list[str]) -> pd.DataFrame:
    """Log-odds coefficients in raw units and odds ratios, next to the true values."""
    pipeline = fitted.best_estimator_
    coefficient = pipeline.named_steps["model"].coef_[0] / pipeline.named_steps["scaler"].scale_
    truth = pd.Series(TRUE_COEFFICIENTS).loc[features].to_numpy()
    return pd.DataFrame(
        {
            "estimated": coefficient,
            "true": truth,
            "odds_ratio": np.exp(coefficient),
            "true_odds_ratio": np.exp(truth),
        },
        index=pd.Index(features, name="feature"),
    )


def compare_on_test(
    y_train: pd.Series, y_test: pd.Series, probability, truth, threshold: float
) -> pd.DataFrame:
    """Score the baseline, the model at two thresholds and the true probability."""
    baseline = np.full(len(y_test), y_train.mean())
    rows = [
        ("Baseline (nobody leaves)", baseline, 0.5),
        ("Logistic regression", probability, 0.5),
        ("Logistic regression", probability, threshold),
        ("True probability", truth, 0.5),
        ("True probability", truth, threshold),
    ]
    return pd.DataFrame(
        [
            {
                "model": name,
                "threshold": cut,
                **classification_metrics(y_test, values, cut),
                "cost": average_cost(y_test, values, cut),
            }
            for name, values, cut in rows
        ]
    )
