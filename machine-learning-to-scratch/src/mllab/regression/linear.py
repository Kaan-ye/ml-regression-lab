"""Experiment definitions, cross-validation and model fitting.

Every learned transformation (scaling, imputation, ...) lives inside a
``Pipeline``. During cross-validation scikit-learn then fits it on each training
fold separately, so information from the validation fold never leaks into the
transformation. Doing ``scaler.fit(X)`` on the full dataset before splitting is
the classic data-leakage mistake this structure prevents.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.housing import SIMPLE_FEATURE

CV_SCORING = {
    "mae": "neg_mean_absolute_error",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
}


@dataclass
class Experiment:
    """One model together with the feature subset it is trained on.

    Attributes:
        name: Identifier used in result tables and figures.
        estimator: Any unfitted scikit-learn estimator or pipeline.
        features: Columns this experiment receives.
        description: Short human-readable summary for reports.
    """

    name: str
    estimator: BaseEstimator
    features: list[str] = field(default_factory=list)
    description: str = ""


def build_experiments(all_features: list[str], include_regularized: bool = True) -> list[Experiment]:
    """Return baseline/OLS models and optional tuned Ridge/Lasso models.

    Regularized models use inner CV for alpha; cross_validate_experiments
    wraps that search in outer CV for a fair comparison.

    1. **Baseline** — predicts the training mean for every row. Any useful model
       must beat it; it is the reference point R² is measured against.
    2. **Simple regression** — a single feature, so the fitted line can be drawn
       and the coefficient read directly.
    3. **Multiple regression** — all eight features. Still a *linear* model:
       adding predictors does not make it non-linear.

    Args:
        all_features: Every available feature column.

    Returns:
        Experiments in increasing order of complexity.
    """
    experiments = [
        Experiment(
            name="baseline_mean",
            estimator=DummyRegressor(strategy="mean"),
            features=list(all_features),
            description="Predicts the mean of the training target for every row",
        ),
        Experiment(
            name="simple_linear",
            estimator=Pipeline([("model", LinearRegression())]),
            features=[SIMPLE_FEATURE],
            description=f"Ordinary least squares on {SIMPLE_FEATURE} only",
        ),
        Experiment(
            name="multiple_linear",
            # Scaling is not required for ordinary least squares, but it puts the
            # coefficients on a comparable footing (one standard deviation each).
            estimator=Pipeline(
                [("scaler", StandardScaler()), ("model", LinearRegression())]
            ),
            features=list(all_features),
            description="Ordinary least squares on all features, standardised",
        ),
    ]

    if include_regularized:
        inner_cv = KFold(n_splits=3, shuffle=True, random_state=RANDOM_STATE)
        for name, model, alphas in [
            ("ridge", Ridge(), [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]),
            ("lasso", Lasso(max_iter=20000), [0.0001, 0.001, 0.01, 0.1, 1.0]),
        ]:
            pipeline = Pipeline([("scaler", StandardScaler()), ("model", model)])
            experiments.append(Experiment(
                name=name,
                estimator=GridSearchCV(pipeline, {"model__alpha": alphas},
                    scoring="neg_root_mean_squared_error", cv=inner_cv),
                features=list(all_features),
                description=f"{name.title()} with training-only alpha search",
            ))
    return experiments


def cross_validate_experiments(
    experiments: list[Experiment],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = N_SPLITS,
) -> pd.DataFrame:
    """Run K-fold cross-validation inside the training set.

    This is where models are compared. The test set is not involved, so the
    comparison can be repeated as often as needed without spoiling the final
    evaluation. The standard deviation across folds indicates how stable each
    score is.

    Args:
        experiments: Experiments to score.
        X_train: Training features.
        y_train: Training target.
        n_splits: Number of folds.

    Returns:
        One row per experiment with the mean and standard deviation of each metric.
    """
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = []
    for experiment in experiments:
        scores = cross_validate(
            clone(experiment.estimator),
            X_train[experiment.features],
            y_train,
            cv=cv,
            scoring=CV_SCORING,
        )
        rows.append(
            {
                "model": experiment.name,
                "cv_mae_mean": -scores["test_mae"].mean(),
                "cv_mae_std": scores["test_mae"].std(),
                "cv_rmse_mean": -scores["test_rmse"].mean(),
                "cv_rmse_std": scores["test_rmse"].std(),
                "cv_r2_mean": scores["test_r2"].mean(),
                "cv_r2_std": scores["test_r2"].std(),
            }
        )
    return pd.DataFrame(rows)


def fit_experiments(
    experiments: list[Experiment], X_train: pd.DataFrame, y_train: pd.Series
) -> dict[str, BaseEstimator]:
    """Fit every experiment on the complete training set.

    Args:
        experiments: Experiments to fit.
        X_train: Training features.
        y_train: Training target.

    Returns:
        Mapping from experiment name to the fitted estimator.
    """
    fitted: dict[str, BaseEstimator] = {}
    for experiment in experiments:
        estimator = clone(experiment.estimator)
        estimator.fit(X_train[experiment.features], y_train)
        fitted[experiment.name] = estimator
    return fitted


def coefficient_table(pipeline: Pipeline, features: list[str]) -> pd.DataFrame:
    """Extract the coefficients of a fitted linear pipeline.

    A large coefficient does not by itself identify "the most important
    feature". Coefficients depend on the scale of each feature and on how the
    features relate to one another: two correlated predictors can end up with
    large coefficients of opposite sign that mostly cancel out. And an
    association is not a causal effect.

    Args:
        pipeline: Fitted pipeline whose final step is named ``model``.
        features: Feature names in the order the pipeline received them.

    Returns:
        Coefficients sorted by absolute size; the intercept is attached as
        ``.attrs["intercept"]``.
    """
    model = pipeline.named_steps["model"]
    table = pd.DataFrame({"feature": features, "coefficient": model.coef_})
    table["abs_coefficient"] = table["coefficient"].abs()
    table = table.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    table.attrs["intercept"] = float(np.ravel(model.intercept_)[0])
    return table
