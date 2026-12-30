"""Elastic Net compared with OLS, Ridge and Lasso on correlated features.

scikit-learn minimises

    ``1/(2n) * ||y - Xw||^2 + alpha * l1_ratio * ||w||_1
    + alpha * (1 - l1_ratio) / 2 * ||w||^2``

``l1_ratio = 1`` is Lasso; values towards 0 behave more like Ridge.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.base import BaseEstimator
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.sensors import GROUP_EFFECTS, generate_data, split_xy, true_coefficients
from ..evaluation import regression_metrics

ALPHAS = np.logspace(-2, 1, 13)
RIDGE_ALPHAS = np.logspace(-1, 4, 16)
#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 2_000
TEST_SEED = 7
L1_RATIOS = [0.1, 0.3, 0.5, 0.7, 0.9]


def _pipeline(model: BaseEstimator) -> Pipeline:
    return Pipeline([("scaler", StandardScaler()), ("model", model)])


def build_models() -> dict[str, BaseEstimator]:
    """Return the four unfitted models; penalties are tuned by cross-validation."""
    cv = KFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)

    def search(model: BaseEstimator, grid: dict) -> GridSearchCV:
        return GridSearchCV(_pipeline(model), grid, scoring="neg_mean_squared_error", cv=cv)

    return {
        "OLS": _pipeline(LinearRegression()),
        "Ridge": search(Ridge(), {"model__alpha": RIDGE_ALPHAS}),
        "Lasso": search(Lasso(max_iter=50_000), {"model__alpha": ALPHAS}),
        "Elastic Net": search(
            ElasticNet(max_iter=50_000),
            {"model__alpha": ALPHAS, "model__l1_ratio": L1_RATIOS},
        ),
    }


def raw_coefficients(fitted: BaseEstimator, features: list[str]) -> pd.Series:
    """Coefficients in the original feature units, comparable with the true ones."""
    pipeline = getattr(fitted, "best_estimator_", fitted)
    scale = pipeline.named_steps["scaler"].scale_
    return pd.Series(pipeline.named_steps["model"].coef_ / scale, index=features)


def selection_summary(coefficients: pd.Series) -> dict[str, float]:
    """Count relevant and irrelevant features kept, and the coefficient error."""
    truth = true_coefficients().loc[coefficients.index]
    kept = coefficients != 0
    return {
        "relevant_kept": int((kept & (truth != 0)).sum()),
        "irrelevant_kept": int((kept & (truth == 0)).sum()),
        "coefficient_rmse": float(np.sqrt(np.mean((coefficients - truth) ** 2))),
    }


def group_table(coefficients: pd.DataFrame) -> pd.DataFrame:
    """Number of non-zero coefficients per sensor group for each model."""
    group = coefficients.index.str.rsplit("_", n=1).str[0]
    counts = (coefficients != 0).groupby(group).sum()
    return counts.loc[[*GROUP_EFFECTS, "channel"]]


def fit_and_score(
    train: pd.DataFrame, test: pd.DataFrame
) -> tuple[dict[str, BaseEstimator], pd.DataFrame, pd.DataFrame]:
    """Fit every model on ``train`` and score it on ``test``.

    Returns:
        ``(fitted models, score table, raw-unit coefficients)``.
    """
    X_train, y_train = split_xy(train)
    X_test, y_test = split_xy(test)
    fitted, rows, coefficients = {}, [], {}
    for name, model in build_models().items():
        fitted[name] = model.fit(X_train, y_train)
        coefficients[name] = raw_coefficients(model, list(X_train.columns))
        rows.append(
            {
                "model": name,
                **regression_metrics(y_test, model.predict(X_test)),
                **selection_summary(coefficients[name]),
            }
        )
    return fitted, pd.DataFrame(rows), pd.DataFrame(coefficients)


def _one_repeat(repeat: int, n_test: int) -> pd.DataFrame:
    train = generate_data(seed=1_000 + repeat)
    test = generate_data(n_test, seed=9_000 + repeat)
    return fit_and_score(train, test)[1].assign(repeat=repeat)


def repeated_simulation(n_repeats: int = 20, n_test: int = N_TEST) -> pd.DataFrame:
    """Repeat the experiment on freshly generated training and test sets.

    A single small dataset can favour one model by luck. Because the generator is
    available, the whole experiment can simply be run again.
    """
    results = Parallel(n_jobs=-1)(delayed(_one_repeat)(i, n_test) for i in range(n_repeats))
    return pd.concat(results, ignore_index=True)
