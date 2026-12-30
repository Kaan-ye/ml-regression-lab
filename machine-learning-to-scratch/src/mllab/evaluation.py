"""Regression metrics, final test-set evaluation and residual analysis.

Regression has no "accuracy". The metrics used here are:

* **MAE** — mean absolute error, in the unit of the target. Easy to state in
  plain language: "on average the prediction is off by this much".
* **RMSE** — root mean squared error, same unit, but large errors weigh more
  because they are squared first. RMSE well above MAE signals a few big misses.
* **R²** — the share of the variance explained relative to predicting the mean.
  1.0 is perfect, 0.0 matches the mean baseline, and negative values mean the
  model is worse than that baseline.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

if TYPE_CHECKING:  # pragma: no cover
    from .regression.linear import Experiment


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """Compute MAE, RMSE and R² for one set of predictions.

    Args:
        y_true: Observed target values.
        y_pred: Predicted values.

    Returns:
        Dictionary with keys ``mae``, ``rmse`` and ``r2``.
    """
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_on_test(
    fitted: dict[str, Any],
    experiments: list[Experiment],
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> tuple[pd.DataFrame, dict[str, np.ndarray]]:
    """Score every fitted model on the held-out test set.

    This is the only place the test set is used. Running it repeatedly while
    tweaking models would turn it into a second training set and the reported
    numbers would become optimistic.

    Args:
        fitted: Mapping from experiment name to fitted estimator.
        experiments: The experiments, used for their feature lists.
        X_test: Test features.
        y_test: Test target.

    Returns:
        A metrics dataframe and a mapping from model name to its predictions.
    """
    rows, predictions = [], {}
    for experiment in experiments:
        y_pred = fitted[experiment.name].predict(X_test[experiment.features])
        predictions[experiment.name] = y_pred
        metrics = regression_metrics(y_test, y_pred)
        rows.append(
            {"model": experiment.name, **{f"test_{k}": v for k, v in metrics.items()}}
        )
    return pd.DataFrame(rows), predictions


def residual_summary(y_true, y_pred, bins: int = 5) -> pd.DataFrame:
    """Average residual within equally sized bands of the true value.

    The residual is ``y_true - y_pred``: positive means the model predicted too
    low. If the mean residual drifts steadily from negative to positive across
    the bands, the model is biased rather than merely imprecise — exactly what a
    straight line does when the real relationship bends.

    Args:
        y_true: Observed target values.
        y_pred: Predicted values.
        bins: Number of quantile bands.

    Returns:
        Count, mean and standard deviation of the residuals per band.
    """
    df = pd.DataFrame({"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)})
    df["residual"] = df["y_true"] - df["y_pred"]
    df["band"] = pd.qcut(df["y_true"], q=bins, duplicates="drop")
    return (
        df.groupby("band", observed=True)["residual"]
        .agg(["count", "mean", "std"])
        .rename(columns={"mean": "mean_residual", "std": "std_residual"})
    )


def improvement_over(metrics: pd.DataFrame, reference: str = "baseline_mean") -> pd.DataFrame:
    """Express each model's test error as a reduction relative to a reference.

    Args:
        metrics: Dataframe containing ``model``, ``test_mae`` and ``test_rmse``.
        reference: Model to compare against.

    Returns:
        ``metrics`` with two added percentage columns.
    """
    out = metrics.copy()
    base = out.loc[out["model"] == reference].iloc[0]
    for metric in ("mae", "rmse"):
        column = f"test_{metric}"
        out[f"{metric}_improvement_pct"] = (1 - out[column] / base[column]) * 100
    return out
