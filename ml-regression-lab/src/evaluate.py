"""Regresyon metrikleri ve test seti değerlendirmesi."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    """MAE, RMSE (hedefin biriminde) ve R² (negatif olabilir)."""
    return {
        "mae": float(mean_absolute_error(y_true, y_pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "r2": float(r2_score(y_true, y_pred)),
    }


def evaluate_on_test(fitted: dict, experiments, X_test: pd.DataFrame, y_test: pd.Series):
    """Nihai değerlendirme: test seti yalnızca burada kullanılır.

    Returns:
        metrics DataFrame ve {model_adı: tahminler} sözlüğü
    """
    rows, predictions = [], {}
    for exp in experiments:
        y_pred = fitted[exp.name].predict(X_test[exp.features])
        predictions[exp.name] = y_pred
        rows.append({"model": exp.name, **{f"test_{k}": v for k, v in regression_metrics(y_test, y_pred).items()}})
    return pd.DataFrame(rows), predictions


def residual_summary(y_true, y_pred, bins: int = 5) -> pd.DataFrame:
    """Gerçek değer aralıklarına göre ortalama residual (gerçek - tahmin).

    Sistematik hatayı görmek için: residual'ın belirli aralıklarda sürekli
    pozitif/negatif olması modelin o bölgede yanlı olduğunu gösterir.
    """
    df = pd.DataFrame({"y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)})
    df["residual"] = df["y_true"] - df["y_pred"]
    df["y_true_bin"] = pd.qcut(df["y_true"], q=bins, duplicates="drop")
    return (
        df.groupby("y_true_bin", observed=True)["residual"]
        .agg(["count", "mean", "std"])
        .rename(columns={"mean": "mean_residual", "std": "std_residual"})
    )
