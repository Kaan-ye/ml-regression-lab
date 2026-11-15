"""Model tanımları, cross-validation ve eğitim.

Öğrenilen tüm dönüşümler (ör. StandardScaler) Pipeline içinde tutulur;
böylece cross-validation sırasında yalnızca ilgili eğitim katmanına fit edilir
ve data leakage oluşmaz.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from .data import RANDOM_STATE

SIMPLE_FEATURE = "MedInc"


@dataclass
class Experiment:
    name: str
    estimator: BaseEstimator
    features: list[str] = field(default_factory=list)


def build_experiments(all_features: list[str]) -> list[Experiment]:
    """Baseline, basit regresyon ve çoklu regresyon deneyleri."""
    return [
        Experiment(
            name="baseline_mean",
            estimator=DummyRegressor(strategy="mean"),
            features=list(all_features),
        ),
        Experiment(
            name="simple_linear_MedInc",
            estimator=Pipeline([("model", LinearRegression())]),
            features=[SIMPLE_FEATURE],
        ),
        Experiment(
            name="multiple_linear",
            # Scaling OLS için zorunlu değil; katsayıları karşılaştırılabilir kılmak için kullanılır.
            estimator=Pipeline([("scaler", StandardScaler()), ("model", LinearRegression())]),
            features=list(all_features),
        ),
    ]


def cross_validate_experiments(
    experiments: list[Experiment],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    n_splits: int = 5,
) -> pd.DataFrame:
    """Yalnızca eğitim verisi üzerinde K-fold CV. Test seti burada kullanılmaz."""
    cv = KFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }
    rows = []
    for exp in experiments:
        scores = cross_validate(
            clone(exp.estimator), X_train[exp.features], y_train, cv=cv, scoring=scoring
        )
        rows.append(
            {
                "model": exp.name,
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
    """Her deneyi tüm eğitim verisine fit eder."""
    fitted = {}
    for exp in experiments:
        est = clone(exp.estimator)
        est.fit(X_train[exp.features], y_train)
        fitted[exp.name] = est
    return fitted


def coefficient_table(pipeline: Pipeline, features: list[str]) -> pd.DataFrame:
    """Lineer modelin katsayılarını döndürür.

    Not: Katsayı büyüklüğü tek başına 'en önemli değişken' anlamına gelmez;
    değişkenler arası korelasyon katsayıları etkiler. İlişki nedensellik değildir.
    """
    model = pipeline.named_steps["model"]
    table = pd.DataFrame({"feature": features, "coefficient": model.coef_})
    table["abs_coefficient"] = table["coefficient"].abs()
    table = table.sort_values("abs_coefficient", ascending=False).reset_index(drop=True)
    table.attrs["intercept"] = float(np.ravel(model.intercept_)[0])
    return table
