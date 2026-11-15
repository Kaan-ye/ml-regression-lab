"""Time features, fold-local scaling, and chronological model selection."""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin, clone
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class TimeFeatures(TransformerMixin, BaseEstimator):
    def __init__(self, degree=1, seasonal=False):
        self.degree = degree
        self.seasonal = seasonal

    def fit(self, X, y=None):
        self.n_features_in_ = 1
        return self

    def transform(self, X):
        t = np.asarray(X, dtype=float).reshape(-1) / 12
        columns = [t**power for power in range(1, self.degree+1)]
        if self.seasonal:
            columns += [np.sin(2*np.pi*t), np.cos(2*np.pi*t)]
        return np.column_stack(columns)

    def get_feature_names_out(self, input_features=None):
        names = [f"years^{p}" for p in range(1, self.degree+1)]
        return np.array(names + (["sin_annual", "cos_annual"] if self.seasonal else []))


def make_model(degree=1, seasonal=False, penalty=None, alpha=1.0):
    model = (Ridge(alpha=alpha) if penalty == "ridge" else
             Lasso(alpha=alpha, max_iter=100000, tol=1e-8) if penalty == "lasso" else LinearRegression())
    return Pipeline([("features", TimeFeatures(degree, seasonal)),
                     ("scaler", StandardScaler()), ("model", model)])


def candidates():
    result = {f"Polynomial d={d}": make_model(d) for d in (1,2,3,5,8)}
    for d in (1,2,3):
        result[f"Seasonal d={d}"] = make_model(d, True)
    for penalty in ("ridge", "lasso"):
        for alpha in (0.0001, 0.01, 1.0):
            result[f"{penalty.title()} seasonal d=3 a={alpha:g}"] = make_model(3, True, penalty, alpha)
    return result


def time_folds(n):
    """Four expanding folds, each with a 24-month validation horizon."""
    return list(TimeSeriesSplit(n_splits=4, test_size=24).split(np.arange(n)))


def metrics(y, prediction):
    return {"mae": mean_absolute_error(y, prediction),
            "rmse": np.sqrt(mean_squared_error(y, prediction)), "r2": r2_score(y, prediction)}


def compare_cv(train):
    X, y = train[["month_index"]], train.co2_ppm
    rows = []
    for name, estimator in candidates().items():
        for fold, (a, b) in enumerate(time_folds(len(train)), 1):
            fitted = clone(estimator).fit(X.iloc[a], y.iloc[a])
            scores = metrics(y.iloc[b], fitted.predict(X.iloc[b]))
            rows.append({"model": name, "fold": fold,
                         "train_end": str(train.date.iloc[a[-1]].date()),
                         "validation_start": str(train.date.iloc[b[0]].date()),
                         "validation_end": str(train.date.iloc[b[-1]].date()),
                         "train_rmse": metrics(y.iloc[a], fitted.predict(X.iloc[a]))["rmse"], **scores})
    folds = pd.DataFrame(rows)
    summary = folds.groupby("model", sort=False).agg(
        cv_rmse=("rmse", "mean"), cv_rmse_std=("rmse", "std"),
        cv_mae=("mae", "mean"), train_rmse=("train_rmse", "mean")).reset_index()
    return summary.sort_values("cv_rmse"), folds
