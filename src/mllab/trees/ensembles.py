"""Random forest, AdaBoost and gradient boosting studies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from ..classification.metrics import classification_metrics
from ..config import N_SPLITS, RANDOM_STATE
from ..datasets import bikes, machines
from ..evaluation import regression_metrics

#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7
MAX_FEATURES = [1, 2, 3, 5, 7, 9]


# Random forest ---------------------------------------------------------------


def forest(n_trees: int = 300, **parameters) -> RandomForestClassifier:
    """Random forest that also scores itself on the rows each tree did not see."""
    return RandomForestClassifier(
        n_trees, oob_score=True, random_state=RANDOM_STATE, n_jobs=-1, **parameters
    )


def tree_correlation(model: RandomForestClassifier, X: pd.DataFrame) -> float:
    """Average correlation between the predictions of the individual trees."""
    votes = np.array([t.predict_proba(X.to_numpy())[:, 1] for t in model.estimators_[:60]])
    correlation = np.corrcoef(votes)
    return float(correlation[np.triu_indices_from(correlation, k=1)].mean())


def max_features_table(X: pd.DataFrame, y: pd.Series, X_new: pd.DataFrame) -> pd.DataFrame:
    """Out-of-bag accuracy and tree correlation for each number of candidate features."""
    rows = []
    for count in MAX_FEATURES:
        model = forest(max_features=count).fit(X, y)
        rows.append(
            {
                "max_features": count,
                "oob_accuracy": model.oob_score_,
                "tree_correlation": tree_correlation(model, X_new),
            }
        )
    return pd.DataFrame(rows)


def forest_size_curve(
    X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, y_test: pd.Series,
    max_features: int, n_trees: int = 300,
) -> pd.DataFrame:
    """Test accuracy when only the first trees of a forest vote."""
    model = forest(n_trees, max_features=max_features).fit(X, y)
    votes = np.array([t.predict_proba(X_test.to_numpy())[:, 1] for t in model.estimators_])
    average = votes.cumsum(axis=0) / np.arange(1, n_trees + 1)[:, None]
    accuracy = ((average > 0.5) == y_test.to_numpy()).mean(axis=1)
    return pd.DataFrame({"trees": np.arange(1, n_trees + 1), "accuracy": accuracy})


# AdaBoost --------------------------------------------------------------------


def adaboost(depth: int = 1, n_trees: int = 200, learning_rate: float = 0.5) -> AdaBoostClassifier:
    """AdaBoost with trees of a fixed depth."""
    return AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=depth, random_state=RANDOM_STATE),
        n_estimators=n_trees, learning_rate=learning_rate, random_state=RANDOM_STATE,
    )


def tuned_adaboost(depth: int) -> GridSearchCV:
    """AdaBoost whose learning rate and size are chosen by cross-validated ROC AUC."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    grid = {"learning_rate": [0.1, 0.3, 1.0], "n_estimators": [50, 200]}
    return GridSearchCV(adaboost(depth), grid, scoring="roc_auc", cv=cv, n_jobs=-1)


def staged_accuracy(
    model: AdaBoostClassifier, X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Training and test accuracy after every boosting round."""
    model = clone(model).fit(X.to_numpy(), y)
    return pd.DataFrame(
        {
            "trees": np.arange(1, len(model.estimators_) + 1),
            "train": list(model.staged_score(X.to_numpy(), y)),
            "test": list(model.staged_score(X_test.to_numpy(), y_test)),
        }
    )


def label_noise_table(
    X: pd.DataFrame, y: pd.Series, X_test: pd.DataFrame, y_test: pd.Series,
    models: dict[str, BaseEstimator], shares=(0.0, 0.1, 0.2, 0.3), n_repeats: int = 5,
) -> pd.DataFrame:
    """Test ROC AUC after flipping a share of the training labels."""
    rows = []
    for share in shares:
        for repeat in range(n_repeats):
            flip = np.random.default_rng(repeat).random(len(y)) < share
            noisy = np.where(flip, 1 - y, y)
            for name, model in models.items():
                probability = clone(model).fit(X, noisy).predict_proba(X_test)[:, 1]
                rows.append(
                    {"flipped": share, "repeat": repeat, "model": name,
                     "roc_auc": classification_metrics(y_test, probability)["roc_auc"]}
                )
    return pd.DataFrame(rows)


def machine_models(max_features: int) -> dict[str, BaseEstimator]:
    """Classifiers compared on the machine data."""
    return {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Single tree (pruned)": GridSearchCV(
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"ccp_alpha": np.geomspace(0.0005, 0.03, 12)}, scoring="roc_auc", cv=N_SPLITS,
        ),
        "Random forest": forest(max_features=max_features),
        "AdaBoost, depth 1": tuned_adaboost(1),
        "AdaBoost, depth 2": tuned_adaboost(2),
    }


def score_classifiers(
    fitted: dict[str, BaseEstimator], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Test metrics, with the generator's probabilities as the best possible result."""
    probabilities = {name: m.predict_proba(X_test)[:, 1] for name, m in fitted.items()}
    probabilities["True probability"] = machines.true_probability(X_test)
    table = pd.DataFrame(
        [{"model": n, **classification_metrics(y_test, p)} for n, p in probabilities.items()]
    )
    return table[["model", "accuracy", "recall", "roc_auc", "log_loss"]]


# Gradient boosting -----------------------------------------------------------


def boosting(**parameters) -> GradientBoostingRegressor:
    """Gradient boosting for squared error, fitting each tree on 70% of the rows."""
    settings = {"n_estimators": 400, "learning_rate": 0.1, "max_depth": 3, "subsample": 0.7}
    return GradientBoostingRegressor(random_state=RANDOM_STATE, **(settings | parameters))


def tuned_boosting() -> GridSearchCV:
    """Tree depth by cross-validation; the number of trees by early stopping."""
    model = boosting(
        n_estimators=1_000, learning_rate=0.05, n_iter_no_change=20, validation_fraction=0.15
    )
    return GridSearchCV(
        model, {"max_depth": [1, 2, 3, 4, 5]}, scoring="neg_root_mean_squared_error",
        cv=N_SPLITS, n_jobs=-1,
    )


def staged_rmse(
    models: dict[str, GradientBoostingRegressor], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Test RMSE after every tree for several fitted models."""
    return pd.concat(
        [
            pd.DataFrame(
                {
                    "model": name,
                    "trees": np.arange(1, model.n_estimators_ + 1),
                    "rmse": [mean_squared_error(y_test, p) ** 0.5 for p in model.staged_predict(X_test)],
                }
            )
            for name, model in models.items()
        ],
        ignore_index=True,
    )


def bike_models() -> dict[str, BaseEstimator]:
    """Regressors compared on the bike data."""
    return {
        "Baseline (mean)": DummyRegressor(),
        "Linear regression": LinearRegression(),
        "Single tree (tuned)": GridSearchCV(
            DecisionTreeRegressor(random_state=RANDOM_STATE),
            {"min_samples_leaf": [2, 5, 10, 20, 40]}, cv=N_SPLITS,
            scoring="neg_root_mean_squared_error",
        ),
        "Random forest": RandomForestRegressor(300, random_state=RANDOM_STATE, n_jobs=-1),
        "Gradient boosting": tuned_boosting(),
    }


def score_regressors(
    fitted: dict[str, BaseEstimator], X_test: pd.DataFrame, y_test: pd.Series
) -> pd.DataFrame:
    """Test metrics, with the generator's mean as the best possible result."""
    predictions = {name: model.predict(X_test) for name, model in fitted.items()}
    predictions["True mean"] = bikes.true_mean(X_test)
    return pd.DataFrame(
        [{"model": n, **regression_metrics(y_test, p)} for n, p in predictions.items()]
    )


def first_steps(
    X: pd.DataFrame, y: pd.Series, counts: tuple[int, ...] = (1, 3, 10, 100)
) -> tuple[pd.Series, pd.Series, dict[int, np.ndarray]]:
    """Boost small trees on the hour alone and return the prediction after a few steps."""
    rows = (X["weekend"] == 0) & (X["rain_mm"] == 0)
    hour, target = X.loc[rows, ["hour"]], y[rows]
    model = boosting(max_depth=2, learning_rate=0.3, n_estimators=max(counts)).fit(hour, target)
    stages = list(model.staged_predict(pd.DataFrame({"hour": np.arange(24)})))
    return hour["hour"], target, {count: stages[count - 1] for count in counts}


def hourly_profile(model: BaseEstimator) -> pd.DataFrame:
    """Predicted and true rentals by hour on a dry, mild day."""
    frames = []
    for weekend in (0, 1):
        X = pd.DataFrame(
            {"hour": np.arange(24), "weekend": weekend, "temperature_c": 20.0, "rain_mm": 0.0,
             "wind_kmh": 15.0}
        )
        frames.append(X.assign(predicted=model.predict(X), true=bikes.true_mean(X)))
    return pd.concat(frames, ignore_index=True)
