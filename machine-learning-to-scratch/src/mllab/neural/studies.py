"""Perceptron and multi-layer perceptron studies."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, Perceptron
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from ..config import RANDOM_STATE
from ..datasets import digits, fruits

#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0])


# Perceptron ------------------------------------------------------------------


def perceptron(seed: int = RANDOM_STATE, max_iter: int = 1_000) -> Pipeline:
    """Standardised features followed by a perceptron."""
    return make_pipeline(StandardScaler(), Perceptron(max_iter=max_iter, tol=None, random_state=seed))


def mistakes_per_epoch(X: pd.DataFrame, y: pd.Series, epochs: int = 30, seed: int = 0) -> np.ndarray:
    """Training rows on the wrong side after each pass over the data."""
    Z = StandardScaler().fit_transform(X)
    rng = np.random.default_rng(seed)
    model = Perceptron(shuffle=False)
    mistakes = []
    for _ in range(epochs):
        order = rng.permutation(len(Z))
        model.partial_fit(Z[order], np.asarray(y)[order], classes=[0, 1])
        mistakes.append(int((model.predict(Z) != np.asarray(y)).sum()))
    return np.array(mistakes)


def fruit_results(train: pd.DataFrame, test: pd.DataFrame, n_orders: int = 20) -> pd.DataFrame:
    """Accuracy on new fruits; the perceptron is repeated with different data orders."""
    X, y = train[fruits.FEATURES], train[fruits.TARGET]
    X_test, y_test = test[fruits.FEATURES], test[fruits.TARGET]
    scores = [perceptron(seed).fit(X, y).score(X_test, y_test) for seed in range(n_orders)]
    others = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "Linear SVM": make_pipeline(StandardScaler(), SVC(kernel="linear", C=100)),
    }
    rows = [
        {"model": "Perceptron (worst order)", "accuracy": min(scores)},
        {"model": "Perceptron (mean of 20 orders)", "accuracy": float(np.mean(scores))},
        {"model": "Perceptron (best order)", "accuracy": max(scores)},
    ]
    rows += [{"model": n, "accuracy": m.fit(X, y).score(X_test, y_test)} for n, m in others.items()]
    best = float(((fruits.line_score(X_test) > 0) == y_test).mean())
    return pd.DataFrame([*rows, {"model": "True line", "accuracy": best}])


def xor_models() -> dict[str, BaseEstimator]:
    """A perceptron and a small network, both fitted on the four XOR points."""
    network = MLPClassifier((4,), activation="tanh", solver="lbfgs", random_state=1, max_iter=1_000)
    return {
        "Perceptron": Perceptron(max_iter=1_000, tol=None).fit(XOR_X, XOR_Y),
        "Network with one hidden layer": network.fit(XOR_X, XOR_Y),
    }


# Multi-layer perceptron ------------------------------------------------------


def network(hidden: tuple[int, ...] = (256, 64), alpha: float = 1.0, **parameters) -> MLPClassifier:
    """Network with ReLU units, trained by Adam; ``alpha`` is the L2 penalty."""
    settings = {"max_iter": 500, "tol": 1e-3, "random_state": RANDOM_STATE} | parameters
    return MLPClassifier(hidden, alpha=alpha, **settings)


def tuned_network() -> GridSearchCV:
    """Layer sizes and penalty chosen by three-fold cross-validation."""
    grid = {"hidden_layer_sizes": [(32,), (256,), (256, 64)], "alpha": [0.01, 1.0]}
    return GridSearchCV(network(), grid, cv=3, n_jobs=-1)


def tuned_logistic() -> GridSearchCV:
    return GridSearchCV(
        LogisticRegression(max_iter=1_000), {"alpha": [1.0, 10.0, 100.0]}, cv=3, n_jobs=-1
    )


def digit_models() -> dict[str, BaseEstimator]:
    """Classifiers compared on the digit images."""
    return {
        "Logistic regression": tuned_logistic(),
        "Neural network (tuned)": tuned_network(),
        "RBF SVM": SVC(C=5),
        "KNN, k = 5": KNeighborsClassifier(5),
    }


def digit_results(fitted: dict[str, BaseEstimator], train: tuple, test: tuple) -> pd.DataFrame:
    """Training and test accuracy of the fitted models."""
    return pd.DataFrame(
        [
            {"model": name, "train_accuracy": model.score(*train), "test_accuracy": model.score(*test)}
            for name, model in fitted.items()
        ]
    )


def loss_curves(X: pd.DataFrame, y: pd.Series, rates=(0.0001, 0.001, 0.03)) -> dict[str, list[float]]:
    """Training loss per epoch for several step sizes."""
    curves = {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)  # slow runs stop unfinished on purpose
        for rate in rates:
            model = network((64,), learning_rate_init=rate, max_iter=60, n_iter_no_change=60)
            curves[f"learning rate {rate:g}"] = model.fit(X, y).loss_curve_
    return curves


def shift_table(shifts=(0, 1, 2), n_rows: int = 2_000) -> pd.DataFrame:
    """Test accuracy when digits may move by 0, 1 or 2 pixels."""
    rows = []
    for shift in shifts:
        X, y = digits.split_xy(digits.generate_data(n_rows, shift=shift))
        X_test, y_test = digits.split_xy(digits.generate_data(3_000, seed=TEST_SEED, shift=shift))
        for name, model in {
            "Logistic regression": LogisticRegression(alpha=10.0, max_iter=1_000),
            "Neural network": network(),
            "KNN": KNeighborsClassifier(5),
        }.items():
            rows.append({"shift": shift, "model": name, "accuracy": model.fit(X, y).score(X_test, y_test)})
    return pd.DataFrame(rows)
