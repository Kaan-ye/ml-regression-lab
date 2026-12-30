"""Data behind the sliders. Everything is computed by the study code, nothing in the browser."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Perceptron
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import StandardScaler

from ..classification.knn import NEIGHBOURS, knn
from ..classification.logistic import build_model
from ..classification.metrics import average_cost
from ..clustering.studies import dbscan, lloyd_steps
from ..config import RANDOM_STATE, REPORTS_DIR
from ..datasets import bikes, churn, co2, fruits, groups, habitats, housing
from ..regression.gradient_descent import LinearRegressionGD, StandardScalerNP, closed_form_ols
from ..regression.polynomial import make_model, metrics
from ..trees.ensembles import boosting


def _digits(values) -> str:
    return "".join(str(int(v)) for v in values)


def knn_demo(columns: int = 72, rows: int = 48) -> dict:
    """Predicted species on a grid of climates for every number of neighbours."""
    X, y = habitats.split_xy(habitats.load_data())
    x_range, y_range = (-2.0, 40.0), (0.0, 2_100.0)
    t = x_range[0] + (np.arange(columns) + 0.5) * (x_range[1] - x_range[0]) / columns
    r = y_range[0] + (np.arange(rows) + 0.5) * (y_range[1] - y_range[0]) / rows
    grid_t, grid_r = np.meshgrid(t, r)
    grid = pd.DataFrame({"temperature_c": grid_t.ravel(), "rainfall_mm": grid_r.ravel()})[habitats.FEATURES]
    curve = pd.read_csv(REPORTS_DIR / "knn" / "neighbours.csv").set_index("k")
    steps = [
        {"k": k, "train": float(curve.loc[k, "train"]), "validation": float(curve.loc[k, "validation"]),
         "map": _digits(np.searchsorted(habitats.SPECIES, knn(k).fit(X, y).predict(grid).astype(str)))}
        for k in NEIGHBOURS
    ]
    return {
        "x": x_range, "y": y_range, "columns": columns, "rows": rows, "names": habitats.SPECIES, "steps": steps,
        "best": _digits(habitats.true_probabilities(grid).argmax(axis=1)),
        "points": X.to_numpy().round(1).tolist(), "labels": _digits(np.searchsorted(habitats.SPECIES, y.astype(str))),
    }


def threshold_demo() -> dict:
    """Confusion counts and cost on the churn test set for every threshold."""
    X_train, X_test, y_train, y_test = churn.split_data(churn.load_data())
    probability = build_model().fit(X_train, y_train).predict_proba(X_test)[:, 1]
    left = np.asarray(y_test) == 1
    steps = []
    for threshold in np.linspace(0.01, 0.99, 99).round(2):
        flagged = probability >= threshold
        steps.append({
            "t": float(threshold), "tp": int((flagged & left).sum()), "fp": int((flagged & ~left).sum()),
            "fn": int((~flagged & left).sum()), "tn": int((~flagged & ~left).sum()),
            "cost": round(float(average_cost(y_test, probability, threshold)), 4),
        })
    return {"steps": steps}


def dbscan_demo() -> dict:
    """Cluster labels for a range of radii; clusters are numbered by size."""
    df = groups.load_data("deliveries")
    X = df[groups.DELIVERY_FEATURES]
    steps = []
    for eps in np.arange(0.10, 1.51, 0.05).round(2):
        labels = dbscan(float(eps)).fit_predict(X)
        values, counts = np.unique(labels[labels >= 0], return_counts=True)
        rank = {v: min(i, 4) for i, v in enumerate(values[np.argsort(-counts, kind="stable")])}
        steps.append({
            "eps": float(eps), "clusters": len(values), "noise": round(float((labels == -1).mean()), 4),
            "ari": round(float(adjusted_rand_score(df[groups.GROUP], labels)), 4),
            "labels": "".join("." if v < 0 else str(rank[v]) for v in labels),
        })
    return {"points": X.to_numpy().round(2).tolist(), "steps": steps}


def boosting_demo(trees: int = 100) -> dict:
    """Prediction by hour after every tree, for dry working days."""
    X, y = bikes.split_xy(bikes.load_data())
    rows = (X["weekend"] == 0) & (X["rain_mm"] == 0)
    hour, target = X.loc[rows, ["hour"]], y[rows]
    model = boosting(max_depth=2, learning_rate=0.3, n_estimators=trees).fit(hour, target)
    hours = pd.DataFrame({"hour": np.arange(24)})
    start = np.full(24, float(target.mean()))
    stages = [start, *model.staged_predict(hours)]
    fits = [np.full(len(hour), float(target.mean())), *model.staged_predict(hour)]
    return {
        "points": [[int(h), int(v)] for h, v in zip(hour["hour"], target, strict=True)],
        "steps": [{"trees": i, "line": np.round(s, 1).tolist(),
                   "rmse": round(float(np.sqrt(np.mean((target - f) ** 2))), 2)}
                  for i, (s, f) in enumerate(zip(stages, fits, strict=True))],
    }


def poly_demo() -> dict:
    """Fit on 2000 to 2019 and forecast to 2024 for degrees 1 to 8, with and without a season."""
    df = co2.load_data()
    train, test = co2.split_data(df)
    steps = {}
    for seasonal in (False, True):
        for degree in range(1, 9):
            model = make_model(degree, seasonal).fit(train[["month_index"]], train.co2_ppm)
            line = model.predict(df[["month_index"]])
            steps[f"{degree}{'s' if seasonal else ''}"] = {
                "line": np.round(line, 1).tolist(),
                "train": round(float(metrics(train.co2_ppm, line[: len(train)])["rmse"]), 2),
                "test": round(float(metrics(test.co2_ppm, line[len(train):])["rmse"]), 2),
            }
    return {"actual": df.co2_ppm.round(1).tolist(), "split": len(train), "steps": steps}


def descent_demo(updates: int = 40, learning_rate: float = 0.05) -> dict:
    """Line and loss after every update of my own gradient descent, on income alone."""
    X_train, _, y_train, _ = housing.split_data(housing.load_data())
    income, value = X_train[[housing.SIMPLE_FEATURE]].to_numpy(), y_train.to_numpy()
    scaler = StandardScalerNP().fit(income)
    Z = scaler.transform(income)

    def raw(slope: float, intercept: float) -> list[float]:
        """Slope and intercept in original units."""
        slope = slope / scaler.scale_[0]
        return [round(float(slope), 4), round(float(intercept - slope * scaler.mean_[0]), 4)]

    steps = []
    for count in range(updates + 1):
        model = LinearRegressionGD(learning_rate=learning_rate, n_iters=count).fit(Z, value)
        loss = float(np.mean((model.predict(Z) - value) ** 2))
        steps.append({"line": raw(model.coef_[0], model.intercept_), "loss": round(loss, 4)})
    exact, intercept = closed_form_ols(Z, value)
    sample = np.random.default_rng(RANDOM_STATE).choice(len(value), 700, replace=False)
    return {"points": np.column_stack([income[sample, 0], value[sample]]).round(2).tolist(), "steps": steps,
            "exact": raw(exact[0], intercept)}


def kmeans_demo(rounds: int = 12) -> dict:
    """Centres and assignments of the rounds shown in the K-Means figure, in original units."""
    X = groups.load_data("customers")[["visits_per_month", "discount_share"]]
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    steps = [
        {"centres": scaler.inverse_transform(centres).round(3).tolist(), "labels": _digits(labels),
         "inertia": round(float(((Z - centres[labels]) ** 2).sum()), 1)}
        for centres, labels in lloyd_steps(Z, 3, rounds, seed=1)
    ]
    return {"points": X.to_numpy().round(3).tolist(), "steps": steps}


def perceptron_demo(epochs: int = 5, seed: int = 0) -> dict:
    """Border after every single correction, with the row order used in the report."""
    df = fruits.load_data()
    X, y = df[fruits.FEATURES].to_numpy(), df[fruits.TARGET].to_numpy()
    scaler = StandardScaler().fit(X)
    Z = scaler.transform(X)
    rng, model = np.random.default_rng(seed), Perceptron(shuffle=False)
    steps, last = [], np.zeros(3)
    for epoch in range(1, epochs + 1):
        for row in rng.permutation(len(Z)):
            model.partial_fit(Z[[row]], y[[row]], classes=[0, 1])
            weights = np.append(model.coef_[0], model.intercept_)
            if np.array_equal(weights, last):
                continue
            last = weights
            slope = weights[:2] / scaler.scale_
            border = [*slope, weights[2] - slope @ scaler.mean_]
            wrong = model.predict(Z) != y
            steps.append({"pass": epoch, "row": int(row), "border": [float(f"{v:.6g}") for v in border],
                          "wrong": int(wrong.sum())})
    return {"points": X.tolist(), "labels": _digits(y), "steps": steps}


DEMOS = {"knn": knn_demo, "threshold": threshold_demo, "dbscan": dbscan_demo, "boosting": boosting_demo, "poly": poly_demo,
         "descent": descent_demo, "kmeans": kmeans_demo, "perceptron": perceptron_demo}
