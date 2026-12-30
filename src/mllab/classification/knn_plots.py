"""Figures for the K-nearest neighbours study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap, to_rgb

from ..datasets.habitats import FEATURES, SPECIES, true_probabilities
from ..plots import AQUA, AXIS, BLUE, INK_SOFT, ORANGE

COLORS = dict(zip(SPECIES, (ORANGE, BLUE, AQUA), strict=True))
# Light tints of the species colours for the decision regions.
REGIONS = ListedColormap([tuple(0.7 + 0.3 * c for c in to_rgb(color)) for color in COLORS.values()])


def _climate_axes(ax, title: str) -> None:
    ax.set(xlabel="Temperature (°C)", ylabel="Rainfall (mm)", title=title)
    ax.grid(False)


def data(X: pd.DataFrame, y: pd.Series):
    """Scatter of the observations, coloured by species."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for name, color in COLORS.items():
        rows = X[y == name]
        ax.scatter(rows["temperature_c"], rows["rainfall_mm"], s=14, color=color, alpha=0.7,
                   linewidths=0, label=name)
    _climate_axes(ax, "Observed species by climate")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return fig


def regions(models: dict, X: pd.DataFrame, columns: int = 2):
    """Predicted species over the climate map; ``None`` draws the best possible rule."""
    temperature = np.linspace(X["temperature_c"].min(), X["temperature_c"].max(), 200)
    rainfall = np.linspace(X["rainfall_mm"].min(), X["rainfall_mm"].max(), 200)
    grid_t, grid_r = np.meshgrid(temperature, rainfall)
    grid = pd.DataFrame(np.column_stack([grid_t.ravel(), grid_r.ravel()]), columns=FEATURES)
    n_rows = int(np.ceil(len(models) / columns))
    fig, axes = plt.subplots(
        n_rows, columns, figsize=(5.2 * columns, 4 * n_rows), squeeze=False, sharex=True, sharey=True
    )
    for ax, (title, model) in zip(axes.ravel(), models.items(), strict=False):
        if model is None:
            index = true_probabilities(grid).argmax(axis=1)
        else:
            index = np.searchsorted(SPECIES, model.predict(grid).astype(str))
        ax.pcolormesh(grid_t, grid_r, index.reshape(grid_t.shape), cmap=REGIONS, vmin=0, vmax=2)
        _climate_axes(ax, title)
        ax.label_outer()
    handles = [plt.Rectangle((0, 0), 1, 1, color=REGIONS(i)) for i in range(len(SPECIES))]
    fig.tight_layout()
    fig.legend(handles, SPECIES, loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=len(SPECIES))
    return fig


def neighbours_curve(search):
    """Training and validation accuracy for every number of neighbours."""
    result = pd.DataFrame(search.cv_results_)
    k = result["param_model__n_neighbors"].astype(int)
    best = search.best_params_["model__n_neighbors"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(k, result["mean_train_score"], color=ORANGE, marker="o", ms=4, label="Training folds")
    ax.plot(k, result["mean_test_score"], color=BLUE, marker="o", ms=4, label="Validation folds")
    ax.axvline(best, color=AXIS, ls="--", lw=1.5)
    ax.annotate(f"selected: k = {best}", (best, 0.97), xytext=(6, 0), textcoords="offset points",
                color=INK_SOFT)
    ax.set(xscale="log", xlabel="Number of neighbours k (log scale)", ylabel="Accuracy",
           title="Small k memorises, large k blurs")
    ax.set_xticks([1, 5, 21, 101, 401], ["1", "5", "21", "101", "401"])
    ax.minorticks_off()
    ax.legend(loc="upper right")
    return fig


def irrelevant_features(results: pd.DataFrame):
    """Accuracy as columns of noise are added."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (name, rows), color in zip(results.groupby("model", sort=False), (BLUE, ORANGE), strict=True):
        ax.plot(rows["noise_features"], rows["accuracy"], color=color, marker="o", label=name)
    ax.set(xlabel="Irrelevant features added", ylabel="Cross-validated accuracy",
           title="Irrelevant features hide the real neighbours")
    ax.legend(loc="lower left")
    return fig
