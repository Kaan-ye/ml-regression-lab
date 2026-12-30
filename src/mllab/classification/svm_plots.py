"""Figures for the support vector machine study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.svm import SVC

from ..datasets.inspection import FEATURES, true_probability
from ..plots import BLUE, INK, ORANGE
from .svm import margin_width

NAMES = {0: "Rejected", 1: "Passed"}
COLORS = {0: ORANGE, 1: BLUE}
TINTS = ["#f9d3c4", "#c9ddf5"]


def _points(ax, X: np.ndarray, y, size: float = 12) -> None:
    for label, color in COLORS.items():
        rows = np.asarray(y) == label
        ax.scatter(X[rows, 0], X[rows, 1], s=size, color=color, alpha=0.75, linewidths=0)


def margins(X: np.ndarray, y: np.ndarray, c_values: tuple[float, ...]):
    """Border, margin lines and support vectors of linear SVMs with different C."""
    fig, axes = plt.subplots(1, len(c_values), figsize=(5.2 * len(c_values), 4.6), sharey=True)
    low, high = X.min(axis=0) - 0.5, X.max(axis=0) + 0.5
    grid_x, grid_y = np.meshgrid(np.linspace(low[0], high[0], 200), np.linspace(low[1], high[1], 200))
    for ax, c in zip(axes, c_values, strict=True):
        model = SVC(kernel="linear", C=c).fit(X, y)
        score = model.decision_function(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
        ax.contour(grid_x, grid_y, score.reshape(grid_x.shape), levels=[-1, 0, 1], colors=INK,
                   linestyles=["--", "-", "--"], linewidths=[1, 2, 1])
        _points(ax, X, y, size=30)
        support = model.support_vectors_
        ax.scatter(support[:, 0], support[:, 1], s=95, facecolors="none", edgecolors=INK, linewidths=1)
        ax.set_title(f"C = {c:g}: margin {margin_width(model):.2f}, {len(support)} support vectors")
        ax.set(xlabel="Feature 1")
        ax.grid(False)
    axes[0].set_ylabel("Feature 2")
    fig.tight_layout()
    return fig


def regions(models: dict, X: pd.DataFrame, y: pd.Series, columns: int = 2):
    """Predicted result over both measurements; ``None`` draws the best possible rule."""
    x_range = np.linspace(X[FEATURES[0]].min(), X[FEATURES[0]].max(), 200)
    y_range = np.linspace(X[FEATURES[1]].min(), X[FEATURES[1]].max(), 200)
    grid_x, grid_y = np.meshgrid(x_range, y_range)
    grid = pd.DataFrame(np.column_stack([grid_x.ravel(), grid_y.ravel()]), columns=FEATURES)
    n_rows = int(np.ceil(len(models) / columns))
    fig, axes = plt.subplots(
        n_rows, columns, figsize=(5.2 * columns, 4 * n_rows), squeeze=False, sharex=True, sharey=True
    )
    for ax, (title, model) in zip(axes.ravel(), models.items(), strict=False):
        label = true_probability(grid) >= 0.5 if model is None else model.predict(grid)
        ax.contourf(grid_x, grid_y, np.reshape(label, grid_x.shape).astype(float),
                    levels=[-0.5, 0.5, 1.5], colors=TINTS)
        _points(ax, X.to_numpy(), y, size=8)
        ax.set(title=title, xlabel="Length error (µm)", ylabel="Angle error (mrad)")
        ax.grid(False)
        ax.label_outer()
    handles = [plt.Line2D([], [], color=COLORS[i], marker="o", ls="") for i in (1, 0)]
    fig.tight_layout()
    fig.legend(handles, [NAMES[1], NAMES[0]], loc="upper center", bbox_to_anchor=(0.5, 0.0), ncol=2)
    return fig


def grid_heatmap(scores: pd.DataFrame):
    """Validation accuracy for every pair of C and gamma."""
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    image = ax.imshow(scores, cmap="Blues", aspect="auto", origin="lower")
    middle = (scores.to_numpy().min() + scores.to_numpy().max()) / 2
    for (row, column), value in np.ndenumerate(scores.to_numpy()):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if value > middle else INK)
    ax.set_xticks(range(scores.shape[1]), [f"{c:g}" for c in scores.columns])
    ax.set_yticks(range(scores.shape[0]), [f"{g:g}" for g in scores.index])
    ax.set(xlabel="C", ylabel="gamma", title="Cross-validated accuracy of the RBF kernel")
    ax.grid(False)
    fig.colorbar(image, ax=ax)
    return fig
