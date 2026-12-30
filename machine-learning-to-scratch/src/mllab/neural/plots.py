"""Figures for the neural network studies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

from ..datasets.digits import SIZE
from ..plots import AQUA, AXIS, BLUE, INK, ORANGE

TINTS = ["#f9d3c4", "#c9ddf5"]


def borders(X: pd.DataFrame, y: pd.Series, models: list):
    """Several fitted linear borders over the same fruits."""
    fig, ax = plt.subplots(figsize=(7.5, 5))
    for label, color, name in ((1, BLUE, "Apple"), (0, ORANGE, "Pear")):
        rows = X[y == label]
        ax.scatter(rows.iloc[:, 0], rows.iloc[:, 1], s=22, color=color, linewidths=0, label=name)
    x_range = np.array([X.iloc[:, 0].min(), X.iloc[:, 0].max()])
    for i, model in enumerate(models):
        scaler, linear = model[0], model[-1]
        w = linear.coef_[0] / scaler.scale_
        b = linear.intercept_[0] - (w * scaler.mean_).sum()
        ax.plot(x_range, -(w[0] * x_range + b) / w[1], color=INK, lw=1, alpha=0.6,
                label="Perceptron borders" if i == 0 else None)
    ax.set(xlabel="Weight (g)", ylabel="Redness", title="Same data, different order, different border",
           ylim=(X.iloc[:, 1].min() - 0.02, X.iloc[:, 1].max() + 0.02))
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return fig


def mistakes(curves: dict[str, np.ndarray]):
    """Wrong training rows after each epoch."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for (name, values), color in zip(curves.items(), (BLUE, ORANGE), strict=True):
        ax.plot(np.arange(1, len(values) + 1), values, color=color, marker="o", ms=4, label=name)
    ax.set(xlabel="Epoch", ylabel="Rows on the wrong side",
           title="Separable data ends at zero, other data never settles",
           ylim=(None, 1.25 * max(map(max, curves.values()))))
    ax.legend(loc="upper right", ncol=2)
    return fig


def xor(models: dict, X: np.ndarray, y: np.ndarray):
    """Predicted regions of each model on the four XOR points."""
    grid_x, grid_y = np.meshgrid(np.linspace(-0.4, 1.4, 200), np.linspace(-0.4, 1.4, 200))
    points = np.column_stack([grid_x.ravel(), grid_y.ravel()])
    fig, axes = plt.subplots(1, len(models), figsize=(4.8 * len(models), 4.2), sharey=True)
    for ax, (name, model) in zip(axes, models.items(), strict=True):
        label = model.predict(points).reshape(grid_x.shape).astype(float)
        ax.contourf(grid_x, grid_y, label, levels=[-0.5, 0.5, 1.5], colors=TINTS)
        ax.scatter(*X.T, s=130, c=[BLUE if v else ORANGE for v in y], edgecolors="white")
        ax.set(title=f"{name}: {int((model.predict(X) == y).sum())} of 4 correct", xlabel="Input 1")
        ax.grid(False)
    axes[0].set_ylabel("Input 2")
    fig.tight_layout()
    return fig


def images(X: pd.DataFrame, y: pd.Series, per_digit: int = 6):
    """A few examples of every digit."""
    fig, axes = plt.subplots(per_digit, 10, figsize=(10, per_digit))
    for digit in range(10):
        examples = X[y == digit].head(per_digit).to_numpy()
        for row in range(per_digit):
            axes[row, digit].imshow(examples[row].reshape(SIZE, SIZE), cmap="gray", vmin=0, vmax=1)
            axes[row, digit].axis("off")
    fig.tight_layout(pad=0.3)
    return fig


def losses(curves: dict[str, list[float]]):
    """Training loss per epoch for several learning rates."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (name, values), color in zip(curves.items(), (ORANGE, BLUE, AQUA), strict=True):
        ax.plot(range(1, len(values) + 1), values, color=color, label=name)
    ax.set(xlabel="Epoch", ylabel="Training loss (with penalty)", title="The learning rate decides how training goes")
    ax.legend()
    return fig


def shifts(table: pd.DataFrame):
    """Accuracy when digits are allowed to move."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (name, rows), color in zip(table.groupby("model", sort=False), (ORANGE, BLUE, AQUA), strict=True):
        ax.plot(rows["shift"], rows["accuracy"], color=color, marker="o", label=name)
    ax.axhline(0.1, color=AXIS, ls="--", lw=1.5, label="Guessing")
    ax.set_xticks([0, 1, 2])
    ax.set(xlabel="Largest movement of the digit (pixels)", ylabel="Test accuracy", ylim=(0, 1.03),
           title="One weight per pixel fails when the digit moves")
    ax.legend(loc="lower left")
    return fig


def confusion(y_true, y_pred):
    """Confusion matrix of the ten digits, with the diagonal left out of the colours."""
    matrix = confusion_matrix(y_true, y_pred)
    errors = matrix - np.diag(np.diag(matrix))
    fig, ax = plt.subplots(figsize=(6, 5.4))
    ax.imshow(errors, cmap="Blues")
    for (row, column), count in np.ndenumerate(matrix):
        if count:
            ax.text(column, row, count, ha="center", va="center", fontsize=8,
                    color="white" if errors[row, column] > errors.max() * 0.6 else INK)
    ax.set_xticks(range(10))
    ax.set_yticks(range(10))
    ax.set(xlabel="Predicted digit", ylabel="True digit", title="Confusion matrix (colour shows errors)")
    ax.grid(False)
    return fig
