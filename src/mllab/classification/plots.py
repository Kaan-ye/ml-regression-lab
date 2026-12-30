"""Figures shared by the classification studies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.metrics import confusion_matrix, precision_recall_curve, roc_curve

from ..plots import AXIS, BLUE, INK, INK_SOFT, ORANGE
from .metrics import average_cost


def sigmoid():
    """The logistic function that turns log-odds into a probability."""
    z = np.linspace(-6, 6, 200)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(z, 1 / (1 + np.exp(-z)), color=BLUE)
    ax.axhline(0.5, color=AXIS, ls="--", lw=1.2)
    ax.axvline(0, color=AXIS, ls="--", lw=1.2)
    ax.set(xlabel="Log-odds z = w·x + b", ylabel="Probability", title="The logistic (sigmoid) function")
    return fig


def confusion(y_true, probability, thresholds: list[float], names=("Stayed", "Churned")):
    """Confusion matrices of the same probabilities at different thresholds."""
    fig, axes = plt.subplots(1, len(thresholds), figsize=(4.6 * len(thresholds), 4), squeeze=False)
    for ax, threshold in zip(axes[0], thresholds, strict=True):
        matrix = confusion_matrix(y_true, np.asarray(probability) >= threshold)
        ax.imshow(matrix, cmap="Blues", vmin=0, vmax=matrix.sum())
        for (row, column), count in np.ndenumerate(matrix):
            color = "white" if count > matrix.sum() * 0.55 else INK
            ax.text(column, row, f"{count:,}", ha="center", va="center", fontsize=14, color=color)
        ax.set_xticks([0, 1], names)
        ax.set_yticks([0, 1], names)
        ax.set(xlabel="Predicted", ylabel="Actual", title=f"Threshold {threshold:.2f}")
        ax.grid(False)
    fig.tight_layout()
    return fig


def ranking_curves(y_true, probabilities: dict[str, np.ndarray]):
    """ROC and precision-recall curves for up to two sets of probabilities."""
    styles = [{"color": BLUE, "lw": 2.4}, {"color": ORANGE, "lw": 1.6, "ls": "--"}]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6))
    for (name, probability), style in zip(probabilities.items(), styles, strict=False):
        false_rate, true_rate, _ = roc_curve(y_true, probability)
        precision, recall, _ = precision_recall_curve(y_true, probability)
        axes[0].plot(false_rate, true_rate, label=name, **style)
        axes[1].plot(recall, precision, label=name, **style)
    axes[0].plot([0, 1], [0, 1], color=AXIS, lw=1.5, label="Random guess")
    axes[1].axhline(np.mean(y_true), color=AXIS, lw=1.5, label="Random guess")
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curve")
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curve", ylim=(0, 1.03))
    axes[0].legend(loc="lower right")
    axes[1].legend(loc="upper right")
    fig.tight_layout()
    return fig


def calibration(y_true, probability, bins: int = 8):
    """Predicted probability against the observed share of positives."""
    observed, predicted = calibration_curve(y_true, probability, n_bins=bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5.2, 5))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1.5, label="Perfect calibration")
    ax.plot(predicted, observed, color=BLUE, marker="o", label="Model")
    ax.set(xlabel="Mean predicted probability", ylabel="Observed share", title="Calibration")
    ax.legend(loc="upper left")
    return fig


def threshold_costs(y_true, probability, chosen: float):
    """Average cost over all thresholds, marking 0.5 and the chosen one."""
    grid = np.linspace(0.01, 0.99, 99)
    costs = [average_cost(y_true, probability, t) for t in grid]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(grid, costs, color=BLUE)
    ax.margins(y=0.14)
    for threshold, label in [(chosen, f"lowest cost: {chosen:.2f}"), (0.5, "default: 0.50")]:
        cost = average_cost(y_true, probability, threshold)
        ax.scatter([threshold], [cost], color=ORANGE, zorder=3)
        ax.annotate(label, (threshold, cost), xytext=(8, -14), textcoords="offset points", color=INK_SOFT)
    ax.set(xlabel="Threshold", ylabel="Average cost per customer", title="The threshold is a business decision")
    return fig
