"""Figures for the tree ensemble studies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import pandas as pd

from ..plots import AQUA, AXIS, BLUE, ORANGE, SERIES


def forest_size(curve: pd.DataFrame, tree_accuracy: float, best_accuracy: float):
    """Test accuracy as trees are added to a forest."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(curve["trees"], curve["accuracy"], color=BLUE, label="Random forest")
    ax.axhline(tree_accuracy, color=ORANGE, ls="--", lw=1.5, label="Pruned single tree")
    ax.axhline(best_accuracy, color=AXIS, ls="--", lw=1.5, label="True probability")
    ax.set(xscale="log", xlabel="Number of trees (log scale)", ylabel="Test accuracy",
           title="More trees help, then level off")
    ax.legend(loc="lower right")
    return fig


def max_features(table: pd.DataFrame):
    """Tree correlation and out-of-bag accuracy by number of candidate features."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    panels = [("tree_correlation", "Correlation between trees", ORANGE),
              ("oob_accuracy", "Out-of-bag accuracy", BLUE)]
    for ax, (column, title, color) in zip(axes, panels, strict=True):
        ax.plot(table["max_features"], table[column], color=color, marker="o")
        ax.set(xlabel="Features tried at each split", title=title)
    fig.tight_layout()
    return fig


def boosting_rounds(curves: dict[str, pd.DataFrame], best_accuracy: float):
    """Training and test accuracy of AdaBoost after every round."""
    fig, axes = plt.subplots(1, len(curves), figsize=(5.4 * len(curves), 4.2), sharey=True)
    for ax, (title, curve) in zip(axes, curves.items(), strict=True):
        ax.plot(curve["trees"], curve["train"], color=ORANGE, label="Training")
        ax.plot(curve["trees"], curve["test"], color=BLUE, label="Test")
        ax.axhline(best_accuracy, color=AXIS, ls="--", lw=1.5, label="True probability (test)")
        ax.set(title=title, xlabel="Boosting round")
    axes[0].set_ylabel("Accuracy")
    axes[0].legend(loc="lower right")
    fig.tight_layout()
    return fig


def label_noise(table: pd.DataFrame):
    """Mean test ROC AUC by share of wrong training labels."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for (name, rows), color in zip(table.groupby("model", sort=False), SERIES, strict=False):
        scores = rows.groupby("flipped")["roc_auc"]
        ax.errorbar(scores.mean().index * 100, scores.mean(), yerr=scores.std(), color=color,
                    marker="o", capsize=3, label=name)
    ax.set(xlabel="Training labels flipped (%)", ylabel="Test ROC AUC",
           title="Wrong labels hurt every model")
    ax.legend(loc="lower left")
    return fig


def learning_rates(curves: pd.DataFrame, best_rmse: float):
    """Test RMSE after every tree for different learning rates."""
    fig, ax = plt.subplots(figsize=(8, 4.4))
    for (name, rows), color in zip(curves.groupby("model", sort=False), SERIES, strict=False):
        ax.plot(rows["trees"], rows["rmse"], color=color, label=name)
    ax.axhline(best_rmse, color=AXIS, ls="--", lw=1.5, label="True mean")
    ax.set(xlabel="Number of trees", ylabel="Test RMSE (rentals)", ylim=(0, None),
           title="The learning rate sets the size of each step")
    ax.legend(loc="upper right")
    return fig


def first_steps(hours, target, stages: dict[int, object]):
    """Prediction of a boosted model on one feature after a few trees."""
    fig, axes = plt.subplots(1, len(stages), figsize=(3.9 * len(stages), 3.8), sharey=True)
    for ax, (count, prediction) in zip(axes, stages.items(), strict=True):
        ax.scatter(hours, target, s=6, color=AXIS, alpha=0.5, linewidths=0)
        ax.step(range(24), prediction, where="mid", color=BLUE)
        ax.set(title=f"After {count} tree{'s' if count > 1 else ''}", xlabel="Hour of day")
    axes[0].set_ylabel("Rentals (dry working days)")
    fig.tight_layout()
    return fig


def hourly_profile(table: pd.DataFrame):
    """Predicted and true rentals by hour for working days and weekends."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    for ax, weekend, title in zip(axes, (0, 1), ("Working day", "Weekend"), strict=True):
        rows = table[table["weekend"] == weekend]
        ax.plot(rows["hour"], rows["true"], color=ORANGE, lw=1.8, label="True mean")
        ax.plot(rows["hour"], rows["predicted"], color=AQUA, marker="o", ms=4, label="Model")
        ax.set(title=f"{title}, 20 °C, dry", xlabel="Hour of day")
    axes[0].set_ylabel("Rentals")
    axes[0].legend(loc="upper left")
    fig.tight_layout()
    return fig
