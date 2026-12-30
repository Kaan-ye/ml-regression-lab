"""Figures for the decision tree study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier, plot_tree

from ..plots import AXIS, BLUE, INK_SOFT, ORANGE


def impurity():
    """Gini impurity and entropy of a two-class node."""
    p = np.linspace(0.001, 0.999, 200)
    entropy = -p * np.log2(p) - (1 - p) * np.log2(1 - p)
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.plot(p, 2 * p * (1 - p), color=BLUE, label="Gini impurity")
    ax.plot(p, entropy, color=ORANGE, label="Entropy (bits)")
    ax.set(xlabel="Share of defaults in the node", ylabel="Impurity", title="A mixed node is impure")
    ax.legend()
    return fig


def fitted_tree(model: DecisionTreeClassifier, features: list[str]):
    """The splits and leaves of a fitted tree."""
    fig, ax = plt.subplots(figsize=(12, 6))
    plot_tree(model, feature_names=features, class_names=["repaid", "defaulted"], filled=True,
              rounded=True, proportion=True, impurity=False, precision=2, fontsize=9, ax=ax)
    ax.set_title("Pruned tree: go left when the condition is true")
    return fig


def depth_curve(search):
    """Training and validation accuracy for every maximum depth."""
    result = pd.DataFrame(search.cv_results_)
    depth = result["param_max_depth"].astype(int)
    best = search.best_params_["max_depth"]
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.plot(depth, result["mean_train_score"], color=ORANGE, marker="o", ms=4, label="Training folds")
    ax.plot(depth, result["mean_test_score"], color=BLUE, marker="o", ms=4, label="Validation folds")
    ax.axvline(best, color=AXIS, ls="--", lw=1.5)
    ax.annotate(f"best depth: {best}", (best, 0.97), xytext=(6, 0), textcoords="offset points",
                color=INK_SOFT)
    ax.set(xlabel="Maximum depth", ylabel="Accuracy", title="A deep tree memorises the training data")
    ax.set_xticks([1, 5, 10, 15, 20])
    ax.legend(loc="center right")
    return fig


def importances(tables: dict[str, pd.DataFrame]):
    """Impurity and permutation importance for each tree."""
    fig, axes = plt.subplots(1, len(tables), figsize=(5.6 * len(tables), 4), sharey=True, squeeze=False)
    for ax, (title, table) in zip(axes[0], tables.items(), strict=True):
        position = np.arange(len(table))
        ax.barh(position + 0.2, table["impurity"], height=0.38, color=ORANGE, label="Impurity (training)")
        ax.barh(position - 0.2, table["permutation"], height=0.38, color=BLUE, label="Permutation (new data)")
        ax.set_yticks(position, table.index)
        ax.set(title=title, xlabel="Importance")
        ax.grid(axis="y", visible=False)
    axes[0, 0].invert_yaxis()
    axes[0, -1].legend(loc="lower right")
    fig.tight_layout()
    return fig
