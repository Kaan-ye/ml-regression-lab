"""Figures for the clustering studies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.cluster.hierarchy import dendrogram, set_link_color_palette

from ..plots import AQUA, AXIS, BLUE, INK, INK_SOFT, ORANGE, SERIES, YELLOW

NOISE = "#b9b8b0"
AXIS_NAMES = {
    "x_km": "East (km)", "y_km": "North (km)", "length_mm": "Length (mm)", "width_mm": "Width (mm)",
}


def _axis_name(column: str) -> str:
    """Readable axis label for a data column."""
    return AXIS_NAMES.get(column, column)


def _scatter(ax, X: np.ndarray, labels: np.ndarray, size: float = 9) -> None:
    """Colour the largest clusters; noise (-1) and small leftovers are grey."""
    values, counts = np.unique(labels[labels >= 0], return_counts=True)
    order = values[np.argsort(-counts)]
    ax.scatter(*X[~np.isin(labels, order[: len(SERIES)])].T, s=size, color=NOISE, linewidths=0)
    for label, color in zip(order, SERIES, strict=False):
        ax.scatter(*X[labels == label].T, s=size, color=color, linewidths=0, alpha=0.8)


def lloyd(Z: np.ndarray, history: list, names: tuple[str, str], show=(0, 1, 3, -1)):
    """The first rounds of K-Means on two features."""
    fig, axes = plt.subplots(1, len(show), figsize=(3.7 * len(show), 3.7), sharex=True, sharey=True)
    for ax, step in zip(axes, show, strict=True):
        centres, labels = history[step]
        for j, color in zip(range(len(centres)), SERIES, strict=False):
            ax.scatter(*Z[labels == j].T, s=6, color=color, alpha=0.5, linewidths=0)
        ax.scatter(*centres.T, s=130, color=INK, marker="X", edgecolors="white")
        ax.set(title=f"Round {step % len(history) + 1}", xlabel=names[0])
    axes[0].set_ylabel(names[1])
    fig.tight_layout()
    return fig


def choose_k(table: pd.DataFrame):
    """Elbow and silhouette curves."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(table["k"], table["inertia"], color=BLUE, marker="o")
    axes[0].set(title="Inertia: look for the bend", xlabel="Number of clusters k", ylim=(0, None))
    axes[1].plot(table["k"], table["silhouette"], color=ORANGE, marker="o")
    axes[1].set(title="Silhouette: higher is better", xlabel="Number of clusters k", ylim=(0, None))
    fig.tight_layout()
    return fig


def tree(merges: np.ndarray, cuts: dict[str, float]):
    """Dendrogram with horizontal cut lines."""
    fig, ax = plt.subplots(figsize=(11, 4.6))
    set_link_color_palette([BLUE, ORANGE, AQUA])
    dendrogram(merges, ax=ax, no_labels=True, color_threshold=max(cuts.values()),
               above_threshold_color=AXIS)
    set_link_color_palette(None)
    for name, height in cuts.items():
        ax.axhline(height, color=INK, ls="--", lw=1.2)
        ax.annotate(name, (ax.get_xlim()[1], height), xytext=(-4, 4), textcoords="offset points",
                    ha="right", color=INK_SOFT)
    ax.set(title="Every leaf starts alone and merges upwards", ylabel="Merge distance (Ward)", xlabel="Leaves")
    ax.grid(axis="x", visible=False)
    return fig


def linkages(table: pd.DataFrame):
    """Agreement with families and species for each linkage."""
    x = np.arange(len(table))
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for shift, column, color, label in (
        (-0.19, "ari_families", BLUE, "3 clusters vs. families"),
        (0.19, "ari_species", ORANGE, "7 clusters vs. species"),
    ):
        bars = ax.bar(x + shift, table[column], 0.36, color=color, label=label)
        ax.bar_label(bars, fmt="%.2f", fontsize=9, padding=2, color=INK_SOFT)
    ax.set_xticks(x, table["linkage"])
    ax.set(ylabel="Adjusted Rand index", ylim=(0, 1.3), title="The linkage rule changes the result")
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right", ncol=2)
    return fig


def neighbour_distances(distances: np.ndarray, eps: float):
    """Sorted neighbour distances with the chosen radius."""
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(distances, color=BLUE)
    ax.axhline(eps, color=ORANGE, ls="--", lw=1.5)
    ax.annotate(f"eps = {eps}", (0, eps), xytext=(4, 5), textcoords="offset points", color=INK_SOFT)
    ax.set(xlabel="Points, sorted", ylabel="Distance to the 8th closest point (km)",
           title="Dense points stay low, noise shoots up")
    return fig


def maps(X: pd.DataFrame, labels: dict[str, np.ndarray]):
    """The same points coloured by several clusterings."""
    fig, axes = plt.subplots(1, len(labels), figsize=(4.8 * len(labels), 4), sharex=True, sharey=True)
    for ax, (title, found) in zip(np.atleast_1d(axes), labels.items(), strict=True):
        _scatter(ax, X.to_numpy(), np.asarray(found))
        ax.set(title=title, xlabel=_axis_name(X.columns[0]))
        ax.set_aspect("equal")
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel(_axis_name(X.columns[1]))
    fig.tight_layout()
    return fig


def bic(table: pd.DataFrame):
    """BIC by number of components for each covariance shape."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    for name, color in zip(table.columns, (YELLOW, AQUA, ORANGE, BLUE), strict=True):
        ax.plot(table.index, table[name], color=color, marker="o", label=name)
    ax.set(xlabel="Number of components", ylabel="BIC (lower is better)", title="BIC picks shape and number together")
    ax.legend(title="Covariance")
    return fig


def mixture(X: pd.DataFrame, kmeans_labels: np.ndarray, model):
    """K-Means groups next to mixture components with their 2-sigma ellipses."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), sharex=True, sharey=True)
    _scatter(axes[0], X.to_numpy(), kmeans_labels)
    axes[0].set(title="K-Means", xlabel=_axis_name(X.columns[0]), ylabel=_axis_name(X.columns[1]))
    _scatter(axes[1], X.to_numpy(), model.predict(X))
    for mean, covariance in zip(model.means_, model.covariances_, strict=True):
        values, vectors = np.linalg.eigh(covariance)
        angle = np.degrees(np.arctan2(vectors[1, 1], vectors[0, 1]))
        axes[1].add_patch(Ellipse(mean, 4 * values[1] ** 0.5, 4 * values[0] ** 0.5, angle=angle,
                                  fill=False, edgecolor=INK, linewidth=1.5))
    axes[1].set(title="Gaussian mixture", xlabel=_axis_name(X.columns[0]))
    fig.tight_layout()
    return fig


def probabilities(estimated: np.ndarray, true: np.ndarray, name: str):
    """Estimated against true membership probability."""
    fig, ax = plt.subplots(figsize=(5, 4.8))
    ax.plot([0, 1], [0, 1], color=AXIS, lw=1.5)
    ax.scatter(true, estimated, s=9, color=BLUE, alpha=0.4, linewidths=0)
    ax.set(xlabel="True probability", ylabel="Estimated probability", title=f"Membership in type {name}")
    return fig
