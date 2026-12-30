"""Figures for the dimensionality reduction studies."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from ..plots import AXIS, BLUE, INK, ORANGE, SERIES

# Eight distinguishable colours for the sound sources.
EIGHT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#8a5cc2", "#d14a8b", "#6b6a64", "#17a2b8"]


def variance(table: pd.DataFrame):
    """Scree plot with shuffled data as the reference, and the cumulative share."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    axes[0].plot(table["component"], table["explained"], color=BLUE, marker="o", label="Test scores")
    axes[0].plot(table["component"], table["shuffled"], color=ORANGE, ls="--", label="Shuffled columns")
    axes[0].set(title="Three components stand out", xlabel="Component", ylabel="Share of variance")
    axes[0].legend()
    axes[1].bar(table["component"], table["cumulative"], color=BLUE)
    axes[1].set(title="Cumulative share of variance", xlabel="Number of components", ylim=(0, 1.02))
    axes[1].grid(axis="x", visible=False)
    fig.tight_layout()
    return fig


def loadings(table: pd.DataFrame):
    """Heatmap of the correlations between columns and components."""
    fig, ax = plt.subplots(figsize=(6, 5.6))
    image = ax.imshow(table, cmap="RdBu_r", vmin=-1, vmax=1, aspect="auto")
    for (row, column), value in np.ndenumerate(table.to_numpy()):
        ax.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=9,
                color="white" if abs(value) > 0.65 else INK)
    ax.set_xticks(range(table.shape[1]), table.columns)
    ax.set_yticks(range(table.shape[0]), table.index)
    ax.set_title("Loadings: which tests move together")
    ax.grid(False)
    fig.colorbar(image, ax=ax, label="Correlation")
    return fig


def embeddings(maps: dict[str, np.ndarray], labels, columns: int = 2, axis_names=("Axis 1", "Axis 2"), size=9):
    """Two-dimensional maps coloured by group; ``labels=None`` uses one colour."""
    n_rows = int(np.ceil(len(maps) / columns))
    fig, axes = plt.subplots(n_rows, columns, figsize=(5 * columns, 4.2 * n_rows), squeeze=False)
    names = [None] if labels is None else sorted(set(labels))
    palette = SERIES if len(names) <= len(SERIES) else EIGHT
    for ax, (title, points) in zip(axes.ravel(), maps.items(), strict=False):
        for name, color in zip(names, palette, strict=False):
            rows = slice(None) if name is None else np.asarray(labels) == name
            ax.scatter(*points[rows].T, s=size, color=color, alpha=0.7, linewidths=0, label=name)
        ax.set(title=title, xlabel=axis_names[0], ylabel=axis_names[1])
        ax.grid(False)
    fig.tight_layout()
    if labels is not None:
        handles, texts = axes[0, 0].get_legend_handles_labels()
        fig.legend(handles, texts, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=min(len(names), 8),
                   markerscale=2)
    return fig


def noise_projection(panels: dict[str, tuple[np.ndarray, np.ndarray]]):
    """LDA of random labels on training rows and on new rows."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharex=True, sharey=True)
    for ax, (title, (points, labels)) in zip(axes, panels.items(), strict=True):
        for label, color in zip(np.unique(labels), SERIES, strict=False):
            ax.scatter(*points[labels == label].T, s=16, color=color, linewidths=0,
                       label=f"random label {label}")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(0, color=AXIS, lw=0.8)
        ax.set(title=title, xlabel="LDA 1", ylabel="LDA 2")
        ax.grid(False)
    fig.tight_layout()
    handles, texts = axes[0].get_legend_handles_labels()
    fig.legend(handles, texts, loc="upper center", bbox_to_anchor=(0.5, 0), ncol=3)
    return fig
