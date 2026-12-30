"""Figures for the Elastic Net study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import enet_path
from sklearn.preprocessing import StandardScaler

from ..datasets.sensors import GROUP_EFFECTS, true_coefficients
from ..plots import AQUA, AXIS, BLUE, INK, INK_SOFT, ORANGE, YELLOW

GROUP_COLORS = dict(zip(GROUP_EFFECTS, (ORANGE, BLUE, AQUA, YELLOW), strict=True))


def coefficients(table: pd.DataFrame):
    """Estimated coefficients of each model next to the true ones."""
    truth = true_coefficients().loc[table.index]
    position = np.arange(len(table))
    fig, axes = plt.subplots(len(table.columns), 1, figsize=(10, 8.5), sharex=True, sharey=True)
    for ax, name in zip(axes, table.columns, strict=True):
        kept = table[name] != 0
        ax.bar(position[kept], table[name][kept], color=BLUE, width=0.7, label="Estimated")
        ax.step(position, truth, where="mid", color=ORANGE, lw=1.8, label="True")
        ax.set_title(f"{name}: {kept.sum()} of {len(table)} coefficients non-zero", loc="left")
        ax.set_ylabel("Coefficient")
        ax.grid(axis="x", visible=False)
    axes[0].legend(loc="upper right", ncol=2)
    axes[-1].set_xticks(
        [2, 7, 12, 17, 34.5], [*GROUP_EFFECTS, "noise channels"]
    )
    fig.tight_layout()
    return fig


def paths(X: pd.DataFrame, y: pd.Series, l1_ratios: tuple[float, float] = (1.0, 0.5)):
    """Coefficient paths of the sensor groups for Lasso and Elastic Net."""
    X_scaled = StandardScaler().fit_transform(X)
    y_centred = (y - y.mean()).to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), sharey=True)
    for ax, l1_ratio in zip(axes, l1_ratios, strict=True):
        alphas, coefs, _ = enet_path(
            X_scaled, y_centred, l1_ratio=l1_ratio, alphas=np.logspace(1, -2, 60), max_iter=50_000
        )
        for j, name in enumerate(X.columns):
            group = name.rsplit("_", 1)[0]
            if group in GROUP_COLORS:
                label = group if name.endswith("_1") else None
                ax.plot(alphas, coefs[j], color=GROUP_COLORS[group], lw=1.5, label=label)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set(
            xscale="log",
            xlabel="Alpha (stronger penalty to the right)",
            title="Lasso" if l1_ratio == 1 else f"Elastic Net (l1_ratio = {l1_ratio})",
        )
    axes[0].set_ylabel("Standardised coefficient")
    axes[1].legend(loc="lower right")
    fig.tight_layout()
    return fig


def repeated(results: pd.DataFrame):
    """Test error and coefficient error of every simulated repeat."""
    names = list(results["model"].unique())
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    panels = [("rmse", "Test RMSE"), ("coefficient_rmse", "Coefficient RMSE")]
    for ax, (column, title) in zip(axes, panels, strict=True):
        for i, name in enumerate(names):
            values = results.loc[results["model"] == name, column].to_numpy()
            jitter = np.linspace(-0.16, 0.16, len(values))
            ax.scatter(i + jitter, values, s=20, color=BLUE, alpha=0.55, linewidths=0)
            ax.plot([i - 0.25, i + 0.25], [values.mean()] * 2, color=ORANGE, lw=2.5)
            ax.annotate(
                f"{values.mean():.2f}", (i + 0.28, values.mean()), va="center", fontsize=9, color=INK
            )
        ax.set_xticks(range(len(names)), names)
        ax.set_xlim(-0.5, len(names) - 0.3)
        ax.set_title(f"{title} (lower is better)")
        ax.grid(axis="x", visible=False)
    axes[0].set_ylabel("Error per simulated repeat", color=INK_SOFT)
    fig.text(0.5, -0.02, "Points: 20 simulations. Orange line: mean.", ha="center", color=INK_SOFT)
    fig.tight_layout()
    return fig
