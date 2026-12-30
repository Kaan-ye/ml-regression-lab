"""Figures for the Naive Bayes study."""

from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve

from ..datasets.messages import NORMAL_WORDS, SPAM_WORDS, word_probabilities
from ..plots import AXIS, BLUE, INK_SOFT, ORANGE

MODEL_COLORS = {"Naive Bayes": BLUE, "Logistic regression": ORANGE}


def word_evidence(evidence: pd.Series):
    """Learned evidence of every word next to the value used by the generator."""
    truth = np.log(word_probabilities(True) / word_probabilities(False))[evidence.index]
    colors = [ORANGE if w in SPAM_WORDS else BLUE if w in NORMAL_WORDS else AXIS for w in evidence.index]
    fig, ax = plt.subplots(figsize=(14, 5.2))
    ax.bar(range(len(evidence)), evidence, color=colors)
    ax.scatter(range(len(evidence)), truth, s=10, color="black", zorder=3)
    ax.set_xticks(range(len(evidence)), evidence.index, rotation=90, fontsize=10)
    ax.margins(x=0.01)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="log P(word | spam) / P(word | normal)", title="Evidence carried by each word")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in (ORANGE, BLUE, AXIS)]
    handles.append(plt.Line2D([], [], color="black", marker="o", ms=4, ls=""))
    ax.legend(handles, ["Spam word", "Normal word", "Neutral word", "True value"], loc="upper left")
    fig.tight_layout()
    return fig


def learning_curve(results: pd.DataFrame, best_accuracy: float):
    """Mean test accuracy and spread for growing training sets."""
    fig, ax = plt.subplots(figsize=(7.5, 4.4))
    for name, color in MODEL_COLORS.items():
        accuracy = results[results["model"] == name].groupby("rows")["accuracy"]
        mean, std = accuracy.mean(), accuracy.std()
        ax.plot(mean.index, mean, color=color, marker="o", label=name)
        ax.fill_between(mean.index, mean - std, mean + std, color=color, alpha=0.15, linewidth=0)
    ax.axhline(best_accuracy, color=AXIS, ls="--", lw=1.5, label="Exact probability")
    ax.set(xscale="log", xlabel="Training messages (log scale)", ylabel="Test accuracy",
           title="Naive Bayes learns faster from little data")
    ax.set_xticks([20, 50, 100, 200, 500, 1000, 2000], ["20", "50", "100", "200", "500", "1,000", "2,000"])
    ax.minorticks_off()
    ax.legend(loc="lower right")
    return fig


def calibration(panels: dict[str, tuple]):
    """Calibration of both models; each panel is ``(y_true, probabilities)``."""
    fig, axes = plt.subplots(1, len(panels), figsize=(5 * len(panels), 4.6), sharey=True, squeeze=False)
    for ax, (title, (y_true, probabilities)) in zip(axes[0], panels.items(), strict=True):
        ax.plot([0, 1], [0, 1], color=AXIS, lw=1.5, label="Perfect calibration")
        for name, color in MODEL_COLORS.items():
            observed, predicted = calibration_curve(y_true, probabilities[name], n_bins=10, strategy="uniform")
            ax.plot(predicted, observed, color=color, marker="o", ms=5, label=name)
        ax.set(xlabel="Mean predicted spam probability", title=title)
    axes[0, 0].set_ylabel("Observed share of spam", color=INK_SOFT)
    axes[0, 0].legend(loc="upper left")
    fig.tight_layout()
    return fig
