"""Metrics for binary classifiers that output probabilities."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, probability, threshold: float = 0.5) -> dict[str, float]:
    """Score probabilities and the labels they give at ``threshold``.

    Accuracy, precision, recall and F1 depend on the threshold. ROC AUC, average
    precision and log loss judge the probabilities themselves.
    """
    probability = np.asarray(probability)
    label = (probability >= threshold).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, label)),
        "precision": float(precision_score(y_true, label, zero_division=0)),
        "recall": float(recall_score(y_true, label)),
        "f1": float(f1_score(y_true, label)),
        "roc_auc": float(roc_auc_score(y_true, probability)),
        "average_precision": float(average_precision_score(y_true, probability)),
        "log_loss": float(log_loss(y_true, probability)),
    }


def average_cost(
    y_true, probability, threshold: float, cost_missed: float = 5.0, cost_false_alarm: float = 1.0
) -> float:
    """Mean cost per row when a missed positive and a false alarm cost different amounts."""
    label = (np.asarray(probability) >= threshold).astype(int)
    _, false_alarms, missed, _ = confusion_matrix(y_true, label, labels=[0, 1]).ravel()
    return float((cost_missed * missed + cost_false_alarm * false_alarms) / len(label))


def best_threshold(y_true, probability, **costs) -> float:
    """Threshold with the lowest average cost on a grid from 0.01 to 0.99."""
    grid = np.linspace(0.01, 0.99, 99)
    return float(grid[np.argmin([average_cost(y_true, probability, t, **costs) for t in grid])])
