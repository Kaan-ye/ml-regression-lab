"""Figures used in the notebooks and in the report.

Every function builds one figure, returns it, and optionally writes it to disk.
A single shared palette keeps the notebooks and the README visually consistent.

The categorical colours below were checked for colour-vision-deficiency
separation, so series stay distinguishable; identity is additionally carried by
a legend or a direct label in every figure, never by colour alone.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .datasets.housing import FEATURE_DESCRIPTIONS, TARGET_UNIT

# Categorical slots, in fixed order.
BLUE = "#2a78d6"
ORANGE = "#eb6834"
AQUA = "#1baf7a"
YELLOW = "#eda100"
SERIES = (BLUE, ORANGE, AQUA, YELLOW)

# Chart chrome.
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
POINT = "#8a8a84"

TARGET_LABEL = f"Median house value ({TARGET_UNIT})"


def apply_style() -> None:
    """Apply the shared matplotlib style. Call once per notebook."""
    plt.rcParams.update(
        {
            "figure.dpi": 110,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 10,
            "axes.titlesize": 12,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "axes.labelcolor": INK_SOFT,
            "axes.edgecolor": AXIS,
            "axes.titlecolor": INK,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.color": INK_SOFT,
            "ytick.color": INK_SOFT,
            "legend.frameon": False,
            "lines.linewidth": 2.0,
            "figure.facecolor": "white",
        }
    )


def _finish(fig, path: Path | str | None):
    """Save the figure when a path is given and return it either way."""
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path)
    return fig


def plot_target_distribution(y, cap: float | None = None, path=None):
    """Histogram of the target, highlighting the cap at the top of the range.

    Args:
        y: Target values.
        cap: Value to mark with a vertical line, if any.
        path: Where to save the figure.
    """
    y = np.asarray(y)
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    ax.hist(y, bins=60, color=BLUE)
    if cap is not None:
        share = float((y >= cap).mean())
        ax.axvline(cap, color=ORANGE, lw=2, ls="--")
        ax.annotate(
            f"capped at {cap:.1f}\n{share:.1%} of rows",
            xy=(cap, ax.get_ylim()[1] * 0.92),
            xytext=(-12, 0),
            textcoords="offset points",
            ha="right",
            va="top",
            color=INK_SOFT,
            fontsize=9,
        )
    ax.set(
        xlabel=TARGET_LABEL,
        ylabel="Number of neighbourhoods",
        title="Distribution of the target",
    )
    return _finish(fig, path)


def plot_simple_regression(x, y, model, feature_name: str, path=None, sample=4000, seed=42):
    """Scatter of one feature against the target with the fitted line on top.

    Args:
        x: Feature values.
        y: Target values.
        model: Fitted estimator or pipeline taking a one-column frame.
        feature_name: Column name the model expects.
        path: Where to save the figure.
        sample: Number of points drawn, to keep the scatter readable.
        seed: Seed for that subsample.
    """
    x, y = np.asarray(x), np.asarray(y)
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(x), size=min(sample, len(x)), replace=False)

    grid = np.linspace(x.min(), x.max(), 200)
    fitted_line = model.predict(pd.DataFrame({feature_name: grid}))
    linear = model.named_steps["model"] if hasattr(model, "named_steps") else model
    equation = f"ŷ = {linear.intercept_:.2f} + {linear.coef_[0]:.2f} · {feature_name}"

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(x[idx], y[idx], s=7, alpha=0.3, color=POINT, linewidths=0, label="Training neighbourhoods")
    ax.plot(grid, fitted_line, color=ORANGE, lw=2.5, label=equation)
    ax.set(
        xlabel=FEATURE_DESCRIPTIONS.get(feature_name, feature_name),
        ylabel=TARGET_LABEL,
        title="Simple linear regression: income vs. house value",
    )
    ax.legend(loc="upper left")
    return _finish(fig, path)


def plot_actual_vs_predicted(y_true, y_pred, title="Actual vs. predicted", path=None):
    """Predictions against observed values, with the perfect-prediction line.

    Args:
        y_true: Observed values.
        y_pred: Predicted values.
        title: Figure title.
        path: Where to save the figure.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    lo = min(y_true.min(), y_pred.min())
    hi = max(y_true.max(), y_pred.max())

    fig, ax = plt.subplots(figsize=(5.8, 5.8))
    ax.scatter(y_true, y_pred, s=7, alpha=0.25, color=BLUE, linewidths=0, label="Test neighbourhoods")
    ax.plot([lo, hi], [lo, hi], color=ORANGE, lw=2, label="Perfect prediction (y = x)")
    ax.set(xlabel=f"Actual ({TARGET_UNIT})", ylabel=f"Predicted ({TARGET_UNIT})", title=title)
    ax.set_aspect("equal", adjustable="box")
    ax.legend(loc="upper left")
    return _finish(fig, path)


def plot_residuals(y_true, y_pred, title="Residuals vs. predicted", path=None, bins=20):
    """Residual scatter plus the binned mean residual, which exposes bias.

    A cloud centred on zero everywhere means the errors are noise. A binned mean
    that drifts away from zero means the model is systematically wrong in that
    region.

    Args:
        y_true: Observed values.
        y_pred: Predicted values.
        title: Figure title.
        path: Where to save the figure.
        bins: Number of bins for the mean-residual line.
    """
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    residuals = y_true - y_pred

    frame = pd.DataFrame({"pred": y_pred, "residual": residuals})
    frame["bin"] = pd.qcut(frame["pred"], q=bins, duplicates="drop")
    binned = frame.groupby("bin", observed=True).agg(
        centre=("pred", "mean"), mean_residual=("residual", "mean")
    )

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.scatter(y_pred, residuals, s=7, alpha=0.22, color=BLUE, linewidths=0, label="Test neighbourhoods")
    ax.axhline(0, color=AXIS, lw=2)
    ax.plot(
        binned["centre"], binned["mean_residual"],
        color=ORANGE, lw=2.5, marker="o", ms=5, mec="white", mew=1.2,
        label="Mean residual per bin",
    )
    ax.set(
        xlabel=f"Predicted ({TARGET_UNIT})",
        ylabel=f"Residual = actual − predicted ({TARGET_UNIT})",
        title=title,
    )
    ax.legend(loc="upper right")
    return _finish(fig, path)


def plot_metric_comparison(metrics: pd.DataFrame, labels: dict[str, str] | None = None, path=None):
    """Grouped bars comparing test MAE and RMSE across models.

    Args:
        metrics: Dataframe with ``model``, ``test_mae`` and ``test_rmse``.
        labels: Optional display names keyed by model name.
        path: Where to save the figure.
    """
    names = [(labels or {}).get(m, m) for m in metrics["model"]]
    x = np.arange(len(names))
    width = 0.36

    fig, ax = plt.subplots(figsize=(8, 4.8))
    mae_bars = ax.bar(x - width / 2 - 0.01, metrics["test_mae"], width, color=BLUE, label="MAE")
    rmse_bars = ax.bar(x + width / 2 + 0.01, metrics["test_rmse"], width, color=ORANGE, label="RMSE")
    ax.bar_label(mae_bars, fmt="%.3f", fontsize=9, padding=3, color=INK_SOFT)
    ax.bar_label(rmse_bars, fmt="%.3f", fontsize=9, padding=3, color=INK_SOFT)
    ax.set_xticks(x, names)
    ax.set(ylabel=f"Test error ({TARGET_UNIT})", title="Test error by model — lower is better")
    ax.margins(y=0.16)
    ax.grid(axis="x", visible=False)
    ax.legend(loc="upper right")
    return _finish(fig, path)


def plot_coefficients(coefficients: pd.DataFrame, path=None):
    """Horizontal bars of standardised coefficients, coloured by sign.

    Args:
        coefficients: Output of :func:`mllab.regression.linear.coefficient_table`.
        path: Where to save the figure.
    """
    frame = coefficients.sort_values("coefficient")
    colors = [ORANGE if c < 0 else BLUE for c in frame["coefficient"]]

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    bars = ax.barh(frame["feature"], frame["coefficient"], color=colors, height=0.68)
    labels = [f"{value + 0.0:.2f}" for value in frame["coefficient"].round(2)]
    ax.bar_label(bars, labels=labels, fontsize=9, padding=4, color=INK_SOFT)
    ax.axvline(0, color=AXIS, lw=1.5)
    ax.set(
        xlabel=f"Change in predicted value ({TARGET_UNIT}) per standard deviation",
        title="Multiple regression coefficients (standardised features)",
    )
    ax.margins(x=0.18)
    ax.grid(axis="y", visible=False)
    return _finish(fig, path)


def plot_loss_curves(histories: dict[str, list[float]], title="Training loss per iteration", path=None, log=True):
    """Loss-versus-iteration curves for gradient-descent runs.

    Args:
        histories: Mapping from run label to its loss history.
        title: Figure title.
        path: Where to save the figure.
        log: Use a logarithmic y-axis, which keeps very different runs readable.
    """
    if len(histories) > len(SERIES):
        raise ValueError(
            f"plot_loss_curves draws at most {len(SERIES)} runs, got {len(histories)}; "
            "colours are assigned in a fixed order and are never recycled."
        )

    fig, ax = plt.subplots(figsize=(8, 4.8))
    for (label, history), color in zip(histories.items(), SERIES, strict=False):
        ax.plot(np.arange(1, len(history) + 1), history, color=color, lw=2, label=label)
    if log:
        ax.set_yscale("log")
    ax.set(xlabel="Iteration", ylabel="Training MSE loss", title=title)
    ax.legend(loc="upper right")
    return _finish(fig, path)


def plot_alpha_curves(searches: dict[str, object], path=None):
    """Inner cross-validation error for every penalty strength of Ridge and Lasso."""
    fig, axes = plt.subplots(1, len(searches), figsize=(5.5 * len(searches), 4), sharey=True)
    for ax, (name, search), color in zip(axes, searches.items(), (BLUE, ORANGE), strict=True):
        result = pd.DataFrame(search.cv_results_)
        alpha = result["param_model__alpha"].astype(float)
        ax.errorbar(alpha, -result["mean_test_score"], yerr=result["std_test_score"], color=color,
                    marker="o", capsize=3)
        best = search.best_params_["model__alpha"]
        ax.axvline(best, color=AXIS, ls="--", lw=1.5)
        ax.set(xscale="log", xlabel="Penalty strength alpha", title=f"{name}: alpha = {best:g} selected")
    axes[0].set_ylabel(f"Validation RMSE ({TARGET_UNIT})")
    fig.tight_layout()
    return _finish(fig, path)


def plot_coefficient_comparison(coefficients: pd.DataFrame, path=None):
    """Coefficients of several models side by side; one column per model."""
    frame = coefficients.reindex(coefficients.iloc[:, 0].sort_values().index)
    position, height = np.arange(len(frame)), 0.8 / frame.shape[1]
    fig, ax = plt.subplots(figsize=(8, 5.4))
    for i, (name, color) in enumerate(zip(frame.columns, SERIES, strict=False)):
        ax.barh(position + 0.4 - (i + 0.5) * height, frame[name], height * 0.9, color=color, label=name)
    ax.axvline(0, color=AXIS, lw=1.5)
    ax.set_yticks(position, frame.index)
    ax.set(xlabel=f"Change in predicted value ({TARGET_UNIT}) per standard deviation",
           title="With 4,800 rows the penalties change almost nothing")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right")
    return _finish(fig, path)


def plot_lasso_path(alphas, paths: pd.DataFrame, path=None):
    """Coefficients as the L1 penalty grows; the four that survive longest are coloured."""
    survivors = (paths.abs() > 1e-6).sum() + paths.abs().max()
    leading = list(survivors.sort_values(ascending=False).index[: len(SERIES)])
    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    for name in paths.columns.difference(leading):
        ax.plot(alphas, paths[name], color=AXIS, lw=1.4)
    for name, color in zip(leading, SERIES, strict=True):
        ax.plot(alphas, paths[name], color=color, label=name)
    ax.plot([], [], color=AXIS, lw=1.4, label="other features")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set(xscale="log", xlabel="Penalty strength alpha (stronger to the right)",
           ylabel="Standardised coefficient", title="Lasso switches features off one by one")
    ax.legend(loc="upper left", bbox_to_anchor=(1, 1))
    return _finish(fig, path)
