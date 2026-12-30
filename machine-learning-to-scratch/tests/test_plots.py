"""Smoke tests: every figure must build on a small frame."""

import matplotlib
import pytest

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from mllab import plots  # noqa: E402
from mllab.datasets.housing import split_data  # noqa: E402
from mllab.evaluation import evaluate_on_test  # noqa: E402
from mllab.regression.gradient_descent import LinearRegressionGD  # noqa: E402
from mllab.regression.linear import build_experiments, coefficient_table, fit_experiments  # noqa: E402


def test_every_figure_builds(housing_like, feature_names, tmp_path):
    plots.apply_style()
    X_train, X_test, y_train, y_test = split_data(housing_like)
    experiments = build_experiments(feature_names)
    fitted = fit_experiments(experiments, X_train, y_train)
    test_results, predictions = evaluate_on_test(fitted, experiments, X_test, y_test)
    y_pred = predictions["multiple_linear"]

    figures = {
        "01": plots.plot_target_distribution(y_train, cap=float(y_train.max())),
        "02": plots.plot_simple_regression(
            X_train["median_income"], y_train, fitted["simple_linear"], "median_income"
        ),
        "03": plots.plot_actual_vs_predicted(y_test, y_pred),
        "04": plots.plot_residuals(y_test, y_pred, bins=5),
        "05": plots.plot_metric_comparison(test_results),
        "06": plots.plot_coefficients(coefficient_table(fitted["multiple_linear"], feature_names)),
        "07": plots.plot_loss_curves(
            {"lr = 0.1": LinearRegressionGD(learning_rate=0.1, n_iters=50)
             .fit(X_train.to_numpy(), y_train).loss_history_}
        ),
    }
    for name, figure in figures.items():
        path = tmp_path / f"{name}.png"
        figure.savefig(path)
        assert path.stat().st_size > 0
    plt.close("all")


def test_figures_are_written_to_the_requested_path(tmp_path):
    path = tmp_path / "nested" / "figure.png"
    plots.plot_target_distribution(np.linspace(0, 5, 100), path=path)
    assert path.exists()
    plt.close("all")


def test_loss_curve_colours_do_not_repeat():
    histories = {f"run {i}": list(np.linspace(10, 1, 20)) for i in range(4)}
    figure = plots.plot_loss_curves(histories)
    colours = [line.get_color() for line in figure.axes[0].get_lines()]
    assert len(set(colours)) == len(colours)
    plt.close("all")


def test_loss_curves_refuse_more_runs_than_colours():
    histories = {f"run {i}": [1.0, 0.5] for i in range(len(plots.SERIES) + 1)}
    with pytest.raises(ValueError, match="at most"):
        plots.plot_loss_curves(histories)


def test_metric_comparison_labels_every_model():
    metrics = pd.DataFrame(
        {"model": ["a", "b"], "test_mae": [0.5, 0.4], "test_rmse": [0.7, 0.6]}
    )
    figure = plots.plot_metric_comparison(metrics, {"a": "A", "b": "B"})
    labels = [tick.get_text() for tick in figure.axes[0].get_xticklabels()]
    assert labels == ["A", "B"]
    plt.close("all")
