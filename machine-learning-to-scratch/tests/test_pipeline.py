"""Tests for the data split, the experiments and the metrics."""

import numpy as np
import pandas as pd
import pytest

from mllab.datasets.housing import TARGET, data_quality_report, split_data
from mllab.evaluation import (
    evaluate_on_test,
    improvement_over,
    regression_metrics,
    residual_summary,
)
from mllab.regression.linear import (
    build_experiments,
    coefficient_table,
    cross_validate_experiments,
    fit_experiments,
)


def test_split_holds_out_the_expected_share(housing_like):
    X_train, X_test, _, _ = split_data(housing_like)
    assert len(X_test) == pytest.approx(0.2 * len(housing_like), abs=1)
    assert len(X_train) + len(X_test) == len(housing_like)


def test_split_does_not_overlap_and_drops_the_target(housing_like):
    X_train, X_test, _, _ = split_data(housing_like)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert TARGET not in X_train.columns


def test_split_is_reproducible(housing_like):
    first = split_data(housing_like)[1].index
    second = split_data(housing_like)[1].index
    assert first.equals(second)


def test_quality_report_counts_missing_and_duplicate_rows(housing_like):
    df = housing_like.copy()
    df.loc[0, "median_income"] = np.nan
    df = pd.concat([df, df.iloc[[5]]])
    report = data_quality_report(df)
    assert report.loc["median_income", "n_missing"] == 1
    assert report.attrs["n_duplicates"] == 1
    assert report.attrs["n_rows"] == len(df)


def test_regression_metrics_match_hand_computed_values():
    metrics = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert metrics["mae"] == pytest.approx(2 / 3)
    assert metrics["rmse"] == pytest.approx(np.sqrt(4 / 3))
    assert metrics["r2"] == pytest.approx(-1.0)  # R² can be negative


def test_r2_of_the_mean_prediction_is_zero():
    y = np.array([1.0, 2.0, 3.0, 4.0])
    assert regression_metrics(y, np.full_like(y, y.mean()))["r2"] == pytest.approx(0.0)


def test_each_model_improves_on_the_previous_one(housing_like, feature_names):
    X_train, X_test, y_train, y_test = split_data(housing_like)
    experiments = build_experiments(feature_names)
    fitted = fit_experiments(experiments, X_train, y_train)
    test_results, _ = evaluate_on_test(fitted, experiments, X_test, y_test)

    scores = test_results.set_index("model")
    assert scores.loc["baseline_mean", "test_r2"] < 0.05
    assert scores.loc["simple_linear", "test_mae"] < scores.loc["baseline_mean", "test_mae"]
    assert scores.loc["multiple_linear", "test_mae"] < scores.loc["simple_linear", "test_mae"]


def test_cross_validation_scores_every_experiment(housing_like, feature_names):
    X_train, _, y_train, _ = split_data(housing_like)
    experiments = build_experiments(feature_names)
    cv_results = cross_validate_experiments(experiments, X_train, y_train, n_splits=3)
    assert set(cv_results["model"]) == {e.name for e in experiments}
    assert cv_results[["cv_mae_mean", "cv_rmse_mean"]].gt(0).all().all()


def test_coefficients_rank_the_strongest_feature_first(housing_like, feature_names):
    X_train, _, y_train, _ = split_data(housing_like)
    experiments = build_experiments(feature_names)
    fitted = fit_experiments(experiments, X_train, y_train)
    coefficients = coefficient_table(fitted["multiple_linear"], feature_names)
    assert coefficients.loc[0, "feature"] == "median_income"  # strongest by construction
    assert len(coefficients) == len(feature_names)


def test_improvement_is_zero_for_the_reference_model(housing_like, feature_names):
    X_train, X_test, y_train, y_test = split_data(housing_like)
    experiments = build_experiments(feature_names)
    fitted = fit_experiments(experiments, X_train, y_train)
    test_results, _ = evaluate_on_test(fitted, experiments, X_test, y_test)

    improved = improvement_over(test_results).set_index("model")
    assert improved.loc["baseline_mean", "mae_improvement_pct"] == pytest.approx(0.0)
    assert improved.loc["multiple_linear", "mae_improvement_pct"] > 0


def test_residual_summary_covers_every_test_row(housing_like, feature_names):
    X_train, X_test, y_train, y_test = split_data(housing_like)
    experiments = build_experiments(feature_names)
    fitted = fit_experiments(experiments, X_train, y_train)
    _, predictions = evaluate_on_test(fitted, experiments, X_test, y_test)
    summary = residual_summary(y_test, predictions["multiple_linear"])
    assert summary["count"].sum() == len(y_test)
