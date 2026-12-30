"""Tests for the churn generator, the classification metrics and the logistic study."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.classification import plots
from mllab.classification.logistic import (
    build_model,
    coefficient_table,
    compare_on_test,
    out_of_fold_probability,
)
from mllab.classification.metrics import average_cost, best_threshold, classification_metrics
from mllab.datasets.churn import (
    TARGET,
    generate_data,
    load_data,
    split_data,
    true_probability,
)


@pytest.fixture(scope="module")
def study():
    X_train, X_test, y_train, y_test = split_data(generate_data())
    return build_model().fit(X_train, y_train), X_train, X_test, y_train, y_test


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data())


def test_churn_rate_matches_the_true_probability():
    df = generate_data(50_000)
    assert df[TARGET].mean() == pytest.approx(true_probability(df).mean(), abs=0.01)


def test_invalid_row_count_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        generate_data(0)


def test_split_is_stratified_and_disjoint(study):
    _, X_train, X_test, y_train, y_test = study
    assert set(X_train.index).isdisjoint(X_test.index)
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.001)


def test_metrics_match_hand_computed_values():
    scores = classification_metrics([1, 1, 0, 0], [0.9, 0.2, 0.6, 0.1])
    assert scores["accuracy"] == scores["precision"] == scores["recall"] == 0.5
    assert scores["roc_auc"] == 0.75
    assert scores["log_loss"] == pytest.approx(-np.mean(np.log([0.9, 0.2, 0.4, 0.9])))


def test_cost_weights_missed_positives_more():
    # One missed positive (5) and one false alarm (1) in four rows.
    assert average_cost([1, 1, 0, 0], [0.9, 0.2, 0.6, 0.1], 0.5) == 1.5


def test_best_threshold_for_true_probabilities_is_near_theory():
    df = generate_data(100_000)
    assert best_threshold(df[TARGET], true_probability(df)) == pytest.approx(1 / 6, abs=0.04)


def test_coefficients_are_close_to_the_truth_with_much_data():
    X, y = (df := generate_data(50_000)).drop(columns=[TARGET]), df[TARGET]
    table = coefficient_table(build_model().fit(X, y), list(X.columns))
    np.testing.assert_allclose(table["estimated"], table["true"], atol=0.08)


def test_raw_coefficients_reproduce_the_log_odds(study):
    model, X_train, X_test, *_ = study
    raw = coefficient_table(model, list(X_train.columns))["estimated"]
    difference = model.decision_function(X_test) - (X_test @ raw).to_numpy()
    np.testing.assert_allclose(difference, difference[0], atol=1e-8)


def test_model_beats_the_baseline_and_threshold_lowers_cost(study):
    model, X_train, X_test, y_train, y_test = study
    threshold = best_threshold(y_train, out_of_fold_probability(model, X_train, y_train))
    probability = model.predict_proba(X_test)[:, 1]
    scores = compare_on_test(y_train, y_test, probability, true_probability(X_test), threshold)
    baseline, default, tuned = scores.iloc[0], scores.iloc[1], scores.iloc[2]
    assert default["log_loss"] < baseline["log_loss"]
    assert tuned["cost"] < default["cost"]
    assert tuned["recall"] > default["recall"]


def test_figures_build(study):
    model, _, X_test, _, y_test = study
    probability = model.predict_proba(X_test)[:, 1]
    plots.sigmoid()
    plots.confusion(y_test, probability, [0.5, 0.2])
    plots.ranking_curves(y_test, {"a": probability, "b": true_probability(X_test)})
    plots.calibration(y_test, probability)
    plots.threshold_costs(y_test, probability, 0.2)
    plt.close("all")
