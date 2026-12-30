"""Tests for the from-scratch implementation.

Hand-written numerical code is where silent bugs hide, so each claim the
notebook makes about gradient descent is checked here.
"""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression

from mllab.regression.gradient_descent import (
    LinearRegressionGD,
    StandardScalerNP,
    closed_form_ols,
    mse,
)


def test_mse_matches_hand_computed_value():
    assert mse([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)


def test_converges_to_the_closed_form_solution(linear_data):
    X, y, _ = linear_data
    model = LinearRegressionGD(learning_rate=0.1, n_iters=2_000).fit(X, y)
    coefficients, intercept = closed_form_ols(X, y)
    np.testing.assert_allclose(model.coef_, coefficients, atol=1e-4)
    assert model.intercept_ == pytest.approx(intercept, abs=1e-4)


def test_agrees_with_scikit_learn(linear_data):
    X, y, _ = linear_data
    model = LinearRegressionGD(learning_rate=0.1, n_iters=2_000).fit(X, y)
    reference = LinearRegression().fit(X, y)
    np.testing.assert_allclose(model.coef_, reference.coef_, atol=1e-4)
    np.testing.assert_allclose(model.predict(X), reference.predict(X), atol=1e-3)


def test_recovers_the_true_coefficients(linear_data):
    X, y, true_coefficients = linear_data
    model = LinearRegressionGD(learning_rate=0.1, n_iters=2_000).fit(X, y)
    np.testing.assert_allclose(model.coef_, true_coefficients, atol=0.05)


def test_loss_never_increases_with_a_small_learning_rate(linear_data):
    X, y, _ = linear_data
    model = LinearRegressionGD(learning_rate=0.01, n_iters=300).fit(X, y)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_too_large_a_learning_rate_diverges(linear_data):
    X, y, _ = linear_data
    model = LinearRegressionGD(learning_rate=5.0, n_iters=300).fit(X, y)
    assert model.diverged_ or model.loss_history_[-1] > model.loss_history_[0]


def test_tolerance_stops_training_early(linear_data):
    X, y, _ = linear_data
    model = LinearRegressionGD(learning_rate=0.1, n_iters=10_000, tol=1e-10).fit(X, y)
    assert model.converged_
    assert model.n_iter_ < 10_000


def test_accepts_a_one_dimensional_feature_vector(linear_data):
    X, y, _ = linear_data
    model = LinearRegressionGD(learning_rate=0.1, n_iters=500).fit(X[:, 0], y)
    assert model.coef_.shape == (1,)
    assert model.predict(X[:, 0]).shape == y.shape


def test_scaling_speeds_up_convergence():
    """With wildly different feature scales, unscaled descent barely moves."""
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=400), rng.normal(scale=100, size=400)])
    y = 1.0 + 2.0 * X[:, 0] + 0.03 * X[:, 1] + rng.normal(scale=0.1, size=400)

    scaled = LinearRegressionGD(learning_rate=0.1, n_iters=200).fit(
        StandardScalerNP().fit_transform(X), y
    )
    # On the raw data this learning rate is already close to the stability limit.
    unscaled = LinearRegressionGD(learning_rate=1e-5, n_iters=200).fit(X, y)
    assert scaled.loss_history_[-1] < unscaled.loss_history_[-1]


def test_scaler_applies_training_statistics_to_new_data():
    X_train = np.array([[0.0], [2.0], [4.0]])
    scaler = StandardScalerNP().fit(X_train)
    np.testing.assert_allclose(scaler.transform(np.array([[2.0]])), [[0.0]])
    np.testing.assert_allclose(scaler.transform(X_train).mean(axis=0), 0.0, atol=1e-12)
    np.testing.assert_allclose(scaler.transform(X_train).std(axis=0), 1.0, atol=1e-12)


def test_scaler_leaves_a_constant_column_finite():
    X = np.array([[1.0, 5.0], [1.0, 7.0], [1.0, 9.0]])
    transformed = StandardScalerNP().fit_transform(X)
    assert np.all(np.isfinite(transformed))
