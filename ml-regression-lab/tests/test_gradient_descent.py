import numpy as np
import pytest

from src.gradient_descent import LinearRegressionGD, StandardScalerNP, closed_form_ols, mse


@pytest.fixture
def linear_data():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    true_w = np.array([2.0, -1.0, 0.5])
    y = 3.0 + X @ true_w + rng.normal(scale=0.1, size=500)
    return X, y, true_w


def test_mse_known_value():
    assert mse([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)


def test_gd_matches_closed_form(linear_data):
    X, y, _ = linear_data
    gd = LinearRegressionGD(learning_rate=0.1, n_iters=2000).fit(X, y)
    coef, intercept = closed_form_ols(X, y)
    np.testing.assert_allclose(gd.coef_, coef, atol=1e-4)
    assert gd.intercept_ == pytest.approx(intercept, abs=1e-4)


def test_gd_matches_sklearn(linear_data):
    from sklearn.linear_model import LinearRegression

    X, y, _ = linear_data
    gd = LinearRegressionGD(learning_rate=0.1, n_iters=2000).fit(X, y)
    sk = LinearRegression().fit(X, y)
    np.testing.assert_allclose(gd.coef_, sk.coef_, atol=1e-4)
    np.testing.assert_allclose(gd.predict(X), sk.predict(X), atol=1e-3)


def test_loss_decreases_with_small_lr(linear_data):
    X, y, _ = linear_data
    gd = LinearRegressionGD(learning_rate=0.01, n_iters=300).fit(X, y)
    assert np.all(np.diff(gd.loss_history_) <= 1e-12)


def test_too_large_lr_diverges(linear_data):
    X, y, _ = linear_data
    gd = LinearRegressionGD(learning_rate=5.0, n_iters=300).fit(X, y)
    assert gd.diverged_ or gd.loss_history_[-1] > gd.loss_history_[0]


def test_tol_stops_early(linear_data):
    X, y, _ = linear_data
    gd = LinearRegressionGD(learning_rate=0.1, n_iters=10_000, tol=1e-10).fit(X, y)
    assert gd.converged_ and gd.n_iter_ < 10_000


def test_scaling_speeds_up_convergence():
    rng = np.random.default_rng(1)
    X = np.column_stack([rng.normal(size=400), rng.normal(scale=100, size=400)])
    y = 1.0 + 2.0 * X[:, 0] + 0.03 * X[:, 1] + rng.normal(scale=0.1, size=400)

    X_s = StandardScalerNP().fit_transform(X)
    scaled = LinearRegressionGD(learning_rate=0.1, n_iters=200).fit(X_s, y)
    # Ölçeklenmemiş veride ıraksamamak için lr çok küçük olmak zorunda
    unscaled = LinearRegressionGD(learning_rate=1e-5, n_iters=200).fit(X, y)
    assert scaled.loss_history_[-1] < unscaled.loss_history_[-1]


def test_scaler_uses_train_statistics():
    X_train = np.array([[0.0], [2.0], [4.0]])
    X_test = np.array([[2.0]])
    scaler = StandardScalerNP().fit(X_train)
    np.testing.assert_allclose(scaler.transform(X_test), [[0.0]])
    np.testing.assert_allclose(scaler.transform(X_train).mean(axis=0), 0.0, atol=1e-12)
