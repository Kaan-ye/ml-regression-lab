"""Check tuning stays inside CV and Lasso can produce sparse solutions."""
import numpy as np
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV

from mllab.datasets.housing import split_data
from mllab.regression.linear import build_experiments


def test_regularization_search_wraps_scaler_and_refits(housing_like, feature_names):
    X, _, y, _ = split_data(housing_like)
    experiments = build_experiments(feature_names)
    for experiment in experiments:
        if experiment.name not in {"ridge", "lasso"}:
            continue
        search = experiment.estimator
        assert isinstance(search, GridSearchCV)
        assert "scaler" in search.estimator.named_steps
        search.fit(X, y)
        scaler = search.best_estimator_.named_steps["scaler"]
        np.testing.assert_allclose(scaler.mean_, X.mean().to_numpy())
        assert search.best_params_["model__alpha"] in search.param_grid["model__alpha"]
        assert np.isfinite(search.predict(X)).all()


def test_strong_lasso_penalty_zeroes_coefficients(housing_like, feature_names):
    X, _, y, _ = split_data(housing_like)
    search = next(e.estimator for e in build_experiments(feature_names) if e.name == "lasso")
    model = clone(search.estimator).set_params(model__alpha=1000).fit(X, y)
    assert np.count_nonzero(model.named_steps["model"].coef_) == 0
