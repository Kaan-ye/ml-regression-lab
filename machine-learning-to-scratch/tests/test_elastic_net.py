"""Tests for the sensor generator and the Elastic Net study."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.linear_model import ElasticNet, Lasso

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.datasets.sensors import (
    TARGET,
    generate_data,
    load_data,
    split_xy,
    true_coefficients,
)
from mllab.regression import elastic_net_plots
from mllab.regression.elastic_net import (
    build_models,
    fit_and_score,
    group_table,
    raw_coefficients,
    selection_summary,
)


@pytest.fixture(scope="module")
def study():
    return fit_and_score(generate_data(), generate_data(500, seed=7))


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data())


def test_true_coefficients_reproduce_a_noise_free_target():
    X, y = split_xy(generate_data(50, noise_std=0))
    np.testing.assert_allclose(50 + X @ true_coefficients(), y, atol=1e-3)


def test_sensors_in_a_group_are_correlated_and_groups_are_not():
    df = generate_data(2_000)
    assert df["temperature_1"].corr(df["temperature_2"]) > 0.9
    assert abs(df["temperature_1"].corr(df["pressure_1"])) < 0.1


@pytest.mark.parametrize("arguments", [{"n_rows": 0}, {"noise_std": -1}])
def test_invalid_arguments_are_rejected(arguments):
    with pytest.raises(ValueError):
        generate_data(**arguments)


def test_l1_ratio_of_one_equals_lasso():
    X, y = split_xy(generate_data())
    lasso = Lasso(alpha=0.3).fit(X, y)
    elastic = ElasticNet(alpha=0.3, l1_ratio=1.0).fit(X, y)
    np.testing.assert_allclose(elastic.coef_, lasso.coef_)


def test_raw_coefficients_undo_the_scaling():
    X, y = split_xy(generate_data())
    model = clone(build_models()["OLS"]).fit(X, y)
    raw = raw_coefficients(model, list(X.columns))
    difference = model.predict(X) - (X @ raw).to_numpy()
    np.testing.assert_allclose(difference, difference[0], atol=1e-8)


def test_selection_summary_of_the_truth_is_perfect():
    assert selection_summary(true_coefficients()) == {
        "relevant_kept": 15, "irrelevant_kept": 0, "coefficient_rmse": 0.0,
    }


def test_penalised_models_beat_ols_with_few_rows(study):
    rmse = study[1].set_index("model")["rmse"]
    assert (rmse[["Ridge", "Lasso", "Elastic Net"]] < rmse["OLS"]).all()


def test_elastic_net_keeps_more_relevant_sensors_than_lasso(study):
    scores = study[1].set_index("model")
    assert scores.loc["Elastic Net", "relevant_kept"] > scores.loc["Lasso", "relevant_kept"]
    assert group_table(study[2])["OLS"].sum() == 50


def test_figures_build(study):
    results = pd.concat([study[1].assign(repeat=i) for i in range(2)])
    elastic_net_plots.coefficients(study[2])
    elastic_net_plots.paths(*split_xy(generate_data()))
    elastic_net_plots.repeated(results)
    plt.close("all")
    assert TARGET not in study[2].index
