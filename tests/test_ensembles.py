"""Tests for the machine and bike generators and the tree ensembles."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier

from mllab.datasets import bikes, machines
from mllab.trees import ensemble_plots, ensembles


@pytest.fixture(scope="module")
def machine_data():
    return *machines.split_xy(machines.generate_data()), *machines.split_xy(machines.generate_data(2_000, seed=7))


@pytest.fixture(scope="module")
def bike_data():
    return *bikes.split_xy(bikes.generate_data()), *bikes.split_xy(bikes.generate_data(2_000, seed=7))


@pytest.mark.parametrize("module", [machines, bikes])
def test_bundled_data_matches_generator(module):
    pd.testing.assert_frame_equal(module.load_data(), module.generate_data())
    with pytest.raises(ValueError, match="positive"):
        module.generate_data(0)


def test_generators_follow_their_known_functions():
    df = machines.generate_data(50_000)
    assert df["failed"].mean() == pytest.approx(machines.true_probability(df).mean(), abs=0.01)
    df = bikes.generate_data(20_000)
    busy = bikes.true_mean(df) > 60  # far from the lower limit at zero
    error = df.loc[busy, "rentals"] - bikes.true_mean(df)[busy]
    assert error.mean() == pytest.approx(0, abs=0.5)
    assert error.std() == pytest.approx(bikes.NOISE_STD, abs=0.5)


def test_forest_beats_a_single_tree(machine_data):
    X, y, X_test, y_test = machine_data
    forest = ensembles.forest(100, max_features=2).fit(X, y)
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    assert forest.score(X_test, y_test) > tree.score(X_test, y_test) + 0.04
    assert forest.oob_score_ == pytest.approx(forest.score(X_test, y_test), abs=0.04)


def test_forest_curve_ends_at_the_forest_score(machine_data):
    X, y, X_test, y_test = machine_data
    curve = ensembles.forest_size_curve(X, y, X_test, y_test, max_features=2, n_trees=20)
    forest = ensembles.forest(20, max_features=2).fit(X, y)
    assert curve["accuracy"].iloc[-1] == pytest.approx(forest.score(X_test, y_test), abs=0.005)


def test_stumps_cannot_learn_a_pure_interaction():
    X = pd.DataFrame(np.random.default_rng(0).normal(size=(2_000, 2)), columns=["a", "b"])
    y = (X["a"] * X["b"] > 0).astype(int)
    train, test = slice(0, 1_000), slice(1_000, None)
    scores = [
        ensembles.adaboost(depth, 100).fit(X[train], y[train]).score(X[test], y[test]) for depth in (1, 3)
    ]
    assert scores[0] < 0.6
    assert scores[1] > 0.9


def test_true_probability_scores_best(machine_data):
    X, y, X_test, y_test = machine_data
    table = ensembles.score_classifiers({"boost": ensembles.adaboost(2, 50).fit(X, y)}, X_test, y_test)
    assert table.set_index("model")["roc_auc"].idxmax() == "True probability"


def test_boosting_first_step_moves_from_the_mean_towards_the_residual():
    X = pd.DataFrame({"x": [0.0, 1.0]})
    model = ensembles.boosting(n_estimators=1, learning_rate=0.5, subsample=1.0).fit(X, [0.0, 10.0])
    # Start at the mean (5), then add half of the residuals (-5 and +5).
    np.testing.assert_allclose(model.predict(X), [2.5, 7.5])


def test_boosting_beats_linear_regression(bike_data):
    X, y, X_test, y_test = bike_data
    models = ensembles.bike_models()
    fitted = {
        "linear": models["Linear regression"].fit(X, y),
        "boosting": ensembles.boosting(n_estimators=200).fit(X, y),
    }
    rmse = ensembles.score_regressors(fitted, X_test, y_test).set_index("model")["rmse"]
    assert rmse["boosting"] < rmse["linear"] / 2
    assert rmse["True mean"] == rmse.min()


def test_figures_build(machine_data, bike_data):
    X, y, X_test, y_test = machine_data
    ensemble_plots.forest_size(
        ensembles.forest_size_curve(X, y, X_test, y_test, 2, n_trees=5), 0.7, 0.8
    )
    ensemble_plots.max_features(
        pd.DataFrame({"max_features": [1, 2], "oob_accuracy": [0.7, 0.8], "tree_correlation": [0.1, 0.2]})
    )
    curve = ensembles.staged_accuracy(ensembles.adaboost(1, 5), X, y, X_test, y_test)
    ensemble_plots.boosting_rounds({"a": curve, "b": curve}, 0.8)
    noise = ensembles.label_noise_table(
        X, y, X_test, y_test, {"a": ensembles.adaboost(1, 5)}, shares=(0, 0.2), n_repeats=2
    )
    ensemble_plots.label_noise(noise)
    X, y, X_test, y_test = bike_data
    model = ensembles.boosting(n_estimators=5).fit(X, y)
    ensemble_plots.learning_rates(ensembles.staged_rmse({"a": model}, X_test, y_test), 15)
    ensemble_plots.hourly_profile(ensembles.hourly_profile(model))
    ensemble_plots.first_steps(*ensembles.first_steps(X, y, counts=(1, 5)))
    plt.close("all")
