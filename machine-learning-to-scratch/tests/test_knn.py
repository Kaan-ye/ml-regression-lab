"""Tests for the habitat generator and the K-nearest neighbours study."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.classification import knn_plots
from mllab.classification.knn import build_models, irrelevant_feature_effect, knn, score_models
from mllab.datasets.habitats import (
    SPECIES,
    generate_data,
    load_data,
    split_xy,
    true_probabilities,
)


@pytest.fixture(scope="module")
def study():
    X, y = split_xy(generate_data())
    return {name: model.fit(X, y) for name, model in build_models().items()}, X, y


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data(), check_dtype=False)


def test_species_are_drawn_from_the_true_probabilities():
    X, y = split_xy(generate_data(50_000))
    probabilities = true_probabilities(X)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)
    observed = y.value_counts(normalize=True)[SPECIES].to_numpy()
    np.testing.assert_allclose(observed, probabilities.mean(axis=0), atol=0.01)


def test_invalid_row_count_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        generate_data(0)


def test_prediction_is_the_majority_of_the_nearest_points():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    model = knn(3, scaled=False).fit(X, ["a", "b", "b", "a"])
    assert model.predict([[0.4]])[0] == "b"


def test_scaling_and_curved_borders_favour_scaled_knn(study):
    fitted, *_ = study
    scores = score_models(fitted, *split_xy(generate_data(3_000, seed=7)))
    accuracy = scores.set_index("model")["accuracy"]
    assert accuracy["KNN, scaled features"] > accuracy["KNN, unscaled features"]
    assert accuracy["KNN, scaled features"] > accuracy["Logistic regression"]
    assert accuracy["Best possible rule"] == accuracy.max()


def test_irrelevant_features_reduce_accuracy(study):
    _, X, y = study
    accuracy = irrelevant_feature_effect(X, y, counts=(0, 20)).pivot(
        index="noise_features", columns="model", values="accuracy"
    )["KNN"]
    assert accuracy[20] < accuracy[0] - 0.1


def test_figures_build(study):
    fitted, X, y = study
    search = fitted["KNN, scaled features"]
    knn_plots.data(X, y)
    knn_plots.neighbours_curve(search)
    knn_plots.regions({"model": search, "best": None}, X)
    knn_plots.irrelevant_features(irrelevant_feature_effect(X, y, counts=(0, 1)))
    plt.close("all")
