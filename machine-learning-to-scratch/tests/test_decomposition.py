"""Tests for the hidden-structure generators and the dimensionality reduction studies."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.datasets import latent
from mllab.decomposition import plots, studies


@pytest.mark.parametrize("name", latent.GENERATORS)
def test_bundled_data_matches_generator(name):
    pd.testing.assert_frame_equal(latent.load_data(name), latent.GENERATORS[name](), check_dtype=False)


def test_exactly_three_components_beat_shuffled_data():
    table = studies.variance_table(latent.scores()[studies.TESTS], n_shuffles=20)
    assert (table["explained"] > table["shuffled"]).sum() == 3
    assert table["cumulative"].iloc[-1] == pytest.approx(1)


def test_loadings_are_correlations():
    X = latent.scores()[studies.TESTS]
    table = studies.loadings(X, n_components=12)
    np.testing.assert_allclose((table**2).sum(axis=1), 1)  # all components explain everything


def test_scaling_recovers_the_abilities():
    table = studies.ability_recovery(latent.scores()).set_index("method")
    assert table.loc["PCA, unscaled", "first_component_share"] > 0.9
    recovered = table.filter(like="r2_")
    assert (recovered.loc["PCA, scaled"] > 0.85).all()
    assert recovered.loc["PCA, unscaled", "r2_spatial"] < 0.7


def test_lda_finds_directions_that_pca_misses():
    table = studies.grain_results(latent.grains(), latent.grains(3_000, seed=7))
    accuracy = table.set_index("method")["accuracy"]
    assert accuracy["LDA (2 components) + KNN"] > accuracy["PCA (2 components) + KNN"] + 0.2
    assert accuracy["Best possible rule"] - accuracy["LDA as classifier"] < 0.02


def test_lda_separates_noise_only_on_training_rows():
    train, new = studies.noise_projection()
    assert float(train.split()[-1]) > 0.8
    assert float(new.split()[-1]) < 0.5


def test_tsne_keeps_neighbours_better_than_pca():
    df = latent.sounds(300)
    maps = studies.sound_maps(df, perplexities=(30,))
    table = studies.sound_results(df, maps).set_index("method")
    assert table.loc["t-SNE, perplexity 30", "trustworthiness"] > table.loc["PCA", "trustworthiness"]
    assert table.loc["t-SNE, perplexity 30", "knn_accuracy"] > 0.95
    plots.embeddings(maps, df["source"])
    plt.close("all")


def test_figures_build():
    X = latent.scores()[studies.TESTS]
    plots.variance(studies.variance_table(X, n_shuffles=3))
    plots.loadings(studies.loadings(X))
    plots.noise_projection(studies.noise_projection())
    plots.embeddings({"one": np.zeros((5, 2)), "two": np.ones((5, 2))}, None)
    plt.close("all")
