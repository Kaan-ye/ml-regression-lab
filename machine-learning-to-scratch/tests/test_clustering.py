"""Tests for the hidden-group generators and the clustering studies."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import adjusted_rand_score

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.clustering import plots, studies
from mllab.datasets import groups


@pytest.mark.parametrize("name", groups.GENERATORS)
def test_bundled_data_matches_generator(name):
    pd.testing.assert_frame_equal(groups.load_data(name), groups.GENERATORS[name](), check_dtype=False)


def test_kmeans_needs_scaling_and_finds_four_segments():
    df = groups.customers()
    table = studies.choose_k(studies.scaled(df, groups.CUSTOMER_FEATURES))
    assert table.loc[table["silhouette"].idxmax(), "k"] == 4
    raw, scaled = studies.customer_results(df, 4)["ari"]
    assert scaled > 0.9 > 0.5 > raw
    profiles = studies.segment_profiles(df, 4)
    assert set(profiles["closest_true_segment"]) == set(groups.CUSTOMER_CENTRES.index)


def test_lloyd_steps_never_increase_inertia_and_match_scikit_learn():
    Z = studies.scaled(groups.customers(300), groups.CUSTOMER_FEATURES)
    history = studies.lloyd_steps(Z, 4, steps=40, seed=1)
    inertia = [((Z - centres[labels]) ** 2).sum() for centres, labels in history]
    assert np.all(np.diff(inertia) <= 1e-9)
    reference = studies.kmeans(4, init=history[0][0], n_init=1, tol=0).fit(Z)
    assert inertia[-1] == pytest.approx(reference.inertia_, rel=1e-6)


def test_hierarchy_finds_families_and_species():
    table = studies.linkage_results(groups.leaves()).set_index("linkage")
    assert table.loc["ward"].min() > 0.95
    assert table.loc["single", "ari_species"] < table.loc["ward", "ari_species"] - 0.2


def test_dbscan_handles_shapes_and_noise():
    df = groups.deliveries()
    table, labels = studies.delivery_results(df, 0.4)
    ari = table.set_index("method")["ari"]
    assert ari["DBSCAN, eps = 0.4"] > 0.9 > 0.5 > ari["K-Means, k = 3"]
    found = labels["DBSCAN, eps = 0.4"]
    assert found.max() + 1 == 3
    assert (df.loc[found == -1, groups.GROUP] == "noise").mean() > 0.9


def test_mixture_recovers_shape_and_probabilities():
    df = groups.crystals()
    X = df[groups.CRYSTAL_FEATURES]
    bic = studies.bic_table(X, range(1, 5))
    assert bic.stack().idxmin() == (3, "full")
    model = studies.mixture(3).fit(X)
    estimated, true = studies.matched_probabilities(model, X), groups.crystal_probabilities(X)
    np.testing.assert_allclose(true.sum(axis=1), 1)
    assert np.abs(estimated - true).mean() < 0.05
    assert adjusted_rand_score(true.argmax(axis=1), estimated.argmax(axis=1)) > 0.85


def test_figures_build():
    df = groups.customers(200)
    Z = studies.scaled(df, groups.CUSTOMER_FEATURES[:2])
    plots.lloyd(Z, studies.lloyd_steps(Z, 3, 5, seed=0), ("a", "b"))
    plots.choose_k(studies.choose_k(Z, range(2, 4)))
    leaves = groups.leaves()
    merges = studies.merge_table(studies.scaled(leaves, groups.LEAF_FEATURES))
    plots.tree(merges, {"cut": float(merges[-3:, 2].mean())})
    plots.linkages(studies.linkage_results(leaves))
    X = groups.deliveries()[groups.DELIVERY_FEATURES]
    plots.neighbour_distances(studies.neighbour_distances(X), 0.4)
    plots.maps(X, {"found": studies.dbscan(0.4).fit_predict(X)})
    X = groups.crystals(300)[groups.CRYSTAL_FEATURES]
    model = studies.mixture(3).fit(X)
    plots.bic(studies.bic_table(X, range(1, 3)))
    plots.mixture(X, model.predict(X), model)
    plots.probabilities(np.array([0.1, 0.9]), np.array([0.2, 0.8]), "alpha")
    plt.close("all")
