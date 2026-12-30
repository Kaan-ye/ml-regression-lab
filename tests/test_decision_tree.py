"""Tests for the loan generator and the decision tree study."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.datasets.loans import (
    IRRELEVANT,
    TARGET,
    generate_data,
    load_data,
    split_xy,
    true_probability,
)
from mllab.trees import plots
from mllab.trees.decision_tree import (
    build_models,
    depth_search,
    disagreement,
    importance_table,
    score_models,
    tree,
)


@pytest.fixture(scope="module")
def study():
    X, y = split_xy(generate_data())
    fitted = {name: model.fit(X, y) for name, model in build_models().items()}
    return fitted, X, y, *split_xy(generate_data(3_000, seed=7))


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data())


def test_default_rate_follows_the_rules():
    df = generate_data(50_000)
    observed = df.groupby(true_probability(df))[TARGET].mean()
    assert len(observed) == 5
    np.testing.assert_allclose(observed, observed.index, atol=0.03)


def test_invalid_row_count_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        generate_data(0)


def test_first_split_finds_an_obvious_threshold():
    model = tree(max_depth=1).fit([[1.0], [2.0], [8.0], [9.0]], [0, 0, 1, 1])
    assert model.tree_.threshold[0] == 5.0


def test_pruned_tree_recovers_the_rules(study):
    model = study[0]["Pruned tree"].best_estimator_
    splits = model.tree_.feature >= 0
    names = {model.feature_names_in_[i] for i in model.tree_.feature[splits]}
    assert model.get_n_leaves() == 5
    assert names == {"missed_payments", "debt_ratio", "income", "years_employed"}


def test_full_tree_overfits(study):
    scores = score_models(*study).set_index("model")
    assert scores.loc["Full tree", "train_accuracy"] == 1.0
    assert scores.loc["Pruned tree", "accuracy"] > scores.loc["Full tree", "accuracy"] + 0.05


def test_permutation_importance_exposes_irrelevant_features(study):
    table = importance_table(study[0]["Full tree"], study[3], study[4])
    assert (table.loc[IRRELEVANT, "impurity"] > 0.05).all()
    assert (table.loc[IRRELEVANT, "permutation"].abs() < 0.02).all()


def test_pruning_makes_trees_more_stable(study):
    _, X, y, X_test, _ = study
    full = disagreement(X, y, X_test, n_repeats=8)
    assert disagreement(X, y, X_test, n_repeats=8, ccp_alpha=0.005) < full / 2


def test_figures_build(study):
    fitted, X, y, X_test, y_test = study
    plots.impurity()
    plots.fitted_tree(fitted["Pruned tree"].best_estimator_, list(X.columns))
    plots.depth_curve(depth_search().fit(X, y))
    plots.importances({"full": importance_table(fitted["Full tree"], X_test, y_test)})
    plt.close("all")
