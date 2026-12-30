"""Tests for the inspection generator and the support vector machine study."""

import matplotlib
import numpy as np
import pandas as pd
import pytest
from sklearn.svm import SVC

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.classification import svm_plots
from mllab.classification.svm import build_models, grid_scores, margin_width, score_models
from mllab.datasets.inspection import (
    TARGET,
    generate_data,
    load_data,
    split_xy,
    true_probability,
    two_groups,
)


@pytest.fixture(scope="module")
def study():
    X, y = split_xy(generate_data())
    return {name: model.fit(X, y) for name, model in build_models().items()}, X, y


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data())


def test_pass_rate_matches_the_true_probability():
    df = generate_data(50_000)
    assert df[TARGET].mean() == pytest.approx(true_probability(df).mean(), abs=0.01)


def test_invalid_row_count_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        generate_data(0)


def test_margin_of_two_points_is_their_distance():
    model = SVC(kernel="linear", C=1e6).fit([[0.0, 0.0], [3.0, 4.0]], [0, 1])
    assert margin_width(model) == pytest.approx(5.0, rel=1e-3)


def test_smaller_c_gives_a_wider_margin():
    X, y = two_groups()
    widths = [margin_width(SVC(kernel="linear", C=c).fit(X, y)) for c in (0.01, 1, 100)]
    assert widths == sorted(widths, reverse=True)


def test_only_support_vectors_matter():
    X, y = two_groups()
    model = SVC(kernel="linear", C=1).fit(X, y)
    reduced = SVC(kernel="linear", C=1).fit(X[model.support_], y[model.support_])
    np.testing.assert_allclose(reduced.coef_, model.coef_, atol=1e-2)


def test_rbf_kernel_is_close_to_the_best_rule(study):
    fitted, *_ = study
    scores = score_models(fitted, *split_xy(generate_data(3_000, seed=7)))
    accuracy = scores.set_index("model")["accuracy"]
    assert accuracy["RBF SVM"] > accuracy["Polynomial SVM (degree 2)"] > accuracy["Linear SVM"]
    assert accuracy["Best possible rule"] - accuracy["RBF SVM"] < 0.03


def test_figures_build(study):
    fitted, X, y = study
    svm_plots.margins(*two_groups(), c_values=(0.02, 100))
    svm_plots.regions({"rbf": fitted["RBF SVM"], "best": None}, X, y)
    svm_plots.grid_heatmap(grid_scores(fitted["RBF SVM"]))
    plt.close("all")
