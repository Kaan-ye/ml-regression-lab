"""Tests for the fruit and digit generators and the neural network studies."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.datasets import digits, fruits
from mllab.neural import plots, studies


@pytest.mark.parametrize("module", [fruits, digits])
def test_bundled_data_matches_generator(module):
    pd.testing.assert_frame_equal(module.load_data(), module.generate_data(), check_dtype=False)
    with pytest.raises(ValueError, match="positive"):
        module.generate_data(0)


def test_fruits_are_separable_by_the_true_line():
    df = fruits.generate_data()
    score = fruits.line_score(df)
    assert ((score > 0) == df[fruits.TARGET]).all()
    assert np.abs(score).min() >= 0.02


def test_digit_images_have_the_right_shape_and_range():
    X, y = digits.split_xy(digits.generate_data(50))
    assert X.shape == (50, digits.SIZE**2)
    assert X.to_numpy().min() >= 0 and X.to_numpy().max() <= 1
    assert digits.patterns().shape == (10, 7, 5)
    with pytest.raises(ValueError, match="shift"):
        digits.generate_data(10, shift=3)


def test_perceptron_converges_only_on_separable_data():
    df = fruits.generate_data()
    mistakes = studies.mistakes_per_epoch(df[fruits.FEATURES], df[fruits.TARGET])
    assert mistakes[-1] == 0
    df = fruits.generate_data(gap=0.0, flip_near=0.3)
    assert studies.mistakes_per_epoch(df[fruits.FEATURES], df[fruits.TARGET]).min() > 0


def test_xor_needs_a_hidden_layer():
    models = studies.xor_models()
    single, layered = (m.score(studies.XOR_X, studies.XOR_Y) for m in models.values())
    assert single < 1.0
    assert layered == 1.0


def test_network_beats_logistic_regression_when_digits_move():
    table = studies.shift_table(shifts=(1,), n_rows=1_000).set_index("model")["accuracy"]
    assert table["Neural network"] > table["Logistic regression"] + 0.1


def test_figures_build():
    df = fruits.generate_data()
    X, y = df[fruits.FEATURES], df[fruits.TARGET]
    plots.borders(X, y, [studies.perceptron(0).fit(X, y)])
    plots.mistakes({"a": np.array([3, 0]), "b": np.array([5, 4])})
    plots.xor(studies.xor_models(), studies.XOR_X, studies.XOR_Y)
    X, y = digits.split_xy(digits.generate_data(200))
    plots.images(X, y, per_digit=2)
    plots.losses({name: [2.0, 1.0] for name in "abc"})
    plots.confusion(y, y)
    plots.shifts(pd.DataFrame({"shift": [0, 1] * 3, "model": list("aabbcc"), "accuracy": 0.5}))
    plt.close("all")
