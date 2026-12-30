"""Tests for the message generator and the Naive Bayes study."""

import matplotlib
import numpy as np
import pandas as pd
import pytest

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from mllab.classification import naive_bayes_plots
from mllab.classification.naive_bayes import (
    naive_bayes,
    score_table,
    spam_probabilities,
    word_evidence,
)
from mllab.datasets.messages import (
    SPAM_RATE,
    SPAM_WORDS,
    TARGET,
    VOCABULARY,
    generate_data,
    load_data,
    true_spam_probability,
    word_probabilities,
)


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data(), check_dtype=False)


def test_word_distributions_are_valid():
    assert len(set(VOCABULARY)) == len(VOCABULARY)
    for spam in (True, False):
        assert word_probabilities(spam).sum() == pytest.approx(1)


def test_exact_probability_matches_the_observed_spam_rate():
    df = generate_data(20_000)
    probability = true_spam_probability(df["message"])
    assert probability.mean() == pytest.approx(SPAM_RATE, abs=0.01)
    confident = probability > 0.9
    assert df.loc[confident, TARGET].mean() == pytest.approx(probability[confident].mean(), abs=0.02)


@pytest.mark.parametrize("arguments", [{"n_rows": 0}, {"repeat_rate": 1.0}])
def test_invalid_arguments_are_rejected(arguments):
    with pytest.raises(ValueError):
        generate_data(**arguments)


def test_model_matches_bayes_rule_computed_by_hand():
    messages, labels = ["free free", "lunch"], [1, 0]
    model = naive_bayes(alpha=1.0).fit(messages, labels)
    # Smoothed: P(free|spam) = 3/4, P(free|normal) = 1/3; the priors are equal.
    assert model.predict_proba(["free"])[0, 1] == pytest.approx((3 / 4) / (3 / 4 + 1 / 3))


def test_learned_evidence_separates_spam_words():
    df = generate_data(5_000)
    evidence = word_evidence(naive_bayes().fit(df["message"], df[TARGET]))
    assert set(evidence.index[-len(SPAM_WORDS):]) == set(SPAM_WORDS)


def test_repeated_words_make_naive_bayes_overconfident():
    kwargs = {"repeat_rate": 0.6}
    train, test = generate_data(1_000, **kwargs), generate_data(2_000, seed=7, **kwargs)
    scores = score_table(train, test, known_truth=False).set_index("model")
    naive, logistic = scores.loc["Naive Bayes"], scores.loc["Logistic regression"]
    assert naive["log_loss"] > logistic["log_loss"] + 0.1
    assert abs(naive["accuracy"] - logistic["accuracy"]) < 0.04


def test_figures_build():
    train, test = generate_data(300), generate_data(300, seed=7)
    probabilities = spam_probabilities(train, test)
    assert all(np.all((p >= 0) & (p <= 1)) for p in probabilities.values())
    model = naive_bayes().fit(train["message"], train[TARGET])
    curve = pd.DataFrame(
        [{"rows": r, "repeat": i, "model": m, "accuracy": 0.8}
         for r in (20, 50) for i in range(2) for m in ("Naive Bayes", "Logistic regression")]
    )
    naive_bayes_plots.word_evidence(word_evidence(model))
    naive_bayes_plots.learning_curve(curve, 0.88)
    naive_bayes_plots.calibration({"data": (test[TARGET], probabilities)})
    plt.close("all")
