"""Multinomial Naive Bayes on synthetic messages."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline

from ..config import N_SPLITS, RANDOM_STATE
from ..datasets.messages import TARGET, generate_data, true_spam_probability
from .metrics import classification_metrics

SMOOTHING = [0.01, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0]
PENALTIES = [0.1, 0.3, 1.0, 3.0, 10.0, 30.0]
#: Fresh rows generated for the final evaluation, and the seed that creates them.
N_TEST = 5_000
TEST_SEED = 7
TRAIN_SIZES = (20, 50, 100, 200, 500, 1_000, 2_000)
#: Chance of repeating a word in the experiment that breaks the independence assumption.
REPEAT_RATE = 0.6


def _pipeline(model) -> Pipeline:
    # The pattern keeps one-letter words, which the default would drop.
    return Pipeline([("counts", CountVectorizer(token_pattern=r"\S+")), ("model", model)])


def naive_bayes(alpha: float = 1.0) -> Pipeline:
    """Word counts followed by multinomial Naive Bayes with smoothing ``alpha``."""
    return _pipeline(MultinomialNB(alpha=alpha))


def build_models() -> dict[str, GridSearchCV]:
    """Naive Bayes and logistic regression, both tuned by cross-validated log loss."""
    cv = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
    options = {"scoring": "neg_log_loss", "cv": cv}
    return {
        "Naive Bayes": GridSearchCV(naive_bayes(), {"model__alpha": SMOOTHING}, **options),
        "Logistic regression": GridSearchCV(
            _pipeline(LogisticRegression(max_iter=1_000)), {"model__alpha": PENALTIES}, **options
        ),
    }


def spam_probabilities(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, np.ndarray]:
    """Fit both models on ``train`` and return their spam probabilities for ``test``."""
    return {
        name: model.fit(train["message"], train[TARGET]).predict_proba(test["message"])[:, 1]
        for name, model in build_models().items()
    }


def score_table(train: pd.DataFrame, test: pd.DataFrame, known_truth: bool) -> pd.DataFrame:
    """Baseline, both models and, when it is known, the exact probability."""
    probabilities = {
        "Baseline (nothing is spam)": np.full(len(test), train[TARGET].mean()),
        **spam_probabilities(train, test),
    }
    if known_truth:
        probabilities["Exact probability"] = true_spam_probability(test["message"])
    return pd.DataFrame(
        [{"model": k, **classification_metrics(test[TARGET], p)} for k, p in probabilities.items()]
    )


def word_evidence(model: Pipeline) -> pd.Series:
    """Log ratio of the word probabilities learned for spam and normal messages."""
    normal, spam = model.named_steps["model"].feature_log_prob_
    words = model.named_steps["counts"].get_feature_names_out()
    return pd.Series(spam - normal, index=words).sort_values()


def learning_curve(n_repeats: int = 20) -> pd.DataFrame:
    """Test accuracy for growing training sets, repeated with new training data."""
    test = generate_data(N_TEST, seed=TEST_SEED)
    rows = []
    for size in TRAIN_SIZES:
        for repeat in range(n_repeats):
            train = generate_data(size, seed=10_000 + 100 * repeat + TRAIN_SIZES.index(size))
            for name, model in {
                "Naive Bayes": naive_bayes(),
                "Logistic regression": _pipeline(LogisticRegression(max_iter=1_000)),
            }.items():
                model.fit(train["message"], train[TARGET])
                accuracy = model.score(test["message"], test[TARGET])
                rows.append({"rows": size, "repeat": repeat, "model": name, "accuracy": accuracy})
    return pd.DataFrame(rows)
