"""Synthetic text messages, some of them spam.

Every message is a bag of words drawn independently from a **known word
distribution** that depends only on the class. That is exactly the assumption of
multinomial Naive Bayes. ``repeat_rate`` breaks it: a word is then likely to be
followed by copies of itself, as happens in real text.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_messages.csv"
TARGET: str = "is_spam"
SPAM_RATE: float = 0.3

NEUTRAL_WORDS = ["the", "a", "to", "and", "you", "we", "is", "for", "on", "in", "this", "that", "with", "your", "have", "can", "will", "today", "now", "please", "here", "new", "time", "get", "more", "see", "one", "all", "our", "just", "day", "be", "are", "it", "at", "from", "or", "if", "so"]
SPAM_WORDS = ["free", "prize", "winner", "claim", "offer", "cash", "bonus", "click", "urgent", "limited", "deal", "guarantee", "credit", "discount", "reward", "exclusive", "cheap", "instant", "gift", "save"]
NORMAL_WORDS = ["meeting", "report", "lunch", "project", "call", "family", "dinner", "tomorrow", "team", "schedule", "question", "document", "thanks", "office", "weekend", "review", "train", "doctor", "school", "notes"]
VOCABULARY: list[str] = sorted(NEUTRAL_WORDS + SPAM_WORDS + NORMAL_WORDS)


def word_probabilities(spam: bool) -> pd.Series:
    """Probability of drawing each vocabulary word in one class."""
    weights = pd.Series(1.0, index=VOCABULARY)
    strong, weak = (SPAM_WORDS, NORMAL_WORDS) if spam else (NORMAL_WORDS, SPAM_WORDS)
    weights[NEUTRAL_WORDS] = 2.0
    weights[strong] = 1.2
    weights[weak] = 0.4
    return weights / weights.sum()


def true_spam_probability(messages: Iterable[str]) -> np.ndarray:
    """Exact spam probability from Bayes' rule, valid when ``repeat_rate`` is 0."""
    evidence = np.log(word_probabilities(True) / word_probabilities(False)).to_dict()
    prior = np.log(SPAM_RATE / (1 - SPAM_RATE))
    log_odds = np.array([prior + sum(evidence[w] for w in text.split()) for text in messages])
    return 1 / (1 + np.exp(-log_odds))


def generate_data(
    n_rows: int = 2_000, seed: int = RANDOM_STATE, repeat_rate: float = 0.0
) -> pd.DataFrame:
    """Simulate ``n_rows`` messages.

    Args:
        n_rows: Number of messages.
        seed: Seed of the random generator; the same seed gives the same table.
        repeat_rate: Chance that a word is followed by one more copy of itself.

    Returns:
        A dataframe with a ``message`` column and the binary ``is_spam`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if not 0 <= repeat_rate < 1:
        raise ValueError("repeat_rate must be in [0, 1)")
    rng = np.random.default_rng(seed)
    probabilities = [word_probabilities(spam).to_numpy() for spam in (False, True)]
    is_spam = rng.binomial(1, SPAM_RATE, n_rows)
    messages = []
    for label in is_spam:
        words = rng.choice(VOCABULARY, size=5 + rng.poisson(10), p=probabilities[label])
        if repeat_rate > 0:
            words = np.repeat(words, rng.geometric(1 - repeat_rate, len(words)))
        messages.append(" ".join(words))
    return pd.DataFrame({"message": messages, TARGET: is_spam})


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)
