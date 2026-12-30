"""Synthetic loans whose default risk follows a small set of if-then rules.

The generator is itself a decision tree with known leaves, so a fitted tree can be
compared with the rules that created the data. Two features have no influence.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_loans.csv"
TARGET: str = "defaulted"

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "income": "Yearly income in $1,000s",
    "debt_ratio": "Share of income already used for debt payments",
    "years_employed": "Years in the current job",
    "missed_payments": "Missed payments in the last two years",
    "age": "Age of the applicant (no influence)",
    "loan_amount": "Loan amount in $1,000s (no influence)",
}
FEATURES: list[str] = list(FEATURE_DESCRIPTIONS)
IRRELEVANT: list[str] = ["age", "loan_amount"]


def true_probability(X: pd.DataFrame) -> np.ndarray:
    """Default probability given by the generator's rules."""
    return np.select(
        [
            X["missed_payments"] >= 2,
            (X["debt_ratio"] > 0.45) & (X["income"] <= 50),
            X["debt_ratio"] > 0.45,
            X["years_employed"] <= 1,
        ],
        [0.80, 0.75, 0.25, 0.35],
        default=0.06,
    )


def generate_data(n_rows: int = 2_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` loans.

    Args:
        n_rows: Number of loans.
        seed: Seed of the random generator; the same seed gives the same table.

    Returns:
        A dataframe with six features and the binary ``defaulted`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "income": np.clip(rng.lognormal(3.9, 0.4, n_rows), 12, 250).round(1),
            "debt_ratio": rng.beta(3, 4.5, n_rows).round(3),
            "years_employed": np.clip(rng.exponential(5, n_rows), 0, 40).round(1),
            "missed_payments": rng.poisson(0.7, n_rows),
            "age": rng.integers(21, 70, n_rows),
            "loan_amount": np.clip(rng.lognormal(2.7, 0.6, n_rows), 1, 150).round(1),
        }
    )
    df[TARGET] = rng.binomial(1, true_probability(df))
    return df


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features from the target."""
    return df[FEATURES], df[TARGET]
