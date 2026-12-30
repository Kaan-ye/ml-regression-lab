"""Synthetic customer churn data for a fictional subscription service.

Churn is drawn from a **known probability**: a logistic function of the features.
A fitted model can therefore be compared with the true coefficients and with the
best score that any model could reach on this data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import DATA_DIR, RANDOM_STATE, TEST_SIZE

DATA_PATH = DATA_DIR / "synthetic_churn.csv"
TARGET: str = "churned"

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "tenure_months": "Months since the customer joined",
    "monthly_fee": "Monthly fee in dollars",
    "usage_hours": "Hours of use in the last month",
    "support_calls": "Support calls in the last three months",
    "late_payments": "Late payments in the last year",
    "annual_contract": "1 if the customer has an annual contract",
    "newsletter": "1 if the customer receives the newsletter",
}

#: Effect of one unit of each feature on the log-odds of churn.
TRUE_COEFFICIENTS: dict[str, float] = {
    "tenure_months": -0.035,
    "monthly_fee": 0.03,
    "usage_hours": -0.05,
    "support_calls": 0.45,
    "late_payments": 0.35,
    "annual_contract": -1.2,
    "newsletter": 0.0,
}
TRUE_INTERCEPT: float = -1.55


def true_probability(X: pd.DataFrame) -> np.ndarray:
    """Churn probability used by the generator for each row of ``X``."""
    log_odds = TRUE_INTERCEPT + sum(c * X[name] for name, c in TRUE_COEFFICIENTS.items())
    return (1 / (1 + np.exp(-log_odds))).to_numpy()


def generate_data(n_rows: int = 5_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` customers.

    Args:
        n_rows: Number of customers.
        seed: Seed of the random generator; the same seed gives the same table.

    Returns:
        A dataframe with seven features and the binary ``churned`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "tenure_months": np.clip(rng.exponential(24, n_rows), 1, 96).round(),
            "monthly_fee": np.clip(rng.normal(45, 14, n_rows), 10, 100).round(2),
            "usage_hours": rng.gamma(3.0, 6.0, n_rows).round(1),
            "support_calls": rng.poisson(1.2, n_rows),
            "late_payments": rng.poisson(0.6, n_rows),
            "annual_contract": rng.binomial(1, 0.4, n_rows),
            "newsletter": rng.binomial(1, 0.5, n_rows),
        }
    )
    df[TARGET] = rng.binomial(1, true_probability(df))
    return df


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_data(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Hold out a test set with the same churn rate as the training set."""
    return train_test_split(
        df.drop(columns=[TARGET]),
        df[TARGET],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df[TARGET],
    )
