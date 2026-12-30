"""Synthetic machine failures with curved effects and an interaction.

Failure risk rises when a machine runs too hot **or** too cold, and when load and
speed move in the same direction. A model that only adds up separate effects cannot
represent the second pattern. Four sensor channels are pure noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_machines.csv"
TARGET: str = "failed"
RELEVANT: list[str] = ["temperature_c", "load_pct", "speed_rpm", "vibration_mm_s", "age_months"]
IRRELEVANT: list[str] = ["channel_1", "channel_2", "channel_3", "channel_4"]
FEATURES: list[str] = RELEVANT + IRRELEVANT


def true_probability(X: pd.DataFrame) -> np.ndarray:
    """Failure probability used by the generator."""
    heat = (X["temperature_c"] - 70) / 8
    load = (X["load_pct"] - 60) / 12
    speed = (X["speed_rpm"] - 1_500) / 250
    log_odds = (
        -2.6
        + 1.2 * heat**2
        + 1.6 * load * speed
        + 0.9 * (X["vibration_mm_s"] - 3)
        + 0.02 * (X["age_months"] - 40)
    )
    return (1 / (1 + np.exp(-log_odds))).to_numpy()


def generate_data(n_rows: int = 2_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` machines; the same seed gives the same table."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "temperature_c": rng.normal(70, 8, n_rows).round(1),
            "load_pct": rng.normal(60, 12, n_rows).round(1),
            "speed_rpm": rng.normal(1_500, 250, n_rows).round(),
            "vibration_mm_s": rng.gamma(9, 1 / 3, n_rows).round(2),
            "age_months": rng.integers(1, 121, n_rows),
            **{name: rng.normal(size=n_rows).round(3) for name in IRRELEVANT},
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
