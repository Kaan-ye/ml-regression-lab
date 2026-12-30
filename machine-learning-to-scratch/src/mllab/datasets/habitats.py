"""Synthetic plant habitats: three fictional species in a two-feature climate map.

The species is drawn from known probabilities whose borders are **curved**: one
species lives in an island in the middle and a wavy line separates the other two.
The two features use very different scales (degrees and millimetres).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_habitats.csv"
TARGET: str = "species"
FEATURES: list[str] = ["temperature_c", "rainfall_mm"]
SPECIES: list[str] = ["amberleaf", "bluefern", "coralmoss"]  # alphabetical, as in scikit-learn


def true_probabilities(X: pd.DataFrame) -> np.ndarray:
    """Probability of each species, in the order of ``SPECIES``."""
    u = (X["temperature_c"].to_numpy() - 20) / 6
    v = (X["rainfall_mm"].to_numpy() - 1_000) / 350
    border = 2.5 * (v - 0.9 * np.sin(1.7 * u))
    scores = np.column_stack([3.5 - 3.0 * (u**2 + v**2), border, -border])
    scores -= scores.max(axis=1, keepdims=True)
    return np.exp(scores) / np.exp(scores).sum(axis=1, keepdims=True)


def generate_data(n_rows: int = 1_200, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` observed plants.

    Args:
        n_rows: Number of observations.
        seed: Seed of the random generator; the same seed gives the same table.

    Returns:
        A dataframe with two climate features and the ``species`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "temperature_c": rng.normal(20, 6, n_rows).round(1),
            "rainfall_mm": np.clip(rng.normal(1_000, 350, n_rows), 50, None).round(),
        }
    )
    cumulative = true_probabilities(df).cumsum(axis=1)
    index = (rng.random((n_rows, 1)) > cumulative[:, :-1]).sum(axis=1)
    df[TARGET] = np.array(SPECIES, dtype=object)[index]
    return df


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features from the target."""
    return df[FEATURES], df[TARGET]
