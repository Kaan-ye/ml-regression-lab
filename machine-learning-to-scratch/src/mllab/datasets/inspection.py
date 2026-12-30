"""Synthetic quality inspection of machined parts.

A part passes when its two measured deviations fall inside a **banana-shaped**
tolerance region: a length error can be compensated by the right angle error.
Near the edge of the region the outcome is partly random.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_inspection.csv"
TARGET: str = "passed"
FEATURES: list[str] = ["length_error_um", "angle_error_mrad"]


def true_probability(X: pd.DataFrame) -> np.ndarray:
    """Probability that each part passes."""
    u = X["length_error_um"].to_numpy() / 20
    v = X["angle_error_mrad"].to_numpy() / 2
    distance = ((v - 0.8 * (u**2 - 1)) / 0.75) ** 2 + (u / 1.9) ** 2
    return 1 / (1 + np.exp(-np.clip(5 * (1 - distance), -50, 50)))


def generate_data(n_rows: int = 800, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` inspected parts.

    Args:
        n_rows: Number of parts.
        seed: Seed of the random generator; the same seed gives the same table.

    Returns:
        A dataframe with two measurements and the binary ``passed`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "length_error_um": rng.normal(0, 20, n_rows).round(1),
            "angle_error_mrad": rng.normal(0, 2, n_rows).round(2),
        }
    )
    df[TARGET] = rng.binomial(1, true_probability(df))
    return df


def two_groups(n_rows: int = 60, seed: int = 3, spread: float = 0.95) -> tuple[np.ndarray, np.ndarray]:
    """Two round groups of points that a straight line can almost separate."""
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], [n_rows // 2, n_rows - n_rows // 2])
    centres = np.array([[-1.3, -1.0], [1.3, 1.0]])
    return centres[y] + rng.normal(0, spread, (n_rows, 2)), y


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features from the target."""
    return df[FEATURES], df[TARGET]
