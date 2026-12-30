"""Synthetic fruit sorting: two classes separated by a straight line, or almost."""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_fruits.csv"
FEATURES: list[str] = ["weight_g", "redness"]
TARGET: str = "is_apple"


def line_score(X: pd.DataFrame) -> np.ndarray:
    """Signed distance from the true border, in standardised units."""
    u = (X["weight_g"].to_numpy() - 150) / 30
    v = (X["redness"].to_numpy() - 0.5) / 0.15
    return (0.6 * u + 0.8 * v - 0.5).astype(float)


def generate_data(
    n_rows: int = 300, seed: int = RANDOM_STATE, gap: float = 0.02, flip_near: float = 0.0
) -> pd.DataFrame:
    """Simulate fruits on both sides of a line.

    Args:
        n_rows: Number of fruits.
        seed: Seed of the random generator; the same seed gives the same table.
        gap: Fruits closer than this to the border are not generated.
        flip_near: Width of the zone in which labels become random; 0 keeps the
            classes perfectly separable.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    n_draws = 20 * n_rows
    df = pd.DataFrame(
        {
            "weight_g": rng.normal(150, 30, n_draws).round(1),
            "redness": rng.normal(0.5, 0.15, n_draws).round(3),
        }
    )
    score = line_score(df)
    if flip_near > 0:
        score = score + rng.logistic(0, flip_near, n_draws)
    df[TARGET] = (score > 0).astype(int)
    keep = np.abs(line_score(df)) >= gap
    return df[keep].head(n_rows).reset_index(drop=True)


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)
