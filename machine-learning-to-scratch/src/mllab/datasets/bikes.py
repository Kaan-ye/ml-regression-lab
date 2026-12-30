"""Synthetic hourly bike rentals for a fictional city.

The daily pattern differs between working days (two commuting peaks) and weekends
(one wide afternoon peak). Temperature and rain scale the whole pattern up or down.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_bikes.csv"
TARGET: str = "rentals"
FEATURES: list[str] = ["hour", "weekend", "temperature_c", "rain_mm", "wind_kmh"]
#: Standard deviation of the random part of the rentals.
NOISE_STD: float = 15.0


def true_mean(X: pd.DataFrame) -> np.ndarray:
    """Expected rentals used by the generator. Wind has no influence."""
    hour = X["hour"].to_numpy(dtype=float)

    def peak(centre: float, width: float) -> np.ndarray:
        return np.exp(-(((hour - centre) / width) ** 2) / 2)

    working_day = 160 * peak(8, 1.3) + 200 * peak(17.5, 1.8) + 60 * peak(13, 3)
    weekend = 170 * peak(14.5, 3.5)
    pattern = 15 + np.where(X["weekend"] == 1, weekend, working_day)
    temperature = np.exp(-(((X["temperature_c"] - 23) / 13) ** 2) / 2)
    rain = np.where(X["rain_mm"] > 0, 0.45, 1.0)
    return np.asarray(pattern * temperature * rain)


def generate_data(n_rows: int = 3_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` independent hours; the same seed gives the same table."""
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)
    df = pd.DataFrame(
        {
            "hour": rng.integers(0, 24, n_rows),
            "weekend": rng.binomial(1, 2 / 7, n_rows),
            "temperature_c": rng.normal(15, 8, n_rows).round(1),
            "rain_mm": (rng.binomial(1, 0.2, n_rows) * rng.exponential(3, n_rows)).round(1),
            "wind_kmh": rng.gamma(4, 4, n_rows).round(1),
        }
    )
    df[TARGET] = np.clip(true_mean(df) + rng.normal(0, NOISE_STD, n_rows), 0, None).round()
    return df


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features from the target."""
    return df[FEATURES], df[TARGET]
