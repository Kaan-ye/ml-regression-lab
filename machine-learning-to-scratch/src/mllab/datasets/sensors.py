"""Synthetic factory data: product strength measured with groups of similar sensors.

Each process condition (temperature, pressure, ...) is recorded by five sensors
that see nearly the same signal, so features inside a group are strongly
correlated. Three groups affect the product, one does not, and 30 further channels
are pure noise. There are few rows compared with the number of columns.

This is the situation Elastic Net was designed for.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_sensors.csv"
TARGET: str = "product_strength"
SENSORS_PER_GROUP: int = 5
N_NOISE_CHANNELS: int = 30

#: True coefficient of every sensor in a group. Vibration is irrelevant.
GROUP_EFFECTS: dict[str, float] = {
    "temperature": 0.8,
    "pressure": -0.6,
    "flow": 0.4,
    "vibration": 0.0,
}


def true_coefficients() -> pd.Series:
    """The coefficient used by the generator for every feature."""
    effects = {
        f"{group}_{i}": effect
        for group, effect in GROUP_EFFECTS.items()
        for i in range(1, SENSORS_PER_GROUP + 1)
    }
    effects.update({f"channel_{i:02d}": 0.0 for i in range(1, N_NOISE_CHANNELS + 1)})
    return pd.Series(effects, name="true_coefficient")


def generate_data(
    n_rows: int = 120, seed: int = RANDOM_STATE, noise_std: float = 3.0
) -> pd.DataFrame:
    """Simulate ``n_rows`` production batches.

    Args:
        n_rows: Number of batches.
        seed: Seed of the random generator; the same seed gives the same table.
        noise_std: Standard deviation of the noise added to the target.

    Returns:
        A dataframe with 50 sensor features and the ``product_strength`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if noise_std < 0:
        raise ValueError("noise_std must be nonnegative")
    rng = np.random.default_rng(seed)
    columns = {}
    for group in GROUP_EFFECTS:
        condition = rng.normal(size=n_rows)
        for i in range(1, SENSORS_PER_GROUP + 1):
            columns[f"{group}_{i}"] = condition + rng.normal(0, 0.25, n_rows)
    for i in range(1, N_NOISE_CHANNELS + 1):
        columns[f"channel_{i:02d}"] = rng.normal(size=n_rows)
    df = pd.DataFrame(columns).round(4)
    strength = 50 + df.to_numpy() @ true_coefficients().to_numpy()
    df[TARGET] = (strength + rng.normal(0, noise_std, n_rows)).round(4)
    return df


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Separate the features from the target."""
    return df.drop(columns=[TARGET]), df[TARGET]
