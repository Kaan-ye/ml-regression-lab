"""Shared test fixtures.

Pipeline tests run on a small frame with known coefficients and the same column
names as the housing data, which keeps them fast and easy to reason about.
"""

import numpy as np
import pandas as pd
import pytest

from mllab.datasets.housing import TARGET  # noqa: E402

FEATURES = [
    "median_income",
    "house_age",
    "avg_rooms",
    "avg_bedrooms",
    "population",
    "avg_occupancy",
    "y_km",
    "x_km",
]


@pytest.fixture
def feature_names():
    """Feature names of the housing dataset."""
    return list(FEATURES)


@pytest.fixture
def housing_like():
    """A synthetic stand-in where the target depends on two known features."""
    rng = np.random.default_rng(42)
    n_rows = 600
    df = pd.DataFrame(rng.normal(size=(n_rows, len(FEATURES))), columns=FEATURES)
    df[TARGET] = (
        2.0 + 0.8 * df["median_income"] - 0.3 * df["y_km"] + rng.normal(scale=0.3, size=n_rows)
    )
    return df


@pytest.fixture
def linear_data():
    """A well-behaved regression problem with known coefficients."""
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 3))
    true_coefficients = np.array([2.0, -1.0, 0.5])
    y = 3.0 + X @ true_coefficients + rng.normal(scale=0.1, size=500)
    return X, y, true_coefficients
