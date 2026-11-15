"""Shared test fixtures.

The tests never download the dataset: they run on a small synthetic frame with
the same shape and column names. That keeps the suite fast and lets continuous
integration run without network access.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.config import TARGET  # noqa: E402

FEATURES = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]


@pytest.fixture
def feature_names():
    """Column names of the real dataset."""
    return list(FEATURES)


@pytest.fixture
def housing_like():
    """A synthetic stand-in where the target depends on two known features."""
    rng = np.random.default_rng(42)
    n_rows = 600
    df = pd.DataFrame(rng.normal(size=(n_rows, len(FEATURES))), columns=FEATURES)
    df[TARGET] = (
        2.0 + 0.8 * df["MedInc"] - 0.3 * df["Latitude"] + rng.normal(scale=0.3, size=n_rows)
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
