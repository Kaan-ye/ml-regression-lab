"""Synthetic neighbourhood housing data for a fictional region.

One row is a **neighbourhood**, not a house, and the target is the median house
value inside it. The region, its two city centres and every number are invented.

The generator deliberately contains properties that make linear regression
interesting: skewed features, two strongly correlated predictors, a non-linear
location effect, noise that grows with income, and a capped target.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from ..config import DATA_DIR, RANDOM_STATE, TEST_SIZE

DATA_PATH = DATA_DIR / "synthetic_housing.csv"

TARGET: str = "median_house_value"
TARGET_UNIT: str = "$100,000s"
#: Values above this are recorded as exactly this value.
TARGET_CAP: float = 5.0
#: Feature used for the one-variable regression.
SIMPLE_FEATURE: str = "median_income"

#: Fictional city centres as (x_km, y_km) on a 120 x 80 km map.
CITY_CENTRES: tuple[tuple[float, float], ...] = ((45.0, 28.0), (78.0, 55.0))

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "median_income": "Median household income (in $10,000s)",
    "house_age": "Median age of the houses (years, recorded up to 52)",
    "avg_rooms": "Average number of rooms per household",
    "avg_bedrooms": "Average number of bedrooms per household",
    "population": "Neighbourhood population",
    "avg_occupancy": "Average number of household members",
    "x_km": "East-west position on the fictional map (km)",
    "y_km": "North-south position on the fictional map (km)",
}

#: Direct effects used by the generator, per unit of each feature.
TRUE_EFFECTS: dict[str, float] = {
    "median_income": 0.46,
    "house_age": 0.008,
    "avg_rooms": -0.06,
    "avg_bedrooms": 0.30,
    "population": 0.0,
    "avg_occupancy": -0.12,
}


def location_premium(x_km, y_km) -> np.ndarray:
    """Extra value from being close to a city centre; fades with distance."""
    x_km, y_km = np.asarray(x_km, dtype=float), np.asarray(y_km, dtype=float)
    premium = np.zeros_like(x_km)
    for centre_x, centre_y in CITY_CENTRES:
        distance = np.hypot(x_km - centre_x, y_km - centre_y)
        premium += 1.6 * np.exp(-distance / 12.0)
    return premium


def generate_data(n_rows: int = 6_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Simulate ``n_rows`` neighbourhoods.

    Args:
        n_rows: Number of neighbourhoods.
        seed: Seed of the random generator; the same seed gives the same table.

    Returns:
        A dataframe with eight features and the ``median_house_value`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    rng = np.random.default_rng(seed)

    # 60% of neighbourhoods cluster around a city, the rest are spread out.
    urban = rng.random(n_rows) < 0.6
    centre = np.asarray(CITY_CENTRES)[rng.integers(len(CITY_CENTRES), size=n_rows)]
    x_km = np.where(urban, centre[:, 0] + rng.normal(0, 11, n_rows), rng.uniform(0, 120, n_rows))
    y_km = np.where(urban, centre[:, 1] + rng.normal(0, 9, n_rows), rng.uniform(0, 80, n_rows))
    x_km, y_km = np.clip(x_km, 0, 120), np.clip(y_km, 0, 80)

    income = np.clip(rng.lognormal(1.25, 0.42, n_rows), 0.5, 15.0)
    house_age = np.clip(rng.normal(30, 14, n_rows), 1, 52)

    # A small share of holiday areas has few households, hence extreme ratios.
    holiday = rng.random(n_rows) < 0.01
    rooms = 4.2 + 0.28 * income + rng.normal(0, 0.7, n_rows)
    rooms = np.clip(rooms, 1.5, None) * np.where(holiday, rng.uniform(2, 6, n_rows), 1.0)
    bedrooms = rooms * np.clip(rng.normal(0.2, 0.012, n_rows), 0.12, None)
    population = np.round(rng.lognormal(7.0, 0.65, n_rows)) + 3
    occupancy = 1.0 + rng.lognormal(0.6, 0.3, n_rows)

    features = pd.DataFrame(
        {
            "median_income": income,
            "house_age": house_age.round(),
            "avg_rooms": rooms,
            "avg_bedrooms": bedrooms,
            "population": population,
            "avg_occupancy": occupancy,
            "x_km": x_km,
            "y_km": y_km,
        }
    ).round(4)

    signal = sum(effect * features[name] for name, effect in TRUE_EFFECTS.items())
    noise = rng.normal(0, 0.12 + 0.09 * income)
    value = 0.1 + signal + location_premium(features["x_km"], features["y_km"]) + noise
    features[TARGET] = np.clip(value, 0.15, TARGET_CAP).round(4)
    return features


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise dtypes, missing values, cardinality and value ranges.

    Row counts and the number of duplicated rows are attached as
    ``.attrs["n_rows"]`` and ``.attrs["n_duplicates"]``.
    """
    report = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
            "pct_missing": (df.isna().mean() * 100).round(2),
            "n_unique": df.nunique(),
            "min": df.min(numeric_only=True),
            "median": df.median(numeric_only=True),
            "max": df.max(numeric_only=True),
        }
    )
    report.attrs["n_rows"] = len(df)
    report.attrs["n_duplicates"] = int(df.duplicated().sum())
    return report


def split_data(
    df: pd.DataFrame,
    target: str = TARGET,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Hold out the test set before anything else happens.

    The seed is fixed, so every model is evaluated on exactly the same rows.

    Returns:
        ``(X_train, X_test, y_train, y_test)``.
    """
    return train_test_split(
        df.drop(columns=[target]), df[target], test_size=test_size, random_state=random_state
    )
