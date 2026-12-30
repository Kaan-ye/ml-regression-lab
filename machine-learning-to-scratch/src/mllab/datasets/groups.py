"""Synthetic datasets with known hidden groups, one for each clustering study.

Every generator returns the measurements and the true group of each row. The group is
used only to judge a clustering afterwards, never to fit it.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import multivariate_normal

from ..config import DATA_DIR, RANDOM_STATE

GROUP: str = "true_group"

# Customers: round, well separated groups on very different scales (K-Means) -----

CUSTOMER_FEATURES = ["visits_per_month", "basket_usd", "online_share", "discount_share"]
CUSTOMER_CENTRES = pd.DataFrame(
    [[12, 25, 0.15, 0.20], [3, 140, 0.25, 0.10], [6, 60, 0.80, 0.30], [4, 35, 0.40, 0.75]],
    index=["regulars", "big spenders", "online", "bargain hunters"],
    columns=CUSTOMER_FEATURES,
    dtype=float,
)
CUSTOMER_SPREAD = np.array([2.5, 25.0, 0.16, 0.13])
CUSTOMER_SHARES = [0.35, 0.15, 0.30, 0.20]


def customers(n_rows: int = 1_000, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Shoppers from four segments."""
    rng = np.random.default_rng(seed)
    group = rng.choice(len(CUSTOMER_CENTRES), size=n_rows, p=CUSTOMER_SHARES)
    values = CUSTOMER_CENTRES.to_numpy()[group] + rng.normal(0, CUSTOMER_SPREAD, (n_rows, 4))
    df = pd.DataFrame(np.clip(values, 0, [40, 400, 1, 1]), columns=CUSTOMER_FEATURES).round(3)
    df[GROUP] = CUSTOMER_CENTRES.index.to_numpy(dtype=object)[group]
    return df


# Leaves: groups inside groups (hierarchical clustering) --------------------------

LEAF_FEATURES = ["length_cm", "width_cm", "thickness_mm", "stem_cm", "veins", "gloss"]
SPECIES_PER_FAMILY = {"A": 2, "B": 3, "C": 2}


def leaves(rows_per_species: int = 20, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Leaves of seven fictional species that belong to three families."""
    rng = np.random.default_rng(seed)
    # Fixed centres: families lie far apart, species of one family close together.
    family_centre = {
        "A": np.array([6.0, 3.0, 0.3, 1.0, 5.0, 2.0]),
        "B": np.array([12.0, 6.0, 0.6, 3.0, 11.0, 4.0]),
        "C": np.array([5.0, 8.0, 1.2, 5.0, 8.0, 8.0]),
    }
    unit = np.array([1.0, 0.8, 0.12, 0.6, 1.0, 0.9])
    offsets = np.array([[1, -1, 1, 1, -1, 1], [-1, 1, -1, 1, 1, -1], [1, 1, 1, -1, 1, 1]]) * 1.1
    frames = []
    for family, count in SPECIES_PER_FAMILY.items():
        for species in range(count):
            centre = family_centre[family] + offsets[species] * unit
            values = centre + rng.normal(0, 0.8 * unit, (rows_per_species, len(unit)))
            frame = pd.DataFrame(np.clip(values, 0.05, None), columns=LEAF_FEATURES).round(3)
            frames.append(frame.assign(family=family, **{GROUP: f"{family}{species + 1}"}))
    return pd.concat(frames, ignore_index=True)


# Deliveries: curved dense areas and scattered noise (DBSCAN) ----------------------

DELIVERY_FEATURES = ["x_km", "y_km"]


def deliveries(n_rows: int = 900, noise_share: float = 0.1, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Delivery addresses along a ring road, inside it, along a river, and scattered."""
    rng = np.random.default_rng(seed)
    n_noise = int(n_rows * noise_share)
    n_ring, n_centre = int(n_rows * 0.35), int(n_rows * 0.2)
    n_river = n_rows - n_noise - n_ring - n_centre
    angle = rng.uniform(0, 2 * np.pi, n_ring)
    ring = np.column_stack([4 + 2.6 * np.cos(angle), 6 + 2.6 * np.sin(angle)])
    centre = np.tile([4.0, 6.0], (n_centre, 1)) + rng.normal(0, 0.35, (n_centre, 2))
    x = rng.uniform(1, 13, n_river)
    river = np.column_stack([x, 1.6 + 0.8 * np.sin(x)])
    points = np.vstack(
        [ring + rng.normal(0, 0.15, ring.shape), centre, river + rng.normal(0, 0.15, river.shape),
         rng.uniform([0, 0], [14, 10], (n_noise, 2))]
    )
    df = pd.DataFrame(points, columns=DELIVERY_FEATURES).round(3)
    df[GROUP] = np.repeat(["ring road", "centre", "river", "noise"], [n_ring, n_centre, n_river, n_noise])
    return df.sample(frac=1, random_state=seed).reset_index(drop=True)


# Crystals: overlapping, tilted ellipses (Gaussian mixture) -------------------------

CRYSTAL_FEATURES = ["length_mm", "width_mm"]
CRYSTAL_SHARES = np.array([0.5, 0.3, 0.2])
CRYSTAL_MEANS = np.array([[10.0, 5.0], [12.0, 4.6], [12.0, 8.5]])
CRYSTAL_COVARIANCES = np.array(
    [[[4.0, 1.7], [1.7, 0.9]], [[3.0, 1.3], [1.3, 0.7]], [[0.4, 0.0], [0.0, 0.4]]]
)
CRYSTAL_NAMES = ["alpha", "beta", "gamma"]


def crystals(n_rows: int = 1_200, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Crystals of three types whose sizes form stretched, overlapping clouds."""
    rng = np.random.default_rng(seed)
    group = rng.choice(3, size=n_rows, p=CRYSTAL_SHARES)
    factors = np.linalg.cholesky(CRYSTAL_COVARIANCES)
    noise = np.einsum("nij,nj->ni", factors[group], rng.normal(size=(n_rows, 2)))
    df = pd.DataFrame(CRYSTAL_MEANS[group] + noise, columns=CRYSTAL_FEATURES).round(3)
    df[GROUP] = np.array(CRYSTAL_NAMES, dtype=object)[group]
    return df


def crystal_probabilities(X: pd.DataFrame) -> np.ndarray:
    """True probability of each crystal type, in the order of ``CRYSTAL_NAMES``."""
    density = np.column_stack(
        [
            share * multivariate_normal(mean, covariance).pdf(X[CRYSTAL_FEATURES])
            for share, mean, covariance in zip(
                CRYSTAL_SHARES, CRYSTAL_MEANS, CRYSTAL_COVARIANCES, strict=True
            )
        ]
    )
    return density / density.sum(axis=1, keepdims=True)


GENERATORS = {
    "customers": customers, "leaves": leaves, "deliveries": deliveries, "crystals": crystals,
}


def load_data(name: str) -> pd.DataFrame:
    """Read one bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_DIR / f"synthetic_{name}.csv")
