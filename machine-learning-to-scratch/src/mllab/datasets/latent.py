"""Synthetic tables with many columns and a simple hidden structure.

One generator for each dimensionality reduction study.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

# Test scores: twelve columns driven by three hidden abilities (PCA) --------------

ABILITIES = ["verbal", "numerical", "spatial"]
#: How strongly each test depends on each ability.
SCORE_WEIGHTS = pd.DataFrame(
    [
        [0.9, 0.0, 0.0], [0.8, 0.1, 0.0], [0.8, 0.0, 0.1], [0.7, 0.2, 0.0],
        [0.0, 0.9, 0.0], [0.1, 0.8, 0.0], [0.0, 0.8, 0.2], [0.2, 0.7, 0.0],
        [0.0, 0.0, 0.9], [0.0, 0.1, 0.8], [0.1, 0.0, 0.8], [0.0, 0.2, 0.7],
    ],
    index=[
        "vocabulary", "reading", "grammar", "essay", "algebra", "arithmetic", "geometry",
        "word_problems", "rotation", "maps", "puzzles", "memory_ms",
    ],
    columns=ABILITIES,
)


def scores(n_rows: int = 500, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Twelve test results per person plus the three hidden abilities.

    ``memory_ms`` is measured in milliseconds, so its variance is far larger than
    that of the other tests, which are scored in points.
    """
    rng = np.random.default_rng(seed)
    # Abilities are uncorrelated and get different overall weight in the population.
    abilities = rng.normal(size=(n_rows, 3)) * [1.2, 1.0, 0.8]
    values = abilities @ SCORE_WEIGHTS.to_numpy().T + rng.normal(0, 0.45, (n_rows, 12))
    df = pd.DataFrame(50 + 10 * values, columns=SCORE_WEIGHTS.index)
    df["memory_ms"] = 900 + 200 * values[:, -1]
    df = df.round(2)
    for j, name in enumerate(ABILITIES):
        df[f"true_{name}"] = abilities[:, j].round(4)
    return df


# Grains: the classes differ along directions with little variance (LDA) -----------

GRAIN_FEATURES = ["length", "width", "height", "mass", "gloss", "groove"]
VARIETIES = ["amber", "dune", "frost"]
GRAIN_MEANS = np.array(
    [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.7, -0.7, 0.0, 0.0, 0.5, 0.0], [0.0, 0.6, -0.6, 0.0, 0.0, 0.7]]
)


def grain_covariance() -> np.ndarray:
    """Shared covariance: overall grain size moves the first four columns together."""
    size = np.array([1.0, 1.0, 1.0, 1.0, 0.0, 0.0])
    return 4.0 * np.outer(size, size) + 0.16 * np.eye(6)


def grains(n_rows: int = 600, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Grains of three varieties described by six standard-unit measurements."""
    rng = np.random.default_rng(seed)
    group = rng.integers(3, size=n_rows)
    noise = rng.multivariate_normal(np.zeros(6), grain_covariance(), n_rows)
    df = pd.DataFrame(GRAIN_MEANS[group] + noise, columns=GRAIN_FEATURES).round(3)
    df["variety"] = np.array(VARIETIES, dtype=object)[group]
    return df


def best_grain_rule(X: pd.DataFrame) -> np.ndarray:
    """Most likely variety when the true means and covariance are known."""
    weights = np.linalg.solve(grain_covariance(), GRAIN_MEANS.T)
    score = X[GRAIN_FEATURES].to_numpy() @ weights - 0.5 * np.sum(GRAIN_MEANS.T * weights, axis=0)
    return np.array(VARIETIES, dtype=object)[score.argmax(axis=1)]


# Sounds: curved groups inside 30 columns (t-SNE) -----------------------------------

N_SOUND_GROUPS = 8
N_SOUND_FEATURES = 30


def sounds(n_rows: int = 800, seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Recordings from eight sources; each source traces a curve in 30 dimensions."""
    shape = np.random.default_rng(0)  # the curves stay the same for every seed
    centres = shape.normal(0, 1.0, (N_SOUND_GROUPS, N_SOUND_FEATURES))
    first = shape.normal(0, 1.0, (N_SOUND_GROUPS, N_SOUND_FEATURES))
    second = shape.normal(0, 1.0, (N_SOUND_GROUPS, N_SOUND_FEATURES))
    rng = np.random.default_rng(seed)
    group = rng.integers(N_SOUND_GROUPS, size=n_rows)
    t = rng.uniform(-1.5, 1.5, (n_rows, 1))
    values = centres[group] + np.sin(2 * t) * first[group] + np.cos(2 * t) * second[group]
    values += rng.normal(0, 0.35, values.shape)
    df = pd.DataFrame(values, columns=[f"band_{i:02d}" for i in range(1, N_SOUND_FEATURES + 1)])
    df = df.round(3)
    df["source"] = [f"source {g + 1}" for g in group]
    return df


GENERATORS = {"scores": scores, "grains": grains, "sounds": sounds}


def load_data(name: str) -> pd.DataFrame:
    """Read one bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_DIR / f"synthetic_{name}.csv")
