"""Synthetic 12 x 12 images of the digits 0 to 9.

Each image starts from a hand-written 5 x 7 pattern that is moved to a random place,
drawn with random brightness, partly erased and covered with noise.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from ..config import DATA_DIR, RANDOM_STATE

DATA_PATH = DATA_DIR / "synthetic_digits.csv"
TARGET: str = "digit"
SIZE: int = 12
#: Pixels are stored as whole numbers from 0 (black) to 15 (white).
MAX_PIXEL: int = 15

_PATTERNS = """
.###. ..#.. .###. ####. ...#. ##### .###. ##### .###. .###.
#...# .##.. #...# ....# ..##. #.... #.... ....# #...# #...#
#...# ..#.. ....# ....# .#.#. ####. #.... ...#. #...# #...#
#...# ..#.. ...#. .###. #..#. ....# ####. ..#.. .###. .####
#...# ..#.. ..#.. ....# ##### ....# #...# .#... #...# ....#
#...# ..#.. .#... ....# ...#. ....# #...# .#... #...# ....#
.###. .###. ##### ####. ...#. ####. .###. .#... .###. .###.
"""


def patterns() -> np.ndarray:
    """The ten clean patterns as an array of shape ``(10, 7, 5)``."""
    rows = [line.split() for line in _PATTERNS.strip().splitlines()]
    return np.array([[[c == "#" for c in row[d]] for row in rows] for d in range(10)], dtype=float)


def generate_data(n_rows: int = 2_000, seed: int = RANDOM_STATE, shift: int = 1) -> pd.DataFrame:
    """Simulate ``n_rows`` images.

    Args:
        n_rows: Number of images.
        seed: Seed of the random generator; the same seed gives the same table.
        shift: Largest movement away from the centre, in pixels.

    Returns:
        A dataframe with 144 pixel columns and the ``digit`` target.
    """
    if n_rows <= 0:
        raise ValueError("n_rows must be positive")
    if not 0 <= shift <= 2:
        raise ValueError("shift must be 0, 1 or 2")
    rng = np.random.default_rng(seed)
    digit = rng.integers(10, size=n_rows)
    images = np.zeros((n_rows, SIZE, SIZE))
    clean = patterns()
    top = 2 + rng.integers(-shift, shift + 1, n_rows)
    left = 3 + rng.integers(-shift, shift + 1, n_rows)
    for i in range(n_rows):
        drawn = clean[digit[i]] * (rng.random((7, 5)) > 0.08)
        images[i, top[i] : top[i] + 7, left[i] : left[i] + 5] = drawn * rng.uniform(0.6, 1.0)
    images += rng.normal(0, 0.22, images.shape)
    pixels = np.clip(images * MAX_PIXEL, 0, MAX_PIXEL).round().astype(int)
    df = pd.DataFrame(
        pixels.reshape(n_rows, -1),
        columns=[f"p{r:02d}_{c:02d}" for r in range(SIZE) for c in range(SIZE)],
    )
    df[TARGET] = digit
    return df


def load_data() -> pd.DataFrame:
    """Read the bundled CSV written by ``scripts/generate_data.py``."""
    return pd.read_csv(DATA_PATH)


def split_xy(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Pixels scaled to the range 0 to 1, and the digit."""
    return df.drop(columns=[TARGET]) / MAX_PIXEL, df[TARGET]
