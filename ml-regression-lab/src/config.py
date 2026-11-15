"""Project-wide configuration.

Every experiment imports these constants so that all models are compared on
exactly the same data split and with the same metrics.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[1]
DATA_DIR: Path = PROJECT_ROOT / "data"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"
FIGURES_DIR: Path = REPORTS_DIR / "figures"

#: Name of the target column: median house value of a block group, in $100,000s.
TARGET: str = "MedHouseVal"

#: Single feature used for the simple (one-variable) regression.
SIMPLE_FEATURE: str = "MedInc"

#: Fixed seed so that every run — and every model — sees the identical split.
RANDOM_STATE: int = 42

#: Fraction of the data held out for the final evaluation.
TEST_SIZE: float = 0.2

#: Number of folds used for model selection inside the training set.
N_SPLITS: int = 5

#: Target values are capped at this value in the source data (see notebook 01).
TARGET_CAP: float = 5.00001

#: Human-readable units, used in plot labels and in the README.
TARGET_UNIT: str = "$100,000s"

FEATURE_DESCRIPTIONS: dict[str, str] = {
    "MedInc": "Median income in the block group (in $10,000s)",
    "HouseAge": "Median age of the houses in the block group (years)",
    "AveRooms": "Average number of rooms per household",
    "AveBedrms": "Average number of bedrooms per household",
    "Population": "Block group population",
    "AveOccup": "Average number of household members",
    "Latitude": "Block group latitude",
    "Longitude": "Block group longitude",
}
