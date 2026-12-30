"""Paths and constants shared by every study in the repository."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
REPORTS_DIR: Path = PROJECT_ROOT / "reports"

#: Fixed seed so that every run, and every model, sees identical data and splits.
RANDOM_STATE: int = 42

#: Fraction of the rows held out for the final evaluation.
TEST_SIZE: float = 0.2

#: Number of folds used for model comparison inside the training set.
N_SPLITS: int = 5
