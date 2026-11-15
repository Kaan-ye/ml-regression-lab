"""Loading the dataset, inspecting its quality and splitting it.

The California Housing data describes **census block groups**, not individual
houses. One row is a small geographic area and the target is the *median* house
value inside that area.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

from .config import DATA_DIR, RANDOM_STATE, TARGET, TEST_SIZE


def load_data(data_home: Path | str = DATA_DIR) -> pd.DataFrame:
    """Download (once) and return the California Housing dataset.

    The file is cached in ``data/`` so later runs work offline. That folder is
    git-ignored: the dataset is never committed to the repository.

    Args:
        data_home: Directory used as the scikit-learn download cache.

    Returns:
        A dataframe with the eight features and the ``MedHouseVal`` target.
    """
    Path(data_home).mkdir(parents=True, exist_ok=True)
    dataset = fetch_california_housing(data_home=str(data_home), as_frame=True)
    return dataset.frame


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Summarise dtypes, missing values, cardinality and value ranges.

    Row counts and the number of duplicated rows are attached as
    ``.attrs["n_rows"]`` and ``.attrs["n_duplicates"]``.

    Args:
        df: Raw dataframe to inspect.

    Returns:
        One row per column of ``df``.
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

    Exploratory analysis, feature choices and hyper-parameters are all decided
    on the training set only. The test set is touched once, at the very end.
    Because the seed is fixed, every model in this repository is evaluated on
    exactly the same rows.

    Args:
        df: Full dataset including the target column.
        target: Name of the target column.
        test_size: Fraction held out for the final evaluation.
        random_state: Seed controlling the shuffle.

    Returns:
        ``(X_train, X_test, y_train, y_test)``.
    """
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
