"""Veri yükleme, kalite kontrolü ve eğitim/test bölmesi."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
REPORTS_DIR = PROJECT_ROOT / "reports"

TARGET = "MedHouseVal"  # Blok grubundaki medyan konut değeri (birim: 100.000 USD)
RANDOM_STATE = 42
TEST_SIZE = 0.2


def load_data(data_home: Path | str = DATA_DIR) -> pd.DataFrame:
    """California Housing veri setini indirir (ilk seferde) ve DataFrame döndürür.

    Her satır tek bir ev değil, bir nüfus sayımı blok grubudur.
    """
    dataset = fetch_california_housing(data_home=str(data_home), as_frame=True)
    return dataset.frame


def data_quality_report(df: pd.DataFrame) -> pd.DataFrame:
    """Her sütun için tip, eksik değer, benzersiz değer sayısı ve değer aralığı."""
    report = pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "n_missing": df.isna().sum(),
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
):
    """Test setini en başta ayırır. Tüm deneyler aynı bölmeyi kullanır.

    Returns:
        X_train, X_test, y_train, y_test
    """
    X = df.drop(columns=[target])
    y = df[target]
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
