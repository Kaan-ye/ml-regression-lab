"""Reproducible simulation, not atmospheric observations."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def generate_data(seed=42, noise_std=0.6):
    """300 monthly observations; time t is years since January 2000."""
    if noise_std < 0:
        raise ValueError("noise_std must be nonnegative")
    months = np.arange(300)
    t = months / 12
    trend = 370 + 1.5*t + 0.025*t**2
    seasonal = 3*np.sin(2*np.pi*t) + 1.2*np.cos(2*np.pi*t)
    noise = np.random.default_rng(seed).normal(0, noise_std, len(t))
    observations = pd.DataFrame({"date": pd.date_range("2000-01-01", periods=300, freq="MS"),
                                 "month_index": months, "co2_ppm": trend+seasonal+noise})
    truth = pd.DataFrame({"date": observations.date, "trend_ppm": trend,
                          "seasonal_ppm": seasonal, "noise_ppm": noise})
    return observations, truth


def load_data():
    """Read bundled CSV; never downloads anything."""
    return pd.read_csv(ROOT / "data/synthetic_co2.csv", parse_dates=["date"])


def split_data(df):
    """2000–2019 training; 2020–2024 untouched holdout."""
    return df.loc[df.date < "2020-01-01"].copy(), df.loc[df.date >= "2020-01-01"].copy()
