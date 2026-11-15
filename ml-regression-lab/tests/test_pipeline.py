"""Veri indirmeden çalışan testler: sentetik, California Housing'e benzer bir tablo kullanır."""

import numpy as np
import pandas as pd
import pytest

from src.data import TARGET, data_quality_report, split_data
from src.evaluate import evaluate_on_test, regression_metrics, residual_summary
from src.train import build_experiments, coefficient_table, cross_validate_experiments, fit_experiments

FEATURES = ["MedInc", "HouseAge", "AveRooms", "AveBedrms", "Population", "AveOccup", "Latitude", "Longitude"]


@pytest.fixture
def fake_housing():
    rng = np.random.default_rng(42)
    n = 600
    df = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    df[TARGET] = 2.0 + 0.8 * df["MedInc"] - 0.3 * df["Latitude"] + rng.normal(scale=0.3, size=n)
    return df


def test_split_sizes_and_no_overlap(fake_housing):
    X_train, X_test, y_train, y_test = split_data(fake_housing)
    assert len(X_test) == pytest.approx(0.2 * len(fake_housing), abs=1)
    assert set(X_train.index).isdisjoint(X_test.index)
    assert TARGET not in X_train.columns


def test_split_is_reproducible(fake_housing):
    a = split_data(fake_housing)[1].index
    b = split_data(fake_housing)[1].index
    assert a.equals(b)


def test_quality_report(fake_housing):
    df = fake_housing.copy()
    df.loc[0, "MedInc"] = np.nan
    df = pd.concat([df, df.iloc[[5]]])
    report = data_quality_report(df)
    assert report.loc["MedInc", "n_missing"] == 1
    assert report.attrs["n_duplicates"] == 1


def test_regression_metrics_known_values():
    m = regression_metrics([1.0, 2.0, 3.0], [1.0, 2.0, 5.0])
    assert m["mae"] == pytest.approx(2 / 3)
    assert m["rmse"] == pytest.approx(np.sqrt(4 / 3))
    assert m["r2"] == pytest.approx(1 - 4 / 2)  # R² negatif olabilir


def test_models_beat_baseline(fake_housing):
    X_train, X_test, y_train, y_test = split_data(fake_housing)
    experiments = build_experiments(FEATURES)
    cv = cross_validate_experiments(experiments, X_train, y_train, n_splits=3)
    fitted = fit_experiments(experiments, X_train, y_train)
    test, preds = evaluate_on_test(fitted, experiments, X_test, y_test)

    by = test.set_index("model")
    assert by.loc["baseline_mean", "test_r2"] < 0.05
    assert by.loc["simple_linear_MedInc", "test_mae"] < by.loc["baseline_mean", "test_mae"]
    assert by.loc["multiple_linear", "test_mae"] < by.loc["simple_linear_MedInc", "test_mae"]
    assert set(cv["model"]) == set(test["model"])

    coefs = coefficient_table(fitted["multiple_linear"], FEATURES)
    assert coefs.loc[0, "feature"] == "MedInc"

    summary = residual_summary(y_test, preds["multiple_linear"])
    assert summary["count"].sum() == len(y_test)
