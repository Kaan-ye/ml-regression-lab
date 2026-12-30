import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone

from mllab.datasets.co2 import generate_data, load_data, split_data
from mllab.regression.polynomial import compare_cv, make_model, metrics, time_folds


def test_seed_and_schema():
    first, _ = generate_data()
    second, _ = generate_data()
    pd.testing.assert_frame_equal(first, second)
    assert list(first.columns) == ["date", "month_index", "co2_ppm"]
    assert len(first) == 300
    assert first.date.is_unique and first.date.is_monotonic_increasing
    assert not first.isna().any().any()


def test_bundled_data_matches_generator():
    expected, _ = generate_data()
    pd.testing.assert_frame_equal(load_data(), expected)


def test_components_sum_to_target():
    df, truth = generate_data()
    np.testing.assert_allclose(df.co2_ppm, truth.trend_ppm + truth.seasonal_ppm + truth.noise_ppm)


def test_seed_changes_noise_only():
    a, ta = generate_data(1)
    b, tb = generate_data(2)
    np.testing.assert_array_equal(ta.trend_ppm, tb.trend_ppm)
    assert not np.allclose(a.co2_ppm, b.co2_ppm)


def test_negative_noise_rejected():
    with pytest.raises(ValueError):
        generate_data(noise_std=-1)


def test_split_and_folds_never_see_future():
    df, _ = generate_data()
    train, test = split_data(df)
    assert len(train) == 240 and len(test) == 60
    assert train.date.max() < test.date.min()
    for a, b in time_folds(len(train)):
        assert a.max() < b.min()
        assert len(b) == 24
        assert train.date.iloc[b].max() < test.date.min()


def test_scaler_is_fit_only_on_past_fold():
    df, _ = generate_data()
    train, _ = split_data(df)
    a, b = time_folds(len(train))[0]
    model = make_model(2, True).fit(train[["month_index"]].iloc[a], train.co2_ppm.iloc[a])
    expected = model.named_steps["features"].transform(train[["month_index"]].iloc[a]).mean(axis=0)
    np.testing.assert_allclose(model.named_steps["scaler"].mean_, expected)
    assert model.named_steps["scaler"].n_samples_seen_ == len(a)
    assert b.min() == len(a)


def test_noise_free_process_recovered_outside_training():
    df, _ = generate_data(noise_std=0)
    train, test = split_data(df)
    model = make_model(2, True).fit(train[["month_index"]], train.co2_ppm)
    np.testing.assert_allclose(model.predict(test[["month_index"]]), test.co2_ppm, atol=1e-9)


def test_features_clone_and_annual_period():
    model = clone(make_model(3,True))
    features = model.named_steps["features"].fit_transform([[0],[12]])
    assert features.shape == (2,5)
    np.testing.assert_allclose(features[0,-2:],features[1,-2:],atol=1e-12)


def test_cv_uses_training_argument_only():
    df, _ = generate_data()
    train, _ = split_data(df)
    summary, folds = compare_cv(train)
    assert len(summary) == 14 and len(folds) == 56
    assert np.isfinite(summary.cv_rmse).all()
    assert pd.to_datetime(folds.validation_end).max() < pd.Timestamp("2020-01-01")


def test_metrics_hand_calculation():
    scores=metrics([1,2,3],[1,2,5])
    assert scores["mae"] == pytest.approx(2/3)
    assert scores["rmse"] == pytest.approx(np.sqrt(4/3))
    assert scores["r2"] == pytest.approx(-1)
