"""The housing generator must be reproducible and contain the documented properties."""

import numpy as np
import pandas as pd
import pytest

from mllab.datasets.housing import (
    CITY_CENTRES,
    FEATURE_DESCRIPTIONS,
    TARGET,
    TARGET_CAP,
    generate_data,
    load_data,
    location_premium,
)


def test_bundled_data_matches_generator():
    pd.testing.assert_frame_equal(load_data(), generate_data())


def test_schema_and_quality():
    df = generate_data(500)
    assert list(df.columns) == [*FEATURE_DESCRIPTIONS, TARGET]
    assert len(df) == 500
    assert not df.isna().any().any()


def test_seed_controls_the_data():
    assert not generate_data(200, seed=1).equals(generate_data(200, seed=2))


def test_target_is_capped():
    df = generate_data()
    assert df[TARGET].max() == TARGET_CAP
    assert 0.005 < (df[TARGET] == TARGET_CAP).mean() < 0.05


def test_rooms_and_bedrooms_are_strongly_correlated():
    df = generate_data()
    assert df["avg_rooms"].corr(df["avg_bedrooms"]) > 0.9


def test_location_premium_peaks_at_city_centres():
    for x, y in CITY_CENTRES:
        assert location_premium(x, y) > location_premium(x + 10, y)
    np.testing.assert_allclose(location_premium(1_000, 1_000), 0, atol=1e-9)


def test_invalid_row_count_is_rejected():
    with pytest.raises(ValueError, match="positive"):
        generate_data(0)
