"""Tests for data loading, missing-value handling, preprocessing, and leakage prevention."""

import numpy as np
import pandas as pd
import pytest

from src.config import RAW_FEATURE_COLUMNS
from src.data_loader import get_feature_target_split, load_clean_data
from src.feature_engineering import ENGINEERED_FEATURE_COLUMNS, WeatherFeatureEngineer
from src.preprocessing import (
    build_preprocessing_pipeline,
    split_dataset,
    validate_weather_input,
)


def test_load_clean_data_schema():
    df = load_clean_data()
    assert len(df) == 366
    for col in RAW_FEATURE_COLUMNS + ["rainfall"]:
        assert col in df.columns
    assert set(df["rainfall"].unique()) == {0, 1}


def test_missing_value_imputation_uses_training_median_only():
    df = load_clean_data()
    X, y = get_feature_target_split(df)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    pipe = build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)
    X_train_tr = pipe.fit_transform(X_train)
    X_test_tr = pipe.transform(X_test)

    assert X_train_tr.isna().sum().sum() == 0
    assert X_test_tr.isna().sum().sum() == 0
    assert list(X_train_tr.columns) == ENGINEERED_FEATURE_COLUMNS

    # Verify imputer stored training medians, not test medians
    imputer = pipe.named_steps["imputer"].named_transformers_["median_imputer"]
    expected_medians = X_train[RAW_FEATURE_COLUMNS].median().to_numpy()
    np.testing.assert_allclose(imputer.statistics_, expected_medians)


def test_feature_engineering_transformer_is_cloneable_and_accurate():
    from sklearn.base import clone

    fe = WeatherFeatureEngineer()
    cloned = clone(fe)
    sample = pd.DataFrame(
        [
            {
                "pressure": 1015.0,
                "maxtemp": 25.0,
                "temparature": 22.0,
                "mintemp": 18.0,
                "dewpoint": 19.0,
                "humidity": 80.0,
                "cloud": 60.0,
                "sunshine": 4.0,
                "winddirection": 90.0,
                "windspeed": 15.0,
            }
        ]
    )
    out = cloned.fit_transform(sample)
    assert out["temp_range"].iloc[0] == pytest.approx(7.0)
    assert out["dewpoint_depression"].iloc[0] == pytest.approx(3.0)
    assert out["cloud_sunshine_ratio"].iloc[0] == pytest.approx(12.0)
    assert out["wind_sin"].iloc[0] == pytest.approx(1.0, abs=1e-6)
    assert out["wind_cos"].iloc[0] == pytest.approx(0.0, abs=1e-6)
    assert "winddirection" not in out.columns


def test_validate_weather_input_rejects_missing_and_invalid_values():
    valid = {
        "pressure": 1015.0,
        "maxtemp": 25.0,
        "temparature": 22.0,
        "mintemp": 18.0,
        "dewpoint": 19.0,
        "humidity": 80.0,
        "cloud": 60.0,
        "sunshine": 4.0,
        "winddirection": 90.0,
        "windspeed": 15.0,
    }
    ordered_df = validate_weather_input(valid)
    assert list(ordered_df.columns) == RAW_FEATURE_COLUMNS

    missing = dict(valid)
    missing.pop("humidity")
    with pytest.raises(ValueError, match="Missing required"):
        validate_weather_input(missing)

    out_of_bounds = dict(valid, humidity=150.0)
    with pytest.raises(ValueError, match="outside valid"):
        validate_weather_input(out_of_bounds)

    bad_temps = dict(valid, maxtemp=10.0, mintemp=20.0)
    with pytest.raises(ValueError, match="maxtemp"):
        validate_weather_input(bad_temps)
