"""Tests for saved model loading and end-to-end prediction function."""

import pytest

from src.config import RAW_FEATURE_COLUMNS
from src.data_loader import load_clean_data
from src.predict import load_artifacts, predict_rainfall


def test_model_artifacts_load_successfully():
    pipeline, metadata, _ = load_artifacts()
    assert hasattr(pipeline, "predict_proba")
    assert "best_model_name" in metadata
    assert metadata["raw_features"] == RAW_FEATURE_COLUMNS


def test_predict_rainfall_on_real_dataset_samples():
    df = load_clean_data()

    # Row 2 is a heavy cloud / zero sunshine rainy day ('yes' -> 1)
    rain_input = df.iloc[2][RAW_FEATURE_COLUMNS].to_dict()
    rain_res = predict_rainfall(rain_input)
    assert rain_res["prediction"] == 1
    assert rain_res["label"] == "Rainfall"
    assert 0.5 <= rain_res["probability_rain"] <= 1.0
    assert len(rain_res["top_factors"]) > 0

    # Row 7 is a low cloud / high sunshine dry day ('no' -> 0)
    dry_input = df.iloc[7][RAW_FEATURE_COLUMNS].to_dict()
    dry_res = predict_rainfall(dry_input)
    assert dry_res["prediction"] == 0
    assert dry_res["label"] == "No Rainfall"
    assert 0.0 <= dry_res["probability_rain"] < 0.5


def test_predict_rainfall_handles_invalid_inputs():
    with pytest.raises(ValueError):
        predict_rainfall({"pressure": 1015.0})

    with pytest.raises(TypeError):
        predict_rainfall([1015.0, 25.0])  # type: ignore[arg-type]
