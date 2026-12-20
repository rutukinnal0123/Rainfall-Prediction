"""Leak-free preprocessing pipeline, train/test split, and input validation."""

from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_BOUNDS, RANDOM_STATE, RAW_FEATURE_COLUMNS, TEST_SIZE
from src.feature_engineering import WeatherFeatureEngineer


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified 80/20 train-test split performed before fitting any preprocessing."""
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)


def build_preprocessing_pipeline(
    use_feature_engineering: bool = True,
    scale_features: bool = True,
    input_columns: List[str] | None = None,
) -> Pipeline:
    """Build a reusable scikit-learn preprocessing pipeline (median imputer -> features -> scaler)."""
    cols = list(input_columns) if input_columns is not None else list(RAW_FEATURE_COLUMNS)

    num_imputer = ColumnTransformer(
        transformers=[("median_imputer", SimpleImputer(strategy="median"), cols)],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    num_imputer.set_output(transform="pandas")

    steps: list[tuple[str, object]] = [("imputer", num_imputer)]

    if use_feature_engineering:
        steps.append(
            (
                "feature_engineering",
                WeatherFeatureEngineer(input_columns=tuple(cols), drop_winddirection=True),
            )
        )

    if scale_features:
        scaler = StandardScaler()
        scaler.set_output(transform="pandas")
        steps.append(("scaler", scaler))

    return Pipeline(steps)


def validate_weather_input(payload: Dict[str, float]) -> pd.DataFrame:
    """Validate and order a single weather dictionary into a 1-row DataFrame."""
    if not isinstance(payload, dict):
        raise TypeError("Weather input must be a dictionary of feature values.")

    normalized = {str(k).strip().lower(): v for k, v in payload.items()}

    missing = [col for col in RAW_FEATURE_COLUMNS if col not in normalized]
    if missing:
        raise ValueError(f"Missing required weather features: {missing}")

    validated: Dict[str, float] = {}
    for col in RAW_FEATURE_COLUMNS:
        raw_val = normalized[col]
        if raw_val is None or pd.isna(raw_val):
            raise ValueError(f"Feature '{col}' cannot be null or NaN.")
        try:
            val = float(raw_val)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Feature '{col}' must be numeric, got {raw_val!r}.") from exc

        low, high = FEATURE_BOUNDS[col]
        if not (low <= val <= high):
            raise ValueError(f"Feature '{col}'={val} is outside valid range [{low}, {high}].")
        validated[col] = val

    if validated["maxtemp"] < validated["mintemp"]:
        raise ValueError(
            f"maxtemp ({validated['maxtemp']}) cannot be lower than mintemp ({validated['mintemp']})."
        )

    return pd.DataFrame([validated], columns=RAW_FEATURE_COLUMNS)
