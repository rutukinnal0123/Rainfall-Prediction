"""Preprocessing pipelines, stratified splitting, and input validation."""

from typing import Dict, List, Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import FEATURE_BOUNDS, RANDOM_STATE, RAW_FEATURE_COLUMNS, TEST_SIZE
from src.feature_engineering import ENGINEERED_FEATURE_COLUMNS, WeatherFeatureEngineer


def split_dataset(
    X: pd.DataFrame,
    y: pd.Series,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split performed before any preprocessing fits."""
    return train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )


def get_preprocessing_steps(
    use_feature_engineering: bool = True,
    scale_features: bool = True,
    input_columns: List[str] | None = None,
) -> list[tuple[str, object]]:
    """Return ordered preprocessing transformer steps for Pipeline or ImbPipeline.

    Steps:
    1. Column-wise median imputation (fit strictly on training folds).
       Median is chosen because features like windspeed (skew=0.78),
       dewpoint (skew=-1.05), humidity (skew=-1.06), and cloud (skew=-1.08)
       exhibit skewness and mild outliers.
    2. Optional domain feature engineering via WeatherFeatureEngineer.
    3. Optional StandardScaler (required for linear models; optional for trees).
    """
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

    return steps


def build_preprocessing_pipeline(
    use_feature_engineering: bool = True,
    scale_features: bool = True,
    input_columns: List[str] | None = None,
) -> Pipeline:
    """Build a leak-free scikit-learn preprocessing pipeline."""
    return Pipeline(
        get_preprocessing_steps(
            use_feature_engineering=use_feature_engineering,
            scale_features=scale_features,
            input_columns=input_columns,
        )
    )


def validate_weather_input(payload: Dict[str, float]) -> pd.DataFrame:
    """Validate and order a single weather observation dictionary for prediction."""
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
            raise ValueError(
                f"Feature '{col}'={val} is outside valid meteorological bounds [{low}, {high}]."
            )
        validated[col] = val

    if validated["maxtemp"] < validated["mintemp"]:
        raise ValueError(
            f"maxtemp ({validated['maxtemp']}) cannot be lower than mintemp ({validated['mintemp']})."
        )

    return pd.DataFrame([validated], columns=RAW_FEATURE_COLUMNS)
