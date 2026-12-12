"""Data loading and schema normalization utilities."""

from pathlib import Path
from typing import Tuple, Union

import pandas as pd

from src.config import DATA_PATH, RAW_FEATURE_COLUMNS, TARGET_COLUMN, TARGET_MAPPING


def load_raw_data(data_path: Union[str, Path] = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV dataset without modifying column names or values."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize header whitespace, coerce numeric types, and encode target.

    Preserves the original observations without dropping features or imputing
    values so that imputation happens strictly inside training/CV pipelines.
    """
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip().str.lower()

    expected_cols = set(RAW_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing_cols = expected_cols - set(cleaned.columns)
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing_cols)}")

    for col in RAW_FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "day" in cleaned.columns:
        cleaned["day"] = pd.to_numeric(cleaned["day"], errors="coerce")

    if cleaned[TARGET_COLUMN].dtype == object or str(cleaned[TARGET_COLUMN].dtype) == "string":
        cleaned[TARGET_COLUMN] = (
            cleaned[TARGET_COLUMN].astype(str).str.strip().str.lower().map(TARGET_MAPPING)
        )
    cleaned = cleaned.dropna(subset=[TARGET_COLUMN]).copy()
    cleaned[TARGET_COLUMN] = cleaned[TARGET_COLUMN].astype(int)
    return cleaned


def load_clean_data(data_path: Union[str, Path] = DATA_PATH) -> pd.DataFrame:
    """Load and clean the rainfall dataset."""
    return clean_dataset(load_raw_data(data_path))


def get_feature_target_split(
    df: pd.DataFrame,
    feature_columns: list[str] | None = None,
) -> Tuple[pd.DataFrame, pd.Series]:
    """Return feature matrix X and target series y."""
    cols = feature_columns if feature_columns is not None else RAW_FEATURE_COLUMNS
    X = df[cols].copy()
    y = df[TARGET_COLUMN].copy()
    return X, y
