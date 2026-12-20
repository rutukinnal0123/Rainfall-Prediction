"""Data loading and cleaning helpers."""

from pathlib import Path
from typing import Tuple, Union

import pandas as pd

from src.config import DATA_PATH, RAW_FEATURE_COLUMNS, TARGET_COLUMN, TARGET_MAPPING


def load_raw_data(data_path: Union[str, Path] = DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV file without modifying any values."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset not found at: {path}")
    return pd.read_csv(path)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Strip column whitespace, convert numeric columns, and encode rainfall (no=0, yes=1)."""
    cleaned = df.copy()
    cleaned.columns = cleaned.columns.str.strip().str.lower()

    expected = set(RAW_FEATURE_COLUMNS + [TARGET_COLUMN])
    missing = expected - set(cleaned.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")

    for col in RAW_FEATURE_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    if "day" in cleaned.columns:
        cleaned["day"] = pd.to_numeric(cleaned["day"], errors="coerce")

    if not pd.api.types.is_numeric_dtype(cleaned[TARGET_COLUMN]):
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
    """Split cleaned DataFrame into feature matrix X and target y."""
    cols = feature_columns if feature_columns is not None else RAW_FEATURE_COLUMNS
    return df[cols].copy(), df[TARGET_COLUMN].copy()
