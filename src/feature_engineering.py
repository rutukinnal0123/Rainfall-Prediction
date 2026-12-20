"""Simple weather feature engineering inside a scikit-learn transformer."""

from typing import Iterable, List

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import RAW_FEATURE_COLUMNS

ENGINEERED_FEATURE_COLUMNS: List[str] = [
    "pressure",
    "maxtemp",
    "temparature",
    "mintemp",
    "dewpoint",
    "humidity",
    "cloud",
    "sunshine",
    "windspeed",
    "temp_range",
    "dewpoint_depression",
    "cloud_sunshine_ratio",
    "wind_sin",
    "wind_cos",
]


class WeatherFeatureEngineer(BaseEstimator, TransformerMixin):
    """Add domain weather features from daily measurements.

    - temp_range: maxtemp - mintemp
    - dewpoint_depression: temparature - dewpoint
    - cloud_sunshine_ratio: cloud / (sunshine + 1.0)
    - wind_sin, wind_cos: cyclical angle encoding for winddirection (degrees)
    """

    def __init__(
        self,
        input_columns: Iterable[str] = tuple(RAW_FEATURE_COLUMNS),
        drop_winddirection: bool = True,
    ) -> None:
        self.input_columns = input_columns
        self.drop_winddirection = drop_winddirection

    def fit(self, X, y=None):
        self.feature_names_out_ = self._compute_output_columns()
        return self

    def _compute_output_columns(self) -> List[str]:
        cols = list(self.input_columns)
        if self.drop_winddirection and "winddirection" in cols:
            cols.remove("winddirection")
        cols.extend(
            [
                "temp_range",
                "dewpoint_depression",
                "cloud_sunshine_ratio",
                "wind_sin",
                "wind_cos",
            ]
        )
        return cols

    def transform(self, X) -> pd.DataFrame:
        input_cols = list(self.input_columns)
        df = X[input_cols].copy() if isinstance(X, pd.DataFrame) else pd.DataFrame(X, columns=input_cols)

        df["temp_range"] = df["maxtemp"] - df["mintemp"]
        df["dewpoint_depression"] = df["temparature"] - df["dewpoint"]
        df["cloud_sunshine_ratio"] = df["cloud"] / (df["sunshine"] + 1.0)

        wind_rad = np.deg2rad(df["winddirection"])
        df["wind_sin"] = np.sin(wind_rad)
        df["wind_cos"] = np.cos(wind_rad)

        if self.drop_winddirection and "winddirection" in df.columns:
            df = df.drop(columns=["winddirection"])

        return df

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_)
        return np.asarray(self._compute_output_columns())
