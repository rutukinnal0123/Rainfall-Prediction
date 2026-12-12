"""Domain-supported feature engineering transformer for weather data."""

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
    """Create meteorological features from imputed daily weather inputs.

    Engineered features:
    - temp_range: maxtemp - mintemp (diurnal temperature spread; narrower on rainy days)
    - dewpoint_depression: temparature - dewpoint (moisture proximity to saturation)
    - cloud_sunshine_ratio: cloud / (sunshine + 1.0) (overcast intensity index)
    - wind_sin, wind_cos: cyclical encoding of winddirection (0-360 degrees),
      replacing raw winddirection to avoid discontinuity between 350 deg and 10 deg.
    """

    def __init__(
        self,
        input_columns: Iterable[str] = tuple(RAW_FEATURE_COLUMNS),
        drop_winddirection: bool = True,
    ) -> None:
        self.input_columns = input_columns
        self.drop_winddirection = drop_winddirection

    def fit(self, X, y=None):
        """Stateless transformer; records output feature names for sklearn compatibility."""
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
        """Transform imputed weather array or DataFrame into engineered DataFrame."""
        input_cols = list(self.input_columns)
        if isinstance(X, pd.DataFrame):
            df = X[input_cols].copy()
        else:
            df = pd.DataFrame(X, columns=input_cols)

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
        """Return output feature names for scikit-learn and SHAP integration."""
        if hasattr(self, "feature_names_out_"):
            return np.asarray(self.feature_names_out_)
        return np.asarray(self._compute_output_columns())
