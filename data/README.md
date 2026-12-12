# Dataset Documentation

## Overview
- **File:** `Rainfall.csv`
- **Rows:** 366 daily weather observations
- **Columns:** 12 (11 input columns + 1 binary target column `rainfall`)
- **Problem Type:** Same-day binary classification (`yes` = rainfall occurred, `no` = no rainfall)

## Source & License
- **Source:** Original CSV included in the repository (`data/Rainfall.csv`). This dataset matches the widely used 366-day daily meteorological classification dataset (11 weather attributes + `rainfall` yes/no) commonly shared for binary rainfall classification practice (e.g., Kaggle Rainfall Prediction datasets). The exact upstream publisher URL and explicit license file were not bundled in the original repository.

## Column Reference (After Stripping Whitespace)
| Column | Raw Header | Type | Missing | Description |
|---|---|---|---|---|
| `day` | `'day'` | int64 | 0 | Day of month (`1` to `31`), resetting 12 times in a 366-day leap-year cycle (`[31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]`). |
| `pressure` | `'pressure '` | float64 | 0 | Atmospheric pressure (hPa), range `998.5` – `1034.6`. |
| `maxtemp` | `'maxtemp'` | float64 | 0 | Maximum temperature (°C), range `7.1` – `36.3`. |
| `temparature` | `'temparature'` | float64 | 0 | Mean/observed temperature (°C) — original spelling preserved in raw CSV, range `4.9` – `32.4`. |
| `mintemp` | `'mintemp'` | float64 | 0 | Minimum temperature (°C), range `3.1` – `30.0`. |
| `dewpoint` | `'dewpoint'` | float64 | 0 | Dew point temperature (°C), range `-0.4` – `26.7`. |
| `humidity` | `'humidity '` | int64 | 0 | Relative humidity (%), range `36` – `98`. |
| `cloud` | `'cloud '` | int64 | 0 | Cloud cover (%), range `0` – `100`. |
| `sunshine` | `'sunshine'` | float64 | 0 | Bright sunshine duration (hours), range `0.0` – `12.1`. |
| `winddirection` | `'         winddirection'` | float64 | 1 | Wind direction in degrees (`10.0` – `350.0`), missing in row index 160. |
| `windspeed` | `'windspeed'` | float64 | 1 | Wind speed (km/h), range `4.4` – `59.5`, missing in row index 160. |
| `rainfall` | `'rainfall'` | object | 0 | Target variable (`'yes'` = 249 rows / 68.03%, `'no'` = 117 rows / 31.97%). |

## Important Findings & Modeling Constraints
1. **Class Imbalance:** `yes` (249, 68.03%) is the majority class and `no` (117, 31.97%) is the minority class (~2.13:1 ratio). Both classes must be tracked using Precision, Recall, F1, Macro F1, ROC-AUC, and PR-AUC rather than accuracy alone.
2. **Why Time-Series Forecasting Is Not Supported:** Although `day` resets 12 times in a 366-row leap-year sequence, the dataset contains **no `month`, `year`, `date`, or `location` columns**, spans only **one single year (366 days)**, and contains **same-day** weather measurements with a same-day `rainfall` label (not `RainTomorrow`). Therefore, genuine multi-year time-series forecasting cannot be validated without inventing timestamps or leaking single-year seasonality. We retain the valid **same-day binary classification** formulation and exclude `day` (which has `r = 0.0103` with `rainfall`) from predictive features.
3. **Duplicates:** `0` exact duplicate rows.
4. **Multicollinearity:** `maxtemp`, `temparature`, `mintemp`, and `dewpoint` are strongly correlated (`r = 0.90` to `0.99`).
