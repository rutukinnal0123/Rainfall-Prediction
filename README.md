# 🌧️ Rainfall Prediction — End-to-End Machine Learning System

An intermediate-level, reproducible, end-to-end Machine Learning project that upgrades a baseline Logistic Regression classifier into a leak-free, explainable rainfall prediction system with **Scikit-learn Pipelines**, **5-fold Stratified Cross-Validation**, **Hyperparameter Tuning**, **Class Imbalance Investigation**, **SHAP Explainability**, a **FastAPI** inference service, and an interactive **Streamlit** dashboard.

> **⚠️ Experimental System Disclaimer:** This project is an educational and portfolio Machine Learning system trained on 366 historical daily weather observations. It is **not** an official meteorological forecasting service and must not be used for safety-critical decisions.

---

## 1. Project Overview & Problem Statement

- **Objective:** Predict whether rainfall will occur on a given day (**`Rainfall` = 1** vs **`No Rainfall` = 0**) from daily atmospheric measurements.
- **Why Rainfall Prediction Matters:** Even simple weather-based classification supports agricultural planning (irrigation scheduling), outdoor event logistics, and local water resource management by quantifying how atmospheric signals (cloud cover, sunshine, humidity, pressure, dew point, and wind) combine to indicate rain likelihood.
- **Problem Formulation:** Because `data/Rainfall.csv` contains same-day meteorological measurements and a binary `rainfall` label without multi-year timestamps or next-day labels, this project models the problem honestly as **same-day binary classification**.

---

## 2. Dataset Description & Source

- **File:** [`data/Rainfall.csv`](data/Rainfall.csv) (also documented in [`data/README.md`](data/README.md))
- **Dimensions:** `366` rows × `12` columns (`0` duplicate rows)
- **Missing Values:** `2` missing values total (both in row index `160`, for `winddirection` and `windspeed`)
- **Target Distribution (`rainfall`):**
  - `yes` (**Rainfall**, class `1`): `249` observations (`68.03%`) — **majority class**
  - `no` (**No Rainfall**, class `0`): `117` observations (`31.97%`) — **minority class**
  - Imbalance ratio: ~`2.13 : 1`
- **Source & License Note:** Original CSV bundled in the repository (matching the standard 366-day meteorological binary classification dataset). No upstream license file was included in the original repository.

### Features Used

#### 10 Raw Meteorological Inputs
| Feature | Type | Missing | Description |
|---|---|---|---|
| `pressure` | float64 | 0 | Atmospheric pressure in hPa (`998.5`–`1034.6`) |
| `maxtemp` | float64 | 0 | Maximum temperature in °C (`7.1`–`36.3`) |
| `temparature` | float64 | 0 | Mean/observed temperature in °C (`4.9`–`32.4`, original CSV spelling preserved) |
| `mintemp` | float64 | 0 | Minimum temperature in °C (`3.1`–`30.0`) |
| `dewpoint` | float64 | 0 | Dew point temperature in °C (`-0.4`–`26.7`) |
| `humidity` | int64 | 0 | Relative humidity in % (`36`–`98`) |
| `cloud` | int64 | 0 | Cloud cover in % (`0`–`100`) |
| `sunshine` | float64 | 0 | Bright sunshine hours (`0.0`–`12.1`) |
| `winddirection` | float64 | 1 | Wind direction in degrees (`10.0`–`350.0`) |
| `windspeed` | float64 | 1 | Wind speed in km/h (`4.4`–`59.5`) |

> **Why `day` is excluded:** `day` (`1`–`31`) resets 12 times in a 366-day cycle (`[31, 29, 31, 30, ...]`), but no `month`, `year`, or `location` columns exist. Its correlation with `rainfall` is `0.0103`, and single-year calendar positions cannot generalize across years.

#### 5 Domain-Engineered Features (Generated Inside `WeatherFeatureEngineer`)
- `temp_range = maxtemp - mintemp` (diurnal temperature spread; `r = -0.3400` with rainfall)
- `dewpoint_depression = temparature - dewpoint` (air proximity to saturation; `r = -0.5005`)
- `cloud_sunshine_ratio = cloud / (sunshine + 1.0)` (overcast intensity index; `r = +0.4651`)
- `wind_sin`, `wind_cos` (cyclical encoding of `winddirection` in radians; replaces raw `winddirection` to eliminate 350°/10° wrap-around discontinuity)

---

## 3. Exploratory Data Analysis (EDA) Findings

1. **Strongest Individual Correlates:** `cloud` (`+0.6258`), `sunshine` (`-0.5525`), and `humidity` (`+0.4896`).
2. **Median Differences (No Rainfall vs Rainfall):** Rainy days have median `cloud = 85%` (vs `57%`), median `sunshine = 1.5h` (vs `8.2h`), and median `humidity = 83%` (vs `74%`).
3. **Multicollinearity:** `maxtemp`, `temparature`, `mintemp`, and `dewpoint` are heavily correlated (`r = 0.90` to `0.99`), and `pressure` correlates negatively (`-0.83` to `-0.86`) with temperature.
4. **Skewness & Outliers:** `cloud` (`-1.08`), `humidity` (`-1.06`), `dewpoint` (`-1.05`), and `windspeed` (`+0.78`) are skewed with mild physically valid IQR outliers, justifying **median imputation** and retaining all observations.

---

## 4. Data Preprocessing & Leakage Prevention

All preprocessing lives in [`src/preprocessing.py`](src/preprocessing.py) and [`src/feature_engineering.py`](src/feature_engineering.py):
1. **Stratified 80/20 Split First:** `292` training rows (`199` Rain / `93` No Rain) and `74` untouched test rows (`50` Rain / `24` No Rain) with `random_state=42`.
2. **Median Imputation Inside `ColumnTransformer`:** Fit strictly on training folds.
3. **Feature Engineering Inside Pipeline:** `WeatherFeatureEngineer` derives the 14 model features cleanly during both CV and inference.
4. **Algorithm-Appropriate Scaling:** `StandardScaler` is applied for Logistic Regression and omitted for scale-invariant tree models.

---

## 5. ML Algorithms Implemented & Experimental Results

We kept **Logistic Regression** (original 5 features) as the baseline and compared **Logistic Regression (14 features)**, **Decision Tree**, **Random Forest**, **Gradient Boosting**, and **XGBoost** using **5-fold Stratified Cross-Validation** on the 292-row training split, followed by `RandomizedSearchCV` / `GridSearchCV` tuning.

### Model Selection Criterion (5-Fold Stratified CV on Training Set)
Selection was performed strictly on training CV (`cv_f1_macro_mean`) without touching the test set:
- **Selected Final Model:** `Gradient Boosting (Tuned)` (`n_estimators=50`, `max_depth=2`, `learning_rate=0.2`, `subsample=0.8`, `min_samples_leaf=1`) — **CV Macro F1: `0.7877`**, **CV Accuracy: `0.8221`**, **CV ROC-AUC: `0.8354`**.
- **Runner-Up:** `Random Forest (Tuned)` (`n_estimators=200`, `max_depth=12`, `min_samples_leaf=2`, `class_weight='balanced'`) — **CV Macro F1: `0.7841`**, **CV ROC-AUC: `0.8400`**.

### Untouched Hold-Out Test Set Performance (`n = 74`: 50 Rainfall / 24 No Rainfall)

| Model | Accuracy | Precision (Rain) | Recall (Rain) | F1 (Rain) | Recall (No Rain) | F1 (No Rain) | Macro F1 | ROC-AUC | PR-AUC (Rain) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Logistic Regression (Orig 5 Baseline)** | **0.8649** | 0.8704 | **0.9400** | **0.9038** | 0.7083 | **0.7727** | **0.8383** | **0.9275** | 0.9667 |
| **Logistic Regression (14 Features)** | 0.8514 | 0.8545 | **0.9400** | 0.8952 | 0.6667 | 0.7442 | 0.8197 | 0.9267 | **0.9679** |
| **Gradient Boosting (Tuned)** *(Selected)* | 0.8378 | 0.8519 | 0.9200 | 0.8846 | 0.6667 | 0.7273 | 0.8059 | 0.8917 | 0.9401 |
| **Logistic Regression (Balanced)** | 0.8108 | **0.9091** | 0.8000 | 0.8511 | **0.8333** | 0.7407 | 0.7959 | 0.9208 | 0.9656 |
| **Logistic Regression + SMOTE** | 0.8108 | **0.9091** | 0.8000 | 0.8511 | **0.8333** | 0.7407 | 0.7959 | 0.9242 | 0.9665 |
| **Random Forest (Tuned)** | 0.8108 | 0.8462 | 0.8800 | 0.8627 | 0.6667 | 0.6957 | 0.7792 | 0.8942 | 0.9496 |
| **Random Forest (Default)** | 0.8108 | 0.8333 | 0.9000 | 0.8654 | 0.6250 | 0.6818 | 0.7736 | 0.8842 | 0.9423 |
| **Gradient Boosting (Default)** | 0.7838 | 0.8269 | 0.8600 | 0.8431 | 0.6250 | 0.6522 | 0.7477 | 0.8625 | 0.9257 |
| **Decision Tree** | 0.7838 | 0.8269 | 0.8600 | 0.8431 | 0.6250 | 0.6522 | 0.7477 | 0.8229 | 0.8621 |
| **Random Forest + SMOTE** | 0.7568 | 0.8333 | 0.8000 | 0.8163 | 0.6667 | 0.6400 | 0.7282 | 0.8829 | 0.9482 |
| **XGBoost** | 0.7432 | 0.7925 | 0.8400 | 0.8155 | 0.5417 | 0.5778 | 0.6967 | 0.8267 | 0.9164 |

> **Key Analytical Observation:** On this small (`366`-row) dataset, low-variance **Logistic Regression** remains highly competitive on the 74-row test set because `cloud`, `sunshine`, and `humidity` carry strong monotonic signals. Meanwhile, tuning `Gradient Boosting` (restricting `max_depth=2`) yielded a large gain over untuned Gradient Boosting (`78.38% -> 83.78%` test accuracy; `0.7477 -> 0.8059` Macro F1) and won 5-fold CV (`0.7877` Macro F1).

---

## 6. Class Imbalance Handling

Because `No Rainfall` (`32%`) is the minority class, we tested three techniques inside CV:
1. **`class_weight='balanced'`:** Lifted `Logistic Regression` CV Macro F1 (`0.7340 -> 0.7440`) and boosted test-set minority-class (`No Rainfall`) recall from `66.7%` to **`83.3%`** (`20/24` dry days detected), while increasing `Rainfall` precision to `90.9%` (at the trade-off of `Rainfall` recall moving from `94.0%` to `80.0%`).
2. **`SMOTE` inside `imblearn.pipeline.Pipeline`:** Applied strictly to training folds. For `Random Forest`, SMOTE *reduced* CV Macro F1 (`0.7783 -> 0.7471`) and test accuracy (`81.08% -> 75.68%`), confirming that oversampling does not automatically help tree ensembles on small tabular data.
3. **Out-of-Fold Threshold Tuning:** Swept thresholds `0.30`–`0.70` on CV out-of-fold probabilities of `Gradient Boosting (Tuned)`; `0.50` remained optimal (`0.7885` OOF Macro F1).

---

## 7. Explainable AI (Feature Importance & SHAP)

Global feature rankings from both Random Forest Gini importance and Gradient Boosting `TreeExplainer` SHAP values identify the same dominant drivers (remembering that SHAP reflects **model associations, not causal proof**):

| Feature | Random Forest Importance | Mean \|SHAP\| (`Gradient Boosting Tuned`) |
|---|---:|---:|
| `cloud` | `0.1482` | **`0.6302`** |
| `sunshine` | `0.1352` | **`0.5086`** |
| `cloud_sunshine_ratio` | **`0.1695`** | **`0.4947`** |
| `windspeed` | `0.0486` | `0.2636` |
| `dewpoint_depression` | `0.0883` | `0.2488` |
| `pressure` | `0.0531` | `0.2083` |

Every `/predict` API call and Streamlit prediction also computes **local SHAP contributions** explaining which weather parameters pushed that specific forecast toward `Rainfall` or `No Rainfall`.

---

## 8. System Architecture & Directory Structure

```text
Streamlit UI (app/streamlit_app.py)  ──HTTP POST /predict──▶  FastAPI Backend (api/main.py)
                                                                       │
                                                            Pydantic Validation (WeatherInput)
                                                                       │
                                                            src/predict.py (load_artifacts + SHAP)
                                                                       │
                                                            models/best_model_pipeline.joblib
```

```text
Rainfall-prediction/
├── api/
│   ├── __init__.py
│   └── main.py                     # FastAPI service (/health, /predict, Swagger /docs)
├── app/
│   └── streamlit_app.py            # 5-section interactive Streamlit web application
├── data/
│   ├── Rainfall.csv                # Original 366-row weather dataset (untouched)
│   └── README.md                   # Phase 1 dataset audit & constraints
├── models/                         # Saved pipeline artifacts, metrics, curves & SHAP
├── notebooks/
│   ├── 01_data_understanding.ipynb # Phase 1 dataset inspection (executed)
│   ├── 02_eda.ipynb                # Phase 2 EDA with interpretations (executed)
│   ├── 03_preprocessing.ipynb      # Phase 3 leak-free pipeline (executed)
│   ├── 04_model_training.ipynb     # Phases 4-6 CV, tuning & imbalance (executed)
│   └── 05_model_evaluation.ipynb   # Phases 7-8 test evaluation & SHAP (executed)
├── src/
│   ├── config.py                   # Paths, feature schemas, bounds, seed
│   ├── data_loader.py              # CSV loading & schema normalization
│   ├── feature_engineering.py      # Cloneable WeatherFeatureEngineer transformer
│   ├── preprocessing.py            # Leak-free pipeline & input validator
│   ├── train.py                    # Training, 5-fold CV, tuning, imbalance experiments
│   ├── evaluate.py                 # Hold-out evaluation, curves, SHAP generation
│   └── predict.py                  # Reusable prediction + local SHAP explanation
├── tests/
│   ├── test_api.py                 # FastAPI endpoint tests
│   ├── test_predict.py             # Artifact loading & prediction tests
│   └── test_preprocessing.py       # Imputation, leakage & validation tests
├── INTERVIEW_GUIDE.md              # Portfolio & technical interview preparation guide
├── README.md
├── requirements.txt
└── .gitignore
```

---

## 9. Technologies Used

- **Language:** Python 3.13
- **Data & ML:** `pandas`, `numpy`, `scikit-learn`, `imbalanced-learn`, `xgboost`, `shap`, `joblib`
- **Visualization:** `matplotlib`, `seaborn`
- **Backend API:** `fastapi`, `uvicorn`, `pydantic`
- **Frontend UI:** `streamlit`, `requests`
- **Testing & Notebooks:** `pytest`, `httpx`, `jupyter`, `nbformat`

---

## 10. Installation & Quickstart

### 1. Clone and Install Dependencies
```bash
git clone <your-repo-url>
cd Rainfall-prediction
pip install -r requirements.txt
```

### 2. Run Training & Evaluation Pipelines (Optional — Pre-trained Artifacts Included)
```bash
python -m src.train
python -m src.evaluate
```

### 3. Run Unit & API Tests
```bash
pytest -v
```

### 4. Start the FastAPI Backend
```bash
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Interactive Swagger UI documentation is available at `http://127.0.0.1:8000/docs`.

### 5. Run the Streamlit Frontend (in a second terminal)
```bash
streamlit run app/streamlit_app.py
```
Open `http://localhost:8501` in your browser.

---

## 11. Example API Request & Response

### Health Check
```bash
curl http://127.0.0.1:8000/health
```

### Prediction Request (`POST /predict`)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "pressure": 1019.7,
    "maxtemp": 20.3,
    "temparature": 19.3,
    "mintemp": 18.0,
    "dewpoint": 18.4,
    "humidity": 95.0,
    "cloud": 91.0,
    "sunshine": 0.0,
    "winddirection": 40.0,
    "windspeed": 14.2
  }'
```

### Actual Response
```json
{
  "prediction": 1,
  "label": "Rainfall",
  "probability_rain": 0.9778,
  "probability_no_rain": 0.0222,
  "threshold_used": 0.5,
  "model_name": "Gradient Boosting (Tuned)",
  "top_factors": [
    {
      "feature": "cloud_sunshine_ratio",
      "feature_value": 91.0,
      "shap_impact": 0.9967,
      "direction": "Increases rain likelihood"
    },
    {
      "feature": "cloud",
      "feature_value": 91.0,
      "shap_impact": 0.8209,
      "direction": "Increases rain likelihood"
    },
    {
      "feature": "sunshine",
      "feature_value": 0.0,
      "shap_impact": 0.6054,
      "direction": "Increases rain likelihood"
    },
    {
      "feature": "dewpoint_depression",
      "feature_value": 0.9,
      "shap_impact": 0.2704,
      "direction": "Increases rain likelihood"
    },
    {
      "feature": "windspeed",
      "feature_value": 14.2,
      "shap_impact": 0.2482,
      "direction": "Increases rain likelihood"
    }
  ],
  "disclaimer": "Experimental ML prediction trained on 366 daily historical observations; not an official meteorological forecast."
}
```

---

## 12. Limitations & Future Improvements

### Limitations
1. **Small Sample Size (`n = 366`):** With only 74 test rows, single-split test metrics can fluctuate by several percentage points; 5-fold CV (`292` rows) is the more reliable estimator.
2. **No Multi-Year Timestamps or Spatial Metadata:** Cannot validate seasonal generalization across years or forecast future days (`RainTomorrow`).
3. **Binary Target Only:** Predicts rainfall occurrence (`yes`/`no`), not precipitation volume (mm).

### Realistic Future Improvements
1. Collect multi-year, timestamped station data (`date`, `month`, `location`, and `RainTomorrow`) to enable true temporal cross-validation and next-day forecasting.
2. Add probability calibration (`CalibratedClassifierCV`) and monitor drift if deployed on live weather API feeds.
3. Package the FastAPI + Streamlit stack with Docker Compose for one-command deployment.
