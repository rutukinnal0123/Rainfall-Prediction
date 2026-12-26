# Rainfall Prediction Using Machine Learning

An end-to-end **Python Machine Learning** project that predicts same-day rainfall occurrence (`Rainfall` vs `No Rainfall`) from daily weather observations using leak-free `scikit-learn` pipelines, **5-fold Stratified Cross-Validation**, **SHAP** explainability, a **FastAPI** backend, a **3-tab Streamlit** web app, and **Pytest** verification.

> **Experimental Scope Notice:** Trained on 366 single-site daily observations (`data/Rainfall.csv`) without date/month/year/location fields or next-day labels. Intended strictly for same-day classification and portfolio demonstration — **not** meteorological forecasting.

---

## 1. Key Features

- **Leak-Free Scikit-Learn Pipeline (`src/`):**
  - Stratified 80/20 split (`292` train / `74` test) performed *before* fitting any transformer.
  - `ColumnTransformer` median imputation + 14-feature weather engineering (`temp_range`, `dewpoint_depression`, `cloud_sunshine_ratio`, cyclical `wind_sin`/`wind_cos`) + optional `StandardScaler`.
  - Benchmarks **4 classifier families** (`Logistic Regression`, `Decision Tree`, `Random Forest`, `Gradient Boosting`) across **10 pipeline variants** (baseline, default, class-weighted, and `GridSearchCV`/`RandomizedSearchCV` tuned) via **5-fold Stratified CV**.
- **Interactive 3-Tab Streamlit App (`app/streamlit_app.py`):**
  - **Predict Weather:** Enter 10 weather measurements (or load sample Rainy/Dry presets) to view probability and local **SHAP (`TreeExplainer`)** feature impacts.
  - **Simple EDA & Shape:** Dataset shape (`366 × 12`), nulls (`2`), duplicates (`0`), target split (`249` / `117`), boxplots, and correlation heatmap.
  - **Model & SHAP Results:** Test-set comparison table, confusion matrix, and global mean `|SHAP|` bar chart.
- **FastAPI Backend (`api/main.py`):**
  - Exposes `GET /health` and `POST /predict` with Pydantic validation and Swagger docs (`/docs`).
- **Pure Python `pickle` Serialization (`models/`):**
  - `rainfall_model.pkl`, `baseline_model.pkl`, `evaluation_results.pkl`, `cv_results.csv`, `model_comparison.csv`, and `feature_importance.csv`.

---

## 2. Dataset Overview

- **File:** [`data/Rainfall.csv`](data/Rainfall.csv) (details in [`data/README.md`](data/README.md))
- **Shape:** `366` rows × `12` columns (`0` duplicates, `2` missing values in row `160`: `winddirection` and `windspeed`)
- **Target (`rainfall`):** `yes` (`1`): **`249` (`68.03%`)** | `no` (`0`): **`117` (`31.97%`)**
- **Dropped Feature:** `day` (`r = 0.01`, indexes 1–31 without month/year metadata)
- **Top Engineered Correlations with Target:**
  - `dewpoint_depression` (`temparature - dewpoint`): **`r = -0.50`**
  - `cloud_sunshine_ratio` (`cloud / (sunshine + 1.0)`): **`r = +0.47`**
  - `temp_range` (`maxtemp - mintemp`): **`r = -0.34`**
  - `wind_sin` / `wind_cos`: cyclical encoding of `winddirection`

---

## 3. Verified Model Results (Python 3.13 / `scikit-learn 1.7.1`)

Selection criterion: highest **5-fold Stratified CV Macro F1** on the 292-row training split:
- **Selected Pipeline:** **`Random Forest`** (CV Macro F1 = **`0.7864`**, CV Accuracy = **`0.8254`**, CV ROC-AUC = **`0.8307`**)

### Hold-Out Test Set (`n = 74`: `50` Rainfall, `24` No Rainfall)

| Model | Accuracy | Precision (Rain) | Recall (Rain) | F1 (Rain) | Recall (No Rain) | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Orig 5 Baseline) | **0.8649** | 0.8704 | **0.9400** | **0.9038** | 0.7083 | **0.8383** | **0.9275** |
| Logistic Regression (14 Features) | 0.8514 | 0.8545 | **0.9400** | 0.8952 | 0.6667 | 0.8197 | 0.9267 |
| Gradient Boosting (Tuned) | 0.8378 | 0.8800 | 0.8800 | 0.8800 | 0.7500 | 0.8150 | 0.8817 |
| **Random Forest** *(Selected via CV)* | **0.8243** | 0.8364 | 0.9200 | 0.8762 | 0.6250 | 0.7869 | 0.8796 |
| Logistic Regression (Tuned) | 0.8108 | **0.9091** | 0.8000 | 0.8511 | **0.8333** | 0.7959 | 0.9233 |
| Logistic Regression (Balanced) | 0.8108 | **0.9091** | 0.8000 | 0.8511 | **0.8333** | 0.7959 | 0.9208 |
| Random Forest (Tuned) | 0.8108 | 0.8462 | 0.8800 | 0.8627 | 0.6667 | 0.7792 | 0.8917 |
| Gradient Boosting | 0.7838 | 0.8269 | 0.8600 | 0.8431 | 0.6250 | 0.7477 | 0.8625 |
| Decision Tree (`max_depth=4`) | 0.7838 | 0.8269 | 0.8600 | 0.8431 | 0.6250 | 0.7477 | 0.8229 |
| Random Forest (Balanced) | 0.7703 | 0.8000 | 0.8800 | 0.8381 | 0.5417 | 0.7214 | 0.8913 |

- **Class Imbalance Finding:** `class_weight='balanced'` on Logistic Regression lifted minority (`No Rainfall`) recall from **`66.7%` → `83.3%`** (`20/24` dry days caught), trading off `Rainfall` recall (`94.0% → 80.0%`).
- **Verification:** `pytest -v` passes **`10/10`** tests across preprocessing, prediction/SHAP loading, and FastAPI endpoints.

---

## 4. Limitations

- Small `366`-row single-location dataset with no date, month, year, location, or next-day target columns.
- Strictly same-day binary classification (not forecasting), with noticeable metric variance on the `74`-row hold-out test split (e.g., 1 sample = `1.35%` accuracy).
- Re-run `python -m src.train && python -m src.evaluate` if your local `scikit-learn` version differs from the environment used to pickle `models/*.pkl`.

---

## 5. Project Structure

```text
Rainfall-Prediction/
├── api/main.py                     # FastAPI REST API (/health, /predict, /docs)
├── app/streamlit_app.py            # 3-tab Streamlit UI (Predict, EDA, Model & SHAP)
├── data/
│   ├── Rainfall.csv                # 366-row weather dataset
│   └── README.md                   # Dataset audit notes
├── models/                         # Pickled models & CSV metrics
├── notebooks/                      # 5 executed notebooks (01–05)
├── src/                            # Modular pipeline (config, load, FE, prep, train, eval, predict)
├── tests/                          # 10 Pytest unit & API tests
├── requirements.txt
└── README.md
```

---

## 6. How to Run

```bash
git clone https://github.com/rutukinnal0123/Rainfall-Prediction.git
cd Rainfall-Prediction
pip install -r requirements.txt

# Re-train models & recompute metrics/SHAP
python -m src.train
python -m src.evaluate

# Run all 10 unit & API tests
pytest -v

# Launch 3-tab Streamlit app
streamlit run app/streamlit_app.py

# Optional: launch FastAPI server (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```
