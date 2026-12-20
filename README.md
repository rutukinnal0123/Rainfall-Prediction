# 🌧️ Rainfall Prediction Using Machine Learning

A clean, beginner-to-intermediate end-to-end **Python Machine Learning** project that predicts whether rainfall will occur (`Rainfall` vs `No Rainfall`) from daily weather observations. Built purely with standard Python data science libraries (`pandas`, `numpy`, `scikit-learn`, `pickle`, `matplotlib`, `seaborn`, `shap`, `streamlit`, `fastapi`, and `pytest`).

> **⚠️ Experimental System Notice:** This project is trained on 366 historical daily observations (`data/Rainfall.csv`) for learning and portfolio demonstration. It is **not** an official meteorological forecasting service.

---

## 1. Key Features

- **Simple Interactive Streamlit App (`app/streamlit_app.py`):**
  - **Predict Weather:** Enter the 10 weather values (or load sample Rainy/Dry day presets), click **Predict Rainfall**, and view the prediction, probability, and local **SHAP explanation** ("Why the model predicted this").
  - **Simple EDA & Dataset Shape:** Inspect dataset shape (`366 rows × 12 columns`), missing values (`2`), duplicates (`0`), target class counts (`249` Rainfall vs `117` No Rainfall), boxplots, and correlation heatmap.
  - **Model & SHAP Results:** View the model comparison table, confusion matrix, and global SHAP feature importance chart.
- **Leak-Free Scikit-Learn Pipeline (`src/`):**
  - Stratified 80/20 split (`292` train / `74` test) performed *before* fitting any preprocessing.
  - Median imputation (`SimpleImputer`) + domain feature engineering (`temp_range`, `dewpoint_depression`, `cloud_sunshine_ratio`, cyclical `wind_sin`/`wind_cos`) + `StandardScaler` where needed.
- **Pure Python `pickle` Serialization (`models/`):**
  - Trained pipeline and evaluation artifacts saved cleanly as `.pkl` and `.csv` files (`models/rainfall_model.pkl`, `models/baseline_model.pkl`, `models/evaluation_results.pkl`).
- **Optional FastAPI Backend (`api/main.py`):**
  - Exposes `GET /health` and `POST /predict` with Pydantic input validation and Swagger docs (`/docs`).

---

## 2. Dataset Overview

- **File:** [`data/Rainfall.csv`](data/Rainfall.csv) (detailed audit in [`data/README.md`](data/README.md))
- **Shape:** `366` rows × `12` columns (`0` duplicates, `2` missing values in row `160` for `winddirection` & `windspeed`)
- **Target (`rainfall`):**
  - `yes` (**Rainfall** = `1`): `249` (`68.03%`)
  - `no` (**No Rainfall** = `0`): `117` (`31.97%`)
- **Features Used:** `pressure`, `maxtemp`, `temparature`, `mintemp`, `dewpoint`, `humidity`, `cloud`, `sunshine`, `winddirection`, `windspeed` (`day` is excluded because it only indexes 1–31 without month/year metadata and has `r = 0.01` with rainfall).

---

## 3. Model Comparison (Actual Results)

All models were compared using **5-fold Stratified Cross-Validation** on the 292-row training split (`cv_f1_macro_mean` selection criterion) and evaluated on the untouched 74-row test split:

- **Selected Final Model (Best 5-Fold CV Macro F1 = `0.7864`, CV Accuracy = `0.8254`):** **`Random Forest`**

### Hold-Out Test Set Performance (`n = 74`: 50 `Rainfall`, 24 `No Rainfall`)

| Model | Accuracy | Precision (Rain) | Recall (Rain) | F1 (Rain) | Recall (No Rain) | Macro F1 | ROC-AUC |
|---|---:|---:|---:|---:|---:|---:|---:|
| Logistic Regression (Orig 5 Baseline) | **0.8649** | 0.8704 | **0.9400** | **0.9038** | 0.7083 | **0.8383** | **0.9275** |
| Logistic Regression (14 Features) | 0.8514 | 0.8545 | **0.9400** | 0.8952 | 0.6667 | 0.8197 | 0.9267 |
| **Random Forest** *(Selected)* | **0.8378** | **0.8519** | **0.9200** | **0.8846** | **0.6667** | **0.8059** | **0.8804** |
| Logistic Regression (Balanced) | 0.8108 | **0.9091** | 0.8000 | 0.8511 | **0.8333** | 0.7959 | 0.9208 |
| Random Forest (Tuned) | 0.8108 | 0.8103 | **0.9400** | 0.8704 | 0.5417 | 0.7602 | 0.9158 |
| Gradient Boosting (Tuned) | 0.8108 | 0.8103 | **0.9400** | 0.8704 | 0.5417 | 0.7602 | 0.8842 |
| Gradient Boosting (Default) | 0.7838 | 0.8269 | 0.8600 | 0.8431 | 0.6250 | 0.7477 | 0.8583 |
| Decision Tree (`max_depth=4`) | 0.7838 | 0.8269 | 0.8600 | 0.8431 | 0.6250 | 0.7477 | 0.8229 |

- **Class Imbalance Insight:** Setting `class_weight='balanced'` on Logistic Regression increased minority-class (`No Rainfall`) recall from `66.7%` to **`83.3%`** (`20/24` dry days correctly identified), trading off `Rainfall` recall (`94.0% -> 80.0%`).

---

## 4. Project Structure

```text
Rainfall-prediction/
├── api/
│   ├── __init__.py
│   └── main.py                     # Optional FastAPI REST service (/health, /predict)
├── app/
│   └── streamlit_app.py            # Simple 3-tab Streamlit UI (Predict, EDA, SHAP)
├── data/
│   ├── Rainfall.csv                # Original 366-row weather dataset
│   └── README.md                   # Dataset inspection notes
├── models/
│   ├── baseline_model.pkl          # Pickled 5-feature Logistic Regression baseline
│   ├── rainfall_model.pkl          # Pickled final Random Forest pipeline
│   ├── evaluation_results.pkl      # Pickled metrics, curves & SHAP arrays
│   ├── cv_results.csv              # 5-fold CV results
│   ├── model_comparison.csv        # Hold-out test metrics table
│   └── feature_importance.csv      # RF Gini importance & mean |SHAP|
├── notebooks/
│   ├── 01_data_understanding.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_preprocessing.ipynb
│   ├── 04_model_training.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── config.py
│   ├── data_loader.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
├── tests/
│   ├── test_api.py
│   ├── test_predict.py
│   └── test_preprocessing.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 5. How to Run

### 1. Install Dependencies
```bash
git clone https://github.com/rutukinnal0123/Rainfall-Prediction.git
cd Rainfall-Prediction
pip install -r requirements.txt
```

### 2. Run the Simple Streamlit App (One Command)
```bash
streamlit run app/streamlit_app.py
```
Open `http://localhost:8501` in your browser to predict rainfall, explore simple EDA & dataset shape, and inspect model & SHAP results.

### 3. Train, Evaluate, Test, or Run Optional API
```bash
# Re-train models & save pickle artifacts
python -m src.train

# Re-evaluate on test set & compute SHAP values
python -m src.evaluate

# Run unit & API tests
pytest -v

# Optional: run FastAPI backend (Swagger docs at http://127.0.0.1:8000/docs)
uvicorn api.main:app --reload
```
