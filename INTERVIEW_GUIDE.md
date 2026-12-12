# 🎯 Technical Interview Guide — Rainfall Prediction ML Project

Prepared specifically for **Data Science / Machine Learning Intern** interviews. Every explanation, metric, and architectural choice below matches the actual code in this repository.

---

## 1. Elevator Pitch (30-Second Summary)

> *"I built an end-to-end Rainfall Prediction system on 366 daily meteorological records. It started as a basic Colab Logistic Regression notebook, and I upgraded it into a modular, leak-free ML pipeline with custom domain feature engineering (`dewpoint_depression`, `cloud_sunshine_ratio`, `temp_range`, cyclical wind encoding), 5-fold Stratified Cross-Validation across 5 algorithm families, hyperparameter tuning, class-imbalance experiments (`class_weight='balanced'`, SMOTE, threshold tuning), SHAP explainability, a FastAPI inference backend, a Streamlit dashboard, and automated pytest checks."*

---

## 2. Core Project Explanations (Simple & Clear)

### What Problem Does It Solve & Why Did I Select It?
- **Problem:** Binary classification (`Rainfall` = `1` vs `No Rainfall` = `0`) given 10 daily weather measurements (`pressure`, `maxtemp`, `temparature`, `mintemp`, `dewpoint`, `humidity`, `cloud`, `sunshine`, `winddirection`, `windspeed`).
- **Why I selected it:** Weather data has intuitive physics (clouds, humidity, sunshine, dew point) along with real-world data challenges—messy column headers, missing values, collinear temperature features, circular wind angles, and class imbalance—making it ideal for demonstrating end-to-end ML engineering cleanly.

### Dataset & Feature Explanations
- **Dataset (`data/Rainfall.csv`):** 366 rows, 12 columns, 0 duplicate rows, 2 missing values (row 160: `winddirection` and `windspeed`).
- **Why `day` was excluded:** Although `day` (1–31) resets 12 times in a 366-day leap-year cycle, there are no `month`, `year`, or `location` columns, and `day` has almost zero correlation (`r = 0.0103`) with `rainfall`. Moreover, all features are same-day observations rather than next-day forecasts (`RainTomorrow`), so we frame this honestly as **same-day binary classification** rather than time-series forecasting.
- **Engineered Features (`src/feature_engineering.py`):**
  1. `temp_range = maxtemp - mintemp` (`r = -0.34`): Cloudy/rainy days trap heat and block midday sun, narrowing the daily temperature swing.
  2. `dewpoint_depression = temparature - dewpoint` (`r = -0.50`): Measures how close air is to moisture saturation. Smaller difference = higher chance of condensation and rain.
  3. `cloud_sunshine_ratio = cloud / (sunshine + 1.0)` (`r = +0.47`): Captures overcast density (`+1.0` prevents division by zero when sunshine is `0`).
  4. `wind_sin`, `wind_cos`: Converts wind degrees (`0°–360°`) to sine/cosine so `350°` and `10°` are recognized as nearly the same direction rather than far apart numerically.

### Why Logistic Regression Was Used as Baseline
- It is fast, interpretable (coefficients directly show direction and magnitude in log-odds), low-variance (less prone to overfitting on `n = 292` training rows), and gives well-calibrated probabilities.
- In fact, on our untouched 74-row test set, the 5-feature Logistic Regression baseline achieved **86.49% accuracy** and **0.9275 ROC-AUC**, proving why a simple linear baseline is an essential benchmark before adopting complex models!

### Why Random Forest & Other Algorithms Were Compared
- **Decision Tree (`max_depth=4`):** Easy to visualize non-linear splits, but single trees have high variance (`0.6918` CV Macro F1).
- **Random Forest:** Bagging ensemble of decorrelated trees that reduces variance, handles non-linear interactions and collinear temperature features (`r = 0.90–0.99`) naturally, and handles `class_weight='balanced'`. Achieved `0.7841` CV Macro F1 and `0.8400` CV ROC-AUC after tuning.
- **Gradient Boosting:** Builds trees sequentially to correct prior residual errors. With shallow regularized trees (`max_depth=2`, `n_estimators=50`, `subsample=0.8`), **Gradient Boosting (Tuned)** achieved the highest 5-fold CV Macro F1 (**`0.7877`**) and **83.78% accuracy / 0.8917 ROC-AUC / 0.9401 PR-AUC** on the hold-out test set.
- **XGBoost:** Tested as a modern regularized boosting library (`0.7731` CV Macro F1 untuned), showing that on a very small 292-row dataset, simpler tuned Gradient Boosting (`max_depth=2`) generalized better (`83.78%` vs `74.32%` test accuracy).

### Class Imbalance & Why Accuracy Can Be Misleading
- **Key twist in this dataset:** Rainy days (`yes` = `249`, **68.0%**) are the **majority** class, and dry days (`no` = `117`, **32.0%**) are the **minority** class (~2.13:1).
- **Why accuracy misleads:** A dummy classifier predicting `"Rainfall"` every single day would get **68.0% accuracy** while getting **0% recall** on dry days!
- **Metrics we use instead:**
  - **Precision:** Out of days predicted as Rain, how many actually rained? ($TP / (TP + FP)$)
  - **Recall (Sensitivity):** Out of actual Rain days (or actual Dry days for class `0`), how many did we catch? ($TP / (TP + FN)$)
  - **F1-score & Macro F1:** Harmonic mean of Precision and Recall. **Macro F1** averages class `0` F1 and class `1` F1 equally so minority-class failures cannot hide behind majority-class accuracy.
  - **ROC-AUC & PR-AUC:** Threshold-independent ranking quality across all probability cutoffs.
- **Our Imbalance Findings:**
  - `class_weight='balanced'` on Logistic Regression boosted test-set **minority-class (`No Rainfall`) recall** from `66.7%` to **`83.3%`** (`20/24` dry days caught), raising `Rainfall` precision to `90.9%`, while lowering `Rainfall` recall from `94.0%` to `80.0%` — a classic precision–recall trade-off.
  - `SMOTE` (applied strictly inside `imblearn.pipeline.Pipeline` training folds) *hurt* Random Forest (`0.7783 -> 0.7471` CV Macro F1) because synthetic points in 14D weather space added split noise on a small dataset.

### Cross-Validation & Hyperparameter Tuning
- **5-Fold Stratified CV:** Splits the 292 training rows into 5 folds while preserving the 68%/32% class ratio in every fold (~40 Rain, ~18–19 No Rain per validation fold). Averages out luck from a single split.
- **Hyperparameter Tuning:** `RandomizedSearchCV` (40 iterations) for Random Forest and Gradient Boosting, and `GridSearchCV` for Logistic Regression—optimizing `f1_macro` strictly inside training CV while keeping the 74-row test set completely untouched.

### Data Leakage (and How We Prevented It)
Data leakage happens when test/validation information influences training transformations. We prevented it in four places:
1. **Split first:** `train_test_split(..., stratify=y)` runs *before* any imputer or scaler fits. (The original Colab notebook called `X.fillna(X.mean())` before splitting!)
2. **Pipeline-wrapped Imputer & Scaler:** `SimpleImputer(strategy="median")` and `StandardScaler` fit strictly on training folds inside `Pipeline`.
3. **SMOTE inside `ImbPipeline`:** Synthetic samples are generated only on training folds inside each CV split, never on validation or test data.
4. **OOF Threshold Tuning:** Optimal probability threshold was checked using CV out-of-fold (`cross_val_predict`) probabilities, never tuned on the test set.

### Feature Scaling
- **Logistic Regression** uses gradient-based optimization and L2 regularization (`C=10.0` or `1.0`), so features with larger scales (like `pressure ~ 1013` vs `sunshine ~ 4`) would dominate coefficients/penalties without `StandardScaler`.
- **Tree models** (Decision Tree, Random Forest, Gradient Boosting, XGBoost) split on rank order (`feature <= threshold`), so monotonic scaling does not change their splits.

### Feature Importance vs SHAP & Model Serialization
- **Random Forest Gini Importance** measures average impurity reduction across tree splits (useful globally, but can favor continuous/high-cardinality features and doesn't show direction).
- **SHAP (`TreeExplainer`):** Grounded in Shapley values from game theory; shows both **global importance** (`cloud`, `sunshine`, `cloud_sunshine_ratio`, `dewpoint_depression`) AND **local directionality** (e.g., `cloud=91%` pushed log-odds `+0.82` toward Rain, whereas `cloud=28%` pushed `-1.20` toward No Rain). *Important caveat:* SHAP explains how the model uses correlations, **not physical causation**.
- **Model Serialization:** Saving the entire `Pipeline` (`imputer -> WeatherFeatureEngineer -> clf`) with `joblib` ensures training and production inference execute identical transformations in the exact same column order.

### Streamlit & FastAPI Architecture
- **FastAPI (`api/main.py`):** Stateless inference microservice exposing `GET /health` and `POST /predict` with Pydantic validation (rejecting invalid ranges like `humidity > 100` or `maxtemp < mintemp` with HTTP `422`).
- **Streamlit (`app/streamlit_app.py`):** Interactive UI decoupled from model loading—sends HTTP JSON requests to FastAPI for live predictions while displaying real saved evaluation charts and dataset EDA.

---

## 3. Likely Technical Interview Questions & Answers

1. **Q: Why did Gradient Boosting win CV, while Logistic Regression had higher accuracy on the test set?**
   - *A:* I selected the final model using 5-fold Stratified CV Macro F1 on the 292-row training split (`Gradient Boosting Tuned = 0.7877` vs `Logistic Regression Tuned = 0.7631`) to avoid test-set leakage. On the small 74-row test split, Logistic Regression (`86.49%` vs `83.78%`) performed very well because `cloud`, `sunshine`, and `humidity` have strong monotonic relationships with rain, so low-variance linear models generalize nicely when `n` is small. I never switch final selection after peeking at the test set, and I document both results transparently.

2. **Q: Your dataset has a `day` column (1–31). Why didn't you build an ARIMA/LSTM time-series model?**
   - *A:* Inspecting `day` showed 12 monthly resets (`[31, 29, 31, ...]`) corresponding to a single 366-day year, with no `month`, `year`, `location`, or next-day (`RainTomorrow`) columns. You can't validate multi-year seasonal forecasting on 1 year of unlabeled dates, and `day` alone has `r = 0.01` with rainfall. So same-day binary classification is the scientifically valid formulation.

3. **Q: Why did you choose median imputation instead of mean imputation?**
   - *A:* Features like `windspeed` (`skew = +0.78`) and `winddirection` (`skew = +0.81`) are skewed and contain mild outliers. The median is robust to extreme values and was fit strictly on training data inside `ColumnTransformer`.

4. **Q: Why did SMOTE hurt Random Forest in your experiments?**
   - *A:* With only 292 training rows across 14 correlated features, SMOTE interpolates synthetic minority (`No Rainfall`) points between nearest neighbors, which slightly blurred the decision boundary for axis-aligned tree splits and lowered CV Macro F1 (`0.7783 -> 0.7471`). This shows why class-balancing techniques must be benchmarked inside CV rather than assumed to improve performance.

5. **Q: How do you guarantee there is zero train/test mismatch in production?**
   - *A:* First, `validate_weather_input()` enforces the exact 10 column names, numeric types, and physical bounds (`maxtemp >= mintemp`, `humidity` in `[0, 100]`). Second, `best_model_pipeline.joblib` bundles the `SimpleImputer`, `WeatherFeatureEngineer`, and `GradientBoostingClassifier` in one serialized scikit-learn `Pipeline`, so inference executes the exact same steps as training.

6. **Q: If `cloud` has the highest SHAP value, does that prove clouds cause rain in your data?**
   - *A:* No. SHAP measures how strongly a feature contributes to the model's prediction based on statistical associations in historical data. Correlation and feature attribution never establish causal mechanisms.
