"""Interactive Streamlit frontend connected to the FastAPI Rainfall Prediction service."""

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

from src.config import MODELS_DIR, RAW_FEATURE_COLUMNS
from src.data_loader import load_clean_data
from src.predict import predict_rainfall

st.set_page_config(
    page_title="Rainfall Prediction ML System",
    page_icon="🌧️",
    layout="wide",
)

DEFAULT_API_URL = os.getenv("RAINFALL_API_URL", "http://127.0.0.1:8000")


@st.cache_data
def get_dataset() -> pd.DataFrame:
    df = load_clean_data()
    df["rainfall_label"] = df["rainfall"].map({0: "No Rainfall", 1: "Rainfall"})
    return df


@st.cache_data
def load_evaluation_artifacts():
    comp = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    cv_df = pd.read_csv(MODELS_DIR / "cv_results.csv")
    imb_df = pd.read_csv(MODELS_DIR / "imbalance_comparison.csv")
    fi_df = pd.read_csv(MODELS_DIR / "feature_importance.csv")
    with open(MODELS_DIR / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)
    with open(MODELS_DIR / "test_evaluation.json", "r", encoding="utf-8") as f:
        test_eval = json.load(f)
    with open(MODELS_DIR / "roc_curves.json", "r", encoding="utf-8") as f:
        roc_curves = json.load(f)
    with open(MODELS_DIR / "pr_curves.json", "r", encoding="utf-8") as f:
        pr_curves = json.load(f)
    with np.load(MODELS_DIR / "shap_values.npz", allow_pickle=True) as npz:
        shap_data = {k: npz[k] for k in npz.files}
    return comp, cv_df, imb_df, fi_df, metadata, test_eval, roc_curves, pr_curves, shap_data


def check_api_health(api_url: str):
    try:
        resp = requests.get(f"{api_url.rstrip('/')}/health", timeout=2.5)
        if resp.status_code == 200:
            return True, resp.json()
        return False, {"error": f"HTTP {resp.status_code}: {resp.text}"}
    except requests.RequestException as exc:
        return False, {"error": str(exc)}


# Sidebar Navigation
st.sidebar.title("🌧️ Rainfall Prediction")
section = st.sidebar.radio(
    "Navigation",
    [
        "A. Home",
        "B. Weather Prediction",
        "C. Data Analysis",
        "D. Model Performance",
        "E. Model Explainability",
    ],
)

st.sidebar.markdown("---")
api_url = st.sidebar.text_input("FastAPI Backend URL", value=DEFAULT_API_URL)
api_ok, health_info = check_api_health(api_url)
if api_ok:
    st.sidebar.success(f"API Online: {health_info['model_name']}")
else:
    st.sidebar.warning("API Offline — start with:\n`uvicorn api.main:app --reload`")

st.sidebar.info(
    "**Disclaimer:** Experimental ML prediction system trained on 366 historical daily observations. "
    "Not an official meteorological forecasting service."
)

df = get_dataset()

# ==============================================================================
# A. HOME
# ==============================================================================
if section == "A. Home":
    st.title("🌧️ End-to-End Rainfall Prediction System")
    st.warning(
        "⚠️ **Experimental ML System Notice:** This application is an educational and portfolio Machine Learning "
        "system trained on a 366-day historical dataset (`data/Rainfall.csv`). It is **not** an official meteorological "
        "forecasting service and should not be used for safety-critical or operational weather decisions."
    )

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Dataset Rows", f"{len(df)}")
    col2.metric("Input Weather Features", f"{len(RAW_FEATURE_COLUMNS)}")
    col3.metric("Rainfall Days ('yes')", f"{int((df['rainfall'] == 1).sum())} (68.0%)")
    col4.metric("No-Rainfall Days ('no')", f"{int((df['rainfall'] == 0).sum())} (32.0%)")

    st.subheader("Project Objective")
    st.markdown(
        """
        This project upgrades an initial baseline Logistic Regression rainfall classifier into a structured,
        leak-free, intermediate-level end-to-end Machine Learning system. Given daily atmospheric measurements
        (pressure, temperatures, dew point, humidity, cloud cover, sunshine hours, wind direction, and wind speed),
        the system predicts whether same-day rainfall occurs (**Rainfall** vs **No Rainfall**) along with
        calibrated probabilities and SHAP-based feature explanations.
        """
    )

    st.subheader("Dataset Characteristics & Problem Scope")
    st.markdown(
        """
        - **File:** `data/Rainfall.csv` (`366` observations, `12` columns, `0` duplicate rows, `2` missing values in row 160 for `winddirection` & `windspeed`).
        - **Class Imbalance:** `yes` (`249`, 68.03%) is the majority class and `no` (`117`, 31.97%) is the minority class (~2.13:1 ratio).
        - **Why Classification (Not Forecasting):** Although `day` (1–31) resets 12 times in a 366-day cycle, there are no explicit month, year, timestamp, or location columns, and all measurements correspond to same-day weather outcomes. Thus, the problem is modeled honestly as **same-day binary classification**.
        """
    )

    st.subheader("End-to-End Machine Learning Workflow")
    st.markdown(
        """
        1. **Leak-Free Splitting:** 80/20 stratified split (`292` train / `74` test) performed before any imputation or scaling.
        2. **Preprocessing & Feature Engineering:** Median imputation inside `ColumnTransformer` + `WeatherFeatureEngineer` (`temp_range`, `dewpoint_depression`, `cloud_sunshine_ratio`, `wind_sin`, `wind_cos`).
        3. **5-Fold Stratified CV & Tuning:** Compared Logistic Regression (5-feature baseline & 14-feature), Decision Tree, Random Forest, Gradient Boosting, and XGBoost; tuned via `RandomizedSearchCV` / `GridSearchCV`.
        4. **Class Imbalance Investigation:** Benchmarked `class_weight='balanced'`, `SMOTE` (strictly inside CV folds), and out-of-fold threshold tuning.
        5. **Explainability & Serving:** Global + local SHAP explanations served via a decoupled **FastAPI** backend (`POST /predict`) consumed by this **Streamlit** UI.
        """
    )

# ==============================================================================
# B. WEATHER PREDICTION
# ==============================================================================
elif section == "B. Weather Prediction":
    st.title("🌦️ Live Rainfall Prediction")
    st.caption("Predictions are sent to the FastAPI backend (`POST /predict`) using the saved ML pipeline.")

    # Real sample presets from data/Rainfall.csv (rows 2 and 7)
    rain_sample = df.iloc[2][RAW_FEATURE_COLUMNS].to_dict()
    dry_sample = df.iloc[7][RAW_FEATURE_COLUMNS].to_dict()

    if "weather_form" not in st.session_state:
        st.session_state.weather_form = {k: float(v) for k, v in rain_sample.items()}

    pcol1, pcol2, _ = st.columns([1, 1, 3])
    if pcol1.button("Load Rainy Day Example (Dataset Row 2)"):
        st.session_state.weather_form = {k: float(v) for k, v in rain_sample.items()}
    if pcol2.button("Load Dry Day Example (Dataset Row 7)"):
        st.session_state.weather_form = {k: float(v) for k, v in dry_sample.items()}

    wf = st.session_state.weather_form
    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        pressure = c1.number_input("Pressure (hPa)", min_value=850.0, max_value=1100.0, value=float(wf["pressure"]), step=0.1)
        maxtemp = c1.number_input("Max Temperature (°C)", min_value=-50.0, max_value=60.0, value=float(wf["maxtemp"]), step=0.1)
        temparature = c1.number_input("Observed Temperature (°C)", min_value=-50.0, max_value=60.0, value=float(wf["temparature"]), step=0.1)
        mintemp = c1.number_input("Min Temperature (°C)", min_value=-60.0, max_value=55.0, value=float(wf["mintemp"]), step=0.1)

        dewpoint = c2.number_input("Dew Point (°C)", min_value=-60.0, max_value=50.0, value=float(wf["dewpoint"]), step=0.1)
        humidity = c2.number_input("Humidity (%)", min_value=0.0, max_value=100.0, value=float(wf["humidity"]), step=1.0)
        cloud = c2.number_input("Cloud Cover (%)", min_value=0.0, max_value=100.0, value=float(wf["cloud"]), step=1.0)

        sunshine = c3.number_input("Sunshine (hours)", min_value=0.0, max_value=24.0, value=float(wf["sunshine"]), step=0.1)
        winddirection = c3.number_input("Wind Direction (degrees)", min_value=0.0, max_value=360.0, value=float(wf["winddirection"]), step=10.0)
        windspeed = c3.number_input("Wind Speed (km/h)", min_value=0.0, max_value=250.0, value=float(wf["windspeed"]), step=0.5)

        allow_local_fallback = st.checkbox(
            "Fallback to local in-process predictor if FastAPI server is offline",
            value=False,
        )
        submitted = st.form_submit_button("Predict Rainfall", type="primary")

    if submitted:
        payload = {
            "pressure": pressure,
            "maxtemp": maxtemp,
            "temparature": temparature,
            "mintemp": mintemp,
            "dewpoint": dewpoint,
            "humidity": humidity,
            "cloud": cloud,
            "sunshine": sunshine,
            "winddirection": winddirection,
            "windspeed": windspeed,
        }
        st.session_state.weather_form = payload

        result = None
        source_used = "FastAPI Backend"
        try:
            resp = requests.post(f"{api_url.rstrip('/')}/predict", json=payload, timeout=5.0)
            if resp.status_code == 200:
                result = resp.json()
            else:
                st.error(f"API Validation/Server Error (HTTP {resp.status_code}): {resp.json().get('detail', resp.text)}")
        except requests.RequestException as exc:
            if allow_local_fallback:
                try:
                    result = predict_rainfall(payload)
                    source_used = "Local Fallback (FastAPI offline)"
                    st.info("FastAPI server was unreachable; used local `src.predict.predict_rainfall` fallback.")
                except ValueError as val_exc:
                    st.error(f"Invalid input: {val_exc}")
            else:
                st.error(
                    f"Could not reach FastAPI backend at `{api_url}` ({exc}). "
                    "Start the backend with `uvicorn api.main:app --reload` or enable the local fallback checkbox."
                )

        if result is not None:
            st.markdown("---")
            r1, r2, r3 = st.columns(3)
            if result["prediction"] == 1:
                r1.error(f"### Prediction: 🌧️ {result['label']}")
            else:
                r1.success(f"### Prediction: ☀️ {result['label']}")
            r2.metric("Probability of Rainfall", f"{result['probability_rain'] * 100:.1f}%")
            r3.metric("Probability of No Rainfall", f"{result['probability_no_rain'] * 100:.1f}%")

            st.progress(float(result["probability_rain"]))
            st.caption(
                f"Model: **{result['model_name']}** | Decision Threshold: `{result['threshold_used']}` | Source: {source_used}"
            )

            factors = result.get("top_factors", [])
            if factors:
                st.subheader("Why Did the Model Predict This? (Local SHAP Contributions)")
                fdf = pd.DataFrame(factors)
                fig, ax = plt.subplots(figsize=(8, 3.5))
                colors = ["#d95f02" if v >= 0 else "#2e86ab" for v in fdf["shap_impact"]]
                ax.barh(fdf["feature"][::-1], fdf["shap_impact"][::-1], color=colors[::-1])
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("SHAP Impact on Rainfall Log-Odds (+ pushes toward Rain, - pushes toward No Rain)")
                ax.set_title("Top Contributing Weather Factors for This Prediction")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(fdf, use_container_width=True, hide_index=True)

            st.caption(result["disclaimer"])

# ==============================================================================
# C. DATA ANALYSIS
# ==============================================================================
elif section == "C. Data Analysis":
    st.title("📊 Exploratory Data Analysis")
    st.markdown("All charts and statistics below are computed directly from `data/Rainfall.csv`.")

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Target Class Distribution")
        counts = df["rainfall_label"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.6))
        sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, palette=["#2e86ab", "#d95f02"], ax=ax)
        ax.set_ylabel("Count")
        for i, v in enumerate(counts.values):
            ax.text(i, v + 3, f"{v} ({v / len(df) * 100:.1f}%)", ha="center", fontweight="bold")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Rainy days (249) outnumber dry days (117) by ~2.13:1, making `No Rainfall` the minority class.")

    with col2:
        st.subheader("Feature Relationship with Rainfall")
        selected_feat = st.selectbox("Select Weather Feature", RAW_FEATURE_COLUMNS, index=6)
        fig, ax = plt.subplots(figsize=(5, 3.6))
        sns.boxplot(data=df, x="rainfall_label", y=selected_feat, hue="rainfall_label", legend=False, palette=["#2e86ab", "#d95f02"], ax=ax)
        ax.set_xlabel("")
        ax.set_title(f"{selected_feat} by Rainfall Outcome")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("Feature Distribution Explorer")
    dist_feat = st.selectbox("Inspect Distribution for Feature", RAW_FEATURE_COLUMNS, index=7)
    fig, ax = plt.subplots(figsize=(9, 3.5))
    sns.histplot(data=df, x=dist_feat, hue="rainfall_label", kde=True, bins=22, palette={"No Rainfall": "#2e86ab", "Rainfall": "#d95f02"}, ax=ax)
    ax.set_title(f"Distribution of {dist_feat} (Rainfall vs No Rainfall)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Correlation Heatmap")
    corr = df[RAW_FEATURE_COLUMNS + ["rainfall"]].corr()
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Key Data Insights")
    st.markdown(
        """
        - **Strongest individual correlations with rainfall:** `cloud` (`+0.63`), `sunshine` (`-0.55`), and `humidity` (`+0.49`).
        - **Multicollinearity:** Temperature variables (`maxtemp`, `temparature`, `mintemp`, `dewpoint`) correlate strongly (`0.90` to `0.99`).
        - **Domain signal:** Rainy days exhibit noticeably smaller diurnal temperature swings (`maxtemp - mintemp`) and smaller dewpoint depression (`temparature - dewpoint`, `r = -0.50`).
        """
    )

# ==============================================================================
# D. MODEL PERFORMANCE
# ==============================================================================
elif section == "D. Model Performance":
    st.title("📈 Model Performance & Evaluation")
    comp, cv_df, imb_df, _, metadata, test_eval, roc_curves, pr_curves, _ = load_evaluation_artifacts()

    st.info(
        f"**Selected Final Model (via 5-Fold CV Macro F1 on Training Split):** `{metadata['best_model_name']}` "
        f"(Test samples: `{metadata['test_samples']}` — `50` Rainfall / `24` No Rainfall)."
    )

    st.subheader("Hold-Out Test Set Model Comparison")
    display_cols = [
        "model", "accuracy", "balanced_accuracy", "precision_rain", "recall_rain",
        "f1_rain", "precision_no_rain", "recall_no_rain", "f1_no_rain",
        "f1_macro", "roc_auc", "pr_auc_rain",
    ]
    st.dataframe(comp[display_cols].round(4), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Confusion Matrix Inspector")
        chosen_model = st.selectbox("Select Model", list(test_eval.keys()), index=list(test_eval.keys()).index(metadata["best_model_name"]))
        cm = np.array(test_eval[chosen_model]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 3.8))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["No Rain (0)", "Rain (1)"], yticklabels=["No Rain (0)", "Rain (1)"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title(chosen_model)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader("Per-Class Metrics for Selected Model")
        m_info = test_eval[chosen_model]
        metrics_tbl = pd.DataFrame([
            {"Class": "No Rainfall (0 - Minority)", "Precision": m_info["precision_no_rain"], "Recall": m_info["recall_no_rain"], "F1-Score": m_info["f1_no_rain"]},
            {"Class": "Rainfall (1 - Majority)", "Precision": m_info["precision_rain"], "Recall": m_info["recall_rain"], "F1-Score": m_info["f1_rain"]},
            {"Class": "Macro Average", "Precision": (m_info["precision_no_rain"] + m_info["precision_rain"]) / 2, "Recall": m_info["balanced_accuracy"], "F1-Score": m_info["f1_macro"]},
        ]).round(4)
        st.dataframe(metrics_tbl, use_container_width=True, hide_index=True)
        st.metric("ROC-AUC", f"{m_info['roc_auc']:.4f}")
        st.metric("PR-AUC (Rainfall)", f"{m_info['pr_auc_rain']:.4f}")

    st.subheader("ROC Curves & Precision-Recall Curves (Hold-Out Test Set)")
    curve_models = [
        "Logistic Regression (Orig 5 Baseline)",
        "Logistic Regression (Balanced)",
        "Decision Tree",
        "Random Forest (Tuned)",
        "Gradient Boosting (Tuned)",
        "XGBoost",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8))
    for m in curve_models:
        if m in roc_curves:
            rc = roc_curves[m]
            axes[0].plot(rc["fpr"], rc["tpr"], label=f"{m} (AUC={rc['roc_auc']:.3f})")
        if m in pr_curves:
            pc = pr_curves[m]
            axes[1].plot(pc["recall"], pc["precision"], label=f"{m} (AP={pc['pr_auc_rain']:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)

    axes[1].set_title("Precision-Recall Curves (Rainfall)")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("5-Fold Stratified CV & Class Imbalance Experiments (Training Set)")
    st.dataframe(cv_df.round(4), use_container_width=True, hide_index=True)

# ==============================================================================
# E. MODEL EXPLAINABILITY
# ==============================================================================
elif section == "E. Model Explainability":
    st.title("🔍 Model Explainability (Feature Importance & SHAP)")
    _, _, _, fi_df, metadata, _, _, _, shap_npz = load_evaluation_artifacts()

    st.warning(
        "Note: Feature importance and SHAP values explain how the trained model weighs statistical associations "
        "in the dataset—they do **not** establish physical causation."
    )

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Random Forest Feature Importance")
        rf_sorted = fi_df.sort_values("rf_importance", ascending=True)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(rf_sorted["feature"], rf_sorted["rf_importance"], color="#3b75af")
        ax.set_xlabel("Gini Importance")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.subheader(f"Global Mean |SHAP| ({metadata['best_model_name']})")
        shap_sorted = fi_df.sort_values("mean_abs_shap", ascending=True)
        fig, ax = plt.subplots(figsize=(6, 4.5))
        ax.barh(shap_sorted["feature"], shap_sorted["mean_abs_shap"], color="#d95f02")
        ax.set_xlabel("Mean |SHAP Value| (Impact on Log-Odds)")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.subheader("SHAP Distribution Across Hold-Out Test Samples")
    shap_vals = shap_npz["shap_values"]
    feature_names = list(shap_npz["feature_names"])
    X_test_trans = pd.DataFrame(shap_npz["X_test_transformed"], columns=feature_names)
    y_prob = shap_npz["y_prob"]
    y_test = shap_npz["y_test"]

    top_feats = fi_df.sort_values("mean_abs_shap", ascending=False)["feature"].head(8).tolist()
    chosen_shap_feat = st.selectbox("Inspect SHAP Dependence for Feature", top_feats, index=0)
    fig, ax = plt.subplots(figsize=(8, 4))
    sc = ax.scatter(
        X_test_trans[chosen_shap_feat],
        shap_vals[:, feature_names.index(chosen_shap_feat)],
        c=y_prob,
        cmap="coolwarm",
        alpha=0.8,
    )
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8)
    ax.set_xlabel(f"{chosen_shap_feat} Value")
    ax.set_ylabel(f"SHAP Value for {chosen_shap_feat}")
    ax.set_title(f"SHAP Dependence Plot: {chosen_shap_feat}")
    fig.colorbar(sc, ax=ax, label="Predicted P(Rainfall)")
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader("Individual Test Sample Explanation")
    row_idx = st.slider("Select Test Sample Index (0–73)", min_value=0, max_value=len(y_test) - 1, value=0)
    actual_label = "Rainfall (1)" if y_test[row_idx] == 1 else "No Rainfall (0)"
    st.write(f"**Actual Outcome:** {actual_label} | **Predicted P(Rainfall):** `{y_prob[row_idx]:.4f}`")
    local_df = pd.DataFrame({
        "feature": feature_names,
        "value": np.round(X_test_trans.iloc[row_idx].values, 3),
        "shap_impact": np.round(shap_vals[row_idx], 4),
    }).sort_values("shap_impact", key=lambda s: np.abs(s), ascending=False)
    st.dataframe(local_df, use_container_width=True, hide_index=True)
