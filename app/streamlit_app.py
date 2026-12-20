"""Simple, clean Streamlit app for Rainfall Prediction, EDA, and SHAP results."""

import pickle
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st

from src.config import MODELS_DIR, RAW_FEATURE_COLUMNS
from src.data_loader import load_clean_data
from src.predict import predict_rainfall

st.set_page_config(page_title="Rainfall Prediction", page_icon="🌧️", layout="wide")


@st.cache_data
def get_dataset() -> pd.DataFrame:
    df = load_clean_data()
    df["rainfall_label"] = df["rainfall"].map({0: "No Rainfall", 1: "Rainfall"})
    return df


@st.cache_data
def get_results():
    comp_df = pd.read_csv(MODELS_DIR / "model_comparison.csv")
    fi_df = pd.read_csv(MODELS_DIR / "feature_importance.csv")
    with open(MODELS_DIR / "evaluation_results.pkl", "rb") as f:
        eval_bundle = pickle.load(f)
    return comp_df, fi_df, eval_bundle


df = get_dataset()
comp_df, fi_df, eval_bundle = get_results()
metadata = eval_bundle["metadata"]

st.title("🌧️ Rainfall Prediction App")
st.caption(
    "Built with Python, Scikit-learn, Pickle, SHAP & Streamlit. "
    "Experimental ML demo trained on 366 daily weather observations (not an official weather forecast)."
)

tab_predict, tab_eda, tab_shap = st.tabs(
    ["🌦️ Predict Weather", "📊 Simple EDA & Shape", "📈 Model & SHAP Results"]
)

# ==============================================================================
# TAB 1: PREDICT WEATHER
# ==============================================================================
with tab_predict:
    st.subheader("Enter Today's Weather Values")

    rain_sample = df.iloc[2][RAW_FEATURE_COLUMNS].to_dict()
    dry_sample = df.iloc[7][RAW_FEATURE_COLUMNS].to_dict()

    if "weather_inputs" not in st.session_state:
        st.session_state.weather_inputs = {k: float(v) for k, v in rain_sample.items()}

    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Load Rainy Day Example"):
        st.session_state.weather_inputs = {k: float(v) for k, v in rain_sample.items()}
    if b2.button("Load Dry Day Example"):
        st.session_state.weather_inputs = {k: float(v) for k, v in dry_sample.items()}

    vals = st.session_state.weather_inputs
    with st.form("weather_form"):
        c1, c2 = st.columns(2)
        pressure = c1.number_input("Pressure (hPa)", 850.0, 1100.0, float(vals["pressure"]), step=0.1)
        maxtemp = c1.number_input("Max Temperature (°C)", -50.0, 60.0, float(vals["maxtemp"]), step=0.1)
        temparature = c1.number_input("Temperature (°C)", -50.0, 60.0, float(vals["temparature"]), step=0.1)
        mintemp = c1.number_input("Min Temperature (°C)", -60.0, 55.0, float(vals["mintemp"]), step=0.1)
        dewpoint = c1.number_input("Dew Point (°C)", -60.0, 50.0, float(vals["dewpoint"]), step=0.1)

        humidity = c2.number_input("Humidity (%)", 0.0, 100.0, float(vals["humidity"]), step=1.0)
        cloud = c2.number_input("Cloud Cover (%)", 0.0, 100.0, float(vals["cloud"]), step=1.0)
        sunshine = c2.number_input("Sunshine (hours)", 0.0, 24.0, float(vals["sunshine"]), step=0.1)
        winddirection = c2.number_input("Wind Direction (degrees)", 0.0, 360.0, float(vals["winddirection"]), step=10.0)
        windspeed = c2.number_input("Wind Speed (km/h)", 0.0, 250.0, float(vals["windspeed"]), step=0.5)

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
        st.session_state.weather_inputs = payload

        try:
            result = predict_rainfall(payload)
            st.markdown("---")
            r1, r2, r3 = st.columns(3)
            if result["prediction"] == 1:
                r1.error(f"### 🌧️ {result['label']}")
            else:
                r1.success(f"### ☀️ {result['label']}")
            r2.metric("Rainfall Probability", f"{result['probability_rain'] * 100:.1f}%")
            r3.metric("No-Rainfall Probability", f"{result['probability_no_rain'] * 100:.1f}%")
            st.progress(float(result["probability_rain"]))
            st.caption(f"Model: **{result['model_name']}** (loaded from `models/rainfall_model.pkl`)")

            factors = result.get("top_factors", [])
            if factors:
                st.subheader("Why Did the Model Predict This? (SHAP Impact)")
                fdf = pd.DataFrame(factors)
                fig, ax = plt.subplots(figsize=(7, 3.2))
                colors = ["#d95f02" if x >= 0 else "#2e86ab" for x in fdf["shap_impact"]]
                ax.barh(fdf["feature"][::-1], fdf["shap_impact"][::-1], color=colors[::-1])
                ax.axvline(0, color="black", linewidth=0.8)
                ax.set_xlabel("SHAP Impact (+ pushes toward Rain, - pushes toward No Rain)")
                plt.tight_layout()
                st.pyplot(fig)
                plt.close(fig)
                st.dataframe(fdf, use_container_width=True, hide_index=True)
        except ValueError as err:
            st.error(f"Invalid weather input: {err}")

# ==============================================================================
# TAB 2: SIMPLE EDA & DATASET SHAPE
# ==============================================================================
with tab_eda:
    st.subheader("Dataset Overview & Shape")
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Dataset Shape", f"{df.shape[0]} rows × {df.shape[1]-1} cols")
    m2.metric("Rainfall ('yes')", f"{int((df['rainfall'] == 1).sum())} (68.0%)")
    m3.metric("No Rainfall ('no')", f"{int((df['rainfall'] == 0).sum())} (32.0%)")
    m4.metric("Missing / Duplicates", f"{int(df.isna().sum().sum())} / {int(df.duplicated().sum())}")

    with st.expander("Preview Dataset & Summary Statistics"):
        st.dataframe(df[RAW_FEATURE_COLUMNS + ["rainfall_label"]].head(10), use_container_width=True)
        st.dataframe(df[RAW_FEATURE_COLUMNS].describe().T.round(2), use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**1. Target Class Distribution**")
        counts = df["rainfall_label"].value_counts()
        fig, ax = plt.subplots(figsize=(5, 3.4))
        sns.barplot(x=counts.index, y=counts.values, hue=counts.index, legend=False, palette=["#2e86ab", "#d95f02"], ax=ax)
        for i, v in enumerate(counts.values):
            ax.text(i, v + 3, str(v), ha="center", fontweight="bold")
        ax.set_ylabel("Days")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption("Rainy days (249) outnumber dry days (117), so accuracy alone can be misleading.")

    with c2:
        st.markdown("**2. Feature vs Rainfall**")
        chosen = st.selectbox("Pick a feature to compare", RAW_FEATURE_COLUMNS, index=6)
        fig, ax = plt.subplots(figsize=(5, 3.4))
        sns.boxplot(data=df, x="rainfall_label", y=chosen, hue="rainfall_label", legend=False, palette=["#2e86ab", "#d95f02"], ax=ax)
        ax.set_xlabel("")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("**3. Feature Correlation Heatmap**")
    corr = df[RAW_FEATURE_COLUMNS + ["rainfall"]].corr()
    fig, ax = plt.subplots(figsize=(9, 5))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, ax=ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("`cloud` (+0.63), `sunshine` (-0.55), and `humidity` (+0.49) show the strongest linear links with rainfall.")

# ==============================================================================
# TAB 3: MODEL & SHAP RESULTS
# ==============================================================================
with tab_shap:
    st.subheader("Model Performance Comparison (Test Set)")
    st.info(f"Selected Final Model (via 5-Fold CV Macro F1): **{metadata['best_model_name']}**")

    show_cols = [
        "model", "accuracy", "precision_rain", "recall_rain",
        "f1_rain", "recall_no_rain", "f1_macro", "roc_auc",
    ]
    st.dataframe(comp_df[show_cols].round(4), use_container_width=True, hide_index=True)

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(f"**Confusion Matrix ({metadata['best_model_name']})**")
        cm = np.array(eval_bundle["test_evaluation"][metadata["best_model_name"]]["confusion_matrix"])
        fig, ax = plt.subplots(figsize=(4.5, 3.5))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False, xticklabels=["No Rain", "Rain"], yticklabels=["No Rain", "Rain"], ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with c2:
        st.markdown("**Global SHAP Feature Importance**")
        shap_sorted = fi_df.sort_values("mean_abs_shap", ascending=True)
        fig, ax = plt.subplots(figsize=(5.5, 3.8))
        ax.barh(shap_sorted["feature"], shap_sorted["mean_abs_shap"], color="#d95f02")
        ax.set_xlabel("Mean |SHAP Value|")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.caption(
        "SHAP values show how strongly each weather feature influences model predictions "
        "(statistical association, not physical causation)."
    )
