"""Reusable prediction and per-instance SHAP explanation module."""

import json
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

from src.config import CLASS_LABELS, MODELS_DIR
from src.preprocessing import validate_weather_input


@lru_cache(maxsize=2)
def load_artifacts(models_dir: str = str(MODELS_DIR)) -> Tuple[Any, Dict[str, Any], Any]:
    """Load saved preprocessing+model pipeline, metadata, and SHAP explainer."""
    base = Path(models_dir)
    pipeline_path = base / "best_model_pipeline.joblib"
    metadata_path = base / "model_metadata.json"

    if not pipeline_path.exists():
        raise FileNotFoundError(
            f"Saved model pipeline not found at {pipeline_path}. Run `python -m src.train` first."
        )
    if not metadata_path.exists():
        raise FileNotFoundError(
            f"Model metadata not found at {metadata_path}. Run `python -m src.train` first."
        )

    pipeline = joblib.load(pipeline_path)
    with open(metadata_path, "r", encoding="utf-8") as f:
        metadata = json.load(f)

    clf = pipeline.named_steps["clf"]
    if hasattr(clf, "coef_"):
        explainer = None
    else:
        explainer = shap.TreeExplainer(clf)

    return pipeline, metadata, explainer


def _explain_instance(
    pipeline: Any,
    explainer: Any,
    input_df: pd.DataFrame,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Compute local SHAP feature contributions for a single weather input."""
    if explainer is None:
        return []

    if "pre" in pipeline.named_steps:
        transformed = pipeline.named_steps["pre"].transform(input_df)
    else:
        transformed = input_df.copy()
        for name, step in pipeline.steps[:-1]:
            if name != "smote":
                transformed = step.transform(transformed)
    raw_shap = explainer.shap_values(transformed)

    if isinstance(raw_shap, list):
        vals = np.asarray(raw_shap[1])[0]
    elif np.asarray(raw_shap).ndim == 3:
        vals = np.asarray(raw_shap)[0, :, 1]
    else:
        vals = np.asarray(raw_shap)[0]

    items = []
    for feat, val, shap_impact in zip(transformed.columns, transformed.iloc[0].values, vals):
        items.append(
            {
                "feature": str(feat),
                "feature_value": round(float(val), 3),
                "shap_impact": round(float(shap_impact), 4),
                "direction": "Increases rain likelihood" if shap_impact >= 0 else "Decreases rain likelihood",
            }
        )

    items.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)
    return items[:top_k]


def predict_rainfall(
    weather_input: Dict[str, float],
    threshold: Optional[float] = None,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Validate input, run saved pipeline, and return prediction, probabilities, and explanation."""
    validated_df = validate_weather_input(weather_input)
    pipeline, metadata, explainer = load_artifacts(str(models_dir))

    used_threshold = (
        float(threshold) if threshold is not None else float(metadata.get("optimal_threshold", 0.5))
    )
    probs = pipeline.predict_proba(validated_df)[0]
    prob_no_rain = float(probs[0])
    prob_rain = float(probs[1])
    pred_class = int(prob_rain >= used_threshold)

    top_factors = _explain_instance(pipeline, explainer, validated_df, top_k=5)

    return {
        "prediction": pred_class,
        "label": CLASS_LABELS[pred_class],
        "probability_rain": round(prob_rain, 4),
        "probability_no_rain": round(prob_no_rain, 4),
        "threshold_used": round(used_threshold, 4),
        "model_name": metadata["best_model_name"],
        "top_factors": top_factors,
        "disclaimer": (
            "Experimental ML prediction trained on 366 daily historical observations; "
            "not an official meteorological forecast."
        ),
    }
