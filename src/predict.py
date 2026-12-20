"""Reusable prediction and local SHAP explanation using saved pickle artifacts."""

import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import shap

from src.config import CLASS_LABELS, MODELS_DIR
from src.preprocessing import validate_weather_input


@lru_cache(maxsize=2)
def load_artifacts(models_dir: str = str(MODELS_DIR)) -> Tuple[Any, Dict[str, Any], Any]:
    """Load saved pipeline pickle, metadata, and SHAP TreeExplainer."""
    base = Path(models_dir)
    model_path = base / "rainfall_model.pkl"
    eval_path = base / "evaluation_results.pkl"
    train_bundle_path = base / "training_bundle.pkl"

    if not model_path.exists():
        raise FileNotFoundError(
            f"Saved model not found at {model_path}. Run `python -m src.train` first."
        )

    with open(model_path, "rb") as f:
        pipeline = pickle.load(f)

    if eval_path.exists():
        with open(eval_path, "rb") as f:
            metadata = pickle.load(f)["metadata"]
    elif train_bundle_path.exists():
        with open(train_bundle_path, "rb") as f:
            metadata = pickle.load(f)["metadata"]
    else:
        metadata = {"best_model_name": type(pipeline.named_steps["clf"]).__name__, "optimal_threshold": 0.5}

    clf = pipeline.named_steps["clf"]
    explainer = None if hasattr(clf, "coef_") else shap.TreeExplainer(clf)
    return pipeline, metadata, explainer


def _explain_instance(
    pipeline: Any,
    explainer: Any,
    input_df: pd.DataFrame,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """Compute top SHAP feature impacts for a single observation."""
    if explainer is None:
        return []

    transformed = pipeline.named_steps["pre"].transform(input_df)
    raw_shap = explainer.shap_values(transformed)

    if isinstance(raw_shap, list):
        vals = np.asarray(raw_shap[1])[0]
    elif np.asarray(raw_shap).ndim == 3:
        vals = np.asarray(raw_shap)[0, :, 1]
    else:
        vals = np.asarray(raw_shap)[0]

    items = [
        {
            "feature": str(feat),
            "feature_value": round(float(val), 3),
            "shap_impact": round(float(shap_impact), 4),
            "direction": "Increases rain likelihood" if shap_impact >= 0 else "Decreases rain likelihood",
        }
        for feat, val, shap_impact in zip(transformed.columns, transformed.iloc[0].values, vals)
    ]
    items.sort(key=lambda x: abs(x["shap_impact"]), reverse=True)
    return items[:top_k]


def predict_rainfall(
    weather_input: Dict[str, float],
    threshold: Optional[float] = None,
    models_dir: Path = MODELS_DIR,
) -> Dict[str, Any]:
    """Validate weather input, apply saved pipeline, and return prediction + SHAP drivers."""
    validated_df = validate_weather_input(weather_input)
    pipeline, metadata, explainer = load_artifacts(str(models_dir))

    used_threshold = (
        float(threshold) if threshold is not None else float(metadata.get("optimal_threshold", 0.5))
    )
    probs = pipeline.predict_proba(validated_df)[0]
    prob_no_rain = float(probs[0])
    prob_rain = float(probs[1])
    pred_class = int(prob_rain >= used_threshold)

    return {
        "prediction": pred_class,
        "label": CLASS_LABELS[pred_class],
        "probability_rain": round(prob_rain, 4),
        "probability_no_rain": round(prob_no_rain, 4),
        "threshold_used": round(used_threshold, 4),
        "model_name": metadata["best_model_name"],
        "top_factors": _explain_instance(pipeline, explainer, validated_df, top_k=5),
        "disclaimer": (
            "Experimental ML prediction trained on 366 daily historical observations; "
            "not an official meteorological forecast."
        ),
    }
