"""Evaluation on the untouched test set, curve generation, and SHAP explainability."""

import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd
import shap
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.config import MODELS_DIR, RAW_FEATURE_COLUMNS
from src.data_loader import get_feature_target_split, load_clean_data
from src.preprocessing import split_dataset


def _compute_metrics(
    y_true: pd.Series,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
) -> Dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "precision_rain": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "recall_rain": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "f1_rain": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "precision_no_rain": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "recall_no_rain": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_no_rain": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1_macro": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "f1_weighted": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc_rain": float(average_precision_score(y_true, y_prob)),
        "pr_auc_no_rain": float(average_precision_score(1 - y_true, 1.0 - y_prob)),
        "confusion_matrix": cm.tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["No Rainfall (0)", "Rainfall (1)"], output_dict=True
        ),
    }


def _transform_features(pipe: Any, X_df: pd.DataFrame) -> pd.DataFrame:
    """Apply only the preprocessing/feature-engineering steps of a fitted pipeline."""
    if "pre" in pipe.named_steps:
        return pipe.named_steps["pre"].transform(X_df)
    Xt = X_df.copy()
    for name, step in pipe.steps[:-1]:
        if name == "smote":
            continue
        Xt = step.transform(Xt)
    return Xt


def run_evaluation_pipeline(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Evaluate all fitted pipelines on the untouched hold-out test set and build SHAP artifacts."""
    df = load_clean_data()
    X, y = get_feature_target_split(df, feature_columns=RAW_FEATURE_COLUMNS)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    fitted_pipelines: Dict[str, Any] = joblib.load(models_dir / "candidate_pipelines.joblib")
    with open(models_dir / "model_metadata.json", "r", encoding="utf-8") as f:
        metadata = json.load(f)

    best_model_name = metadata["best_model_name"]
    optimal_threshold = float(metadata["optimal_threshold"])

    comparison_rows = []
    full_eval: Dict[str, Any] = {}
    roc_curves: Dict[str, Any] = {}
    pr_curves: Dict[str, Any] = {}
    confusion_matrices: Dict[str, Any] = {}

    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred_default = (y_prob >= 0.50).astype(int)
        metrics = _compute_metrics(y_test, y_pred_default, y_prob)

        full_eval[name] = metrics
        confusion_matrices[name] = metrics["confusion_matrix"]

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = {
            "fpr": [float(v) for v in fpr],
            "tpr": [float(v) for v in tpr],
            "roc_auc": metrics["roc_auc"],
        }

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_curves[name] = {
            "precision": [float(v) for v in prec],
            "recall": [float(v) for v in rec],
            "pr_auc_rain": metrics["pr_auc_rain"],
        }

        comparison_rows.append(
            {
                "model": name,
                "threshold": 0.50,
                "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "precision_rain": metrics["precision_rain"],
                "recall_rain": metrics["recall_rain"],
                "f1_rain": metrics["f1_rain"],
                "precision_no_rain": metrics["precision_no_rain"],
                "recall_no_rain": metrics["recall_no_rain"],
                "f1_no_rain": metrics["f1_no_rain"],
                "f1_macro": metrics["f1_macro"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc_rain": metrics["pr_auc_rain"],
            }
        )

    # Also evaluate the winning model with its CV-tuned threshold
    best_pipe = fitted_pipelines[best_model_name]
    best_prob = best_pipe.predict_proba(X_test)[:, 1]
    best_pred_opt = (best_prob >= optimal_threshold).astype(int)
    best_opt_metrics = _compute_metrics(y_test, best_pred_opt, best_prob)
    opt_label = f"{best_model_name} (Threshold={optimal_threshold:.2f})"
    full_eval[opt_label] = best_opt_metrics
    confusion_matrices[opt_label] = best_opt_metrics["confusion_matrix"]
    comparison_rows.append(
        {
            "model": opt_label,
            "threshold": optimal_threshold,
            "accuracy": best_opt_metrics["accuracy"],
            "balanced_accuracy": best_opt_metrics["balanced_accuracy"],
            "precision_rain": best_opt_metrics["precision_rain"],
            "recall_rain": best_opt_metrics["recall_rain"],
            "f1_rain": best_opt_metrics["f1_rain"],
            "precision_no_rain": best_opt_metrics["precision_no_rain"],
            "recall_no_rain": best_opt_metrics["recall_no_rain"],
            "f1_no_rain": best_opt_metrics["f1_no_rain"],
            "f1_macro": best_opt_metrics["f1_macro"],
            "roc_auc": best_opt_metrics["roc_auc"],
            "pr_auc_rain": best_opt_metrics["pr_auc_rain"],
        }
    )

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["f1_macro", "roc_auc"], ascending=False
    )
    comparison_df.to_csv(models_dir / "model_comparison.csv", index=False)

    with open(models_dir / "test_evaluation.json", "w", encoding="utf-8") as f:
        json.dump(full_eval, f, indent=2)
    with open(models_dir / "roc_curves.json", "w", encoding="utf-8") as f:
        json.dump(roc_curves, f, indent=2)
    with open(models_dir / "pr_curves.json", "w", encoding="utf-8") as f:
        json.dump(pr_curves, f, indent=2)
    with open(models_dir / "confusion_matrices.json", "w", encoding="utf-8") as f:
        json.dump(confusion_matrices, f, indent=2)

    # Feature importance from Random Forest (Tuned or Balanced)
    rf_key = "Random Forest (Tuned)" if "Random Forest (Tuned)" in fitted_pipelines else "Random Forest"
    rf_pipe = fitted_pipelines[rf_key]
    rf_features = list(
        rf_pipe.named_steps["pre"].named_steps["feature_engineering"].get_feature_names_out()
    )
    rf_importances = rf_pipe.named_steps["clf"].feature_importances_
    fi_df = pd.DataFrame(
        {"feature": rf_features, "rf_importance": rf_importances}
    ).sort_values("rf_importance", ascending=False)

    # SHAP explainability for the selected final model
    X_train_trans = _transform_features(best_pipe, X_train)
    X_test_trans = _transform_features(best_pipe, X_test)
    clf = best_pipe.named_steps["clf"]
    feature_names = list(X_test_trans.columns)

    if hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(clf, X_train_trans)
        shap_vals = explainer.shap_values(X_test_trans)
        base_value = float(np.atleast_1d(explainer.expected_value)[0])
    else:
        explainer = shap.TreeExplainer(clf)
        raw_shap = explainer.shap_values(X_test_trans)
        if isinstance(raw_shap, list):
            shap_vals = np.asarray(raw_shap[1])
            base_value = float(np.atleast_1d(explainer.expected_value)[-1])
        elif np.asarray(raw_shap).ndim == 3:
            shap_vals = np.asarray(raw_shap)[:, :, 1]
            base_value = float(np.atleast_1d(explainer.expected_value)[-1])
        else:
            shap_vals = np.asarray(raw_shap)
            base_value = float(np.atleast_1d(explainer.expected_value)[0])

    mean_abs_shap = np.abs(shap_vals).mean(axis=0)
    shap_df = pd.DataFrame({"feature": feature_names, "mean_abs_shap": mean_abs_shap})
    fi_merged = fi_df.merge(shap_df, on="feature", how="outer").sort_values(
        "mean_abs_shap", ascending=False
    )
    fi_merged.to_csv(models_dir / "feature_importance.csv", index=False)

    np.savez(
        models_dir / "shap_values.npz",
        shap_values=shap_vals,
        X_test_transformed=X_test_trans.to_numpy(),
        feature_names=np.asarray(feature_names),
        base_value=np.asarray([base_value]),
        y_test=y_test.to_numpy(),
        y_prob=best_prob,
    )

    shap_summary = {
        "model_name": best_model_name,
        "base_value": base_value,
        "test_samples": int(len(X_test)),
        "mean_abs_shap": [
            {"feature": row["feature"], "mean_abs_shap": float(row["mean_abs_shap"])}
            for _, row in shap_df.sort_values("mean_abs_shap", ascending=False).iterrows()
        ],
    }
    with open(models_dir / "shap_summary.json", "w", encoding="utf-8") as f:
        json.dump(shap_summary, f, indent=2)

    metadata["test_samples"] = int(len(X_test))
    metadata["test_class_counts"] = {
        "no_rainfall_0": int((y_test == 0).sum()),
        "rainfall_1": int((y_test == 1).sum()),
    }
    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    return {
        "comparison": comparison_df,
        "best_model_name": best_model_name,
        "optimal_threshold": optimal_threshold,
        "feature_importance": fi_merged,
    }


if __name__ == "__main__":
    results = run_evaluation_pipeline()
    print(f"Evaluation complete for final model: {results['best_model_name']}")
    print("\nTest Set Model Comparison:")
    cols = [
        "model",
        "accuracy",
        "precision_rain",
        "recall_rain",
        "f1_rain",
        "recall_no_rain",
        "f1_no_rain",
        "f1_macro",
        "roc_auc",
        "pr_auc_rain",
    ]
    print(results["comparison"][cols].to_string(index=False))
