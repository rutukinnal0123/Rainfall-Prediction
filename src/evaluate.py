"""Evaluate trained models on the untouched hold-out test set and compute SHAP values."""

import pickle
from pathlib import Path
from typing import Any, Dict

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


def _compute_metrics(y_true: pd.Series, y_pred: np.ndarray, y_prob: np.ndarray) -> Dict[str, Any]:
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
        "roc_auc": float(roc_auc_score(y_true, y_prob)),
        "pr_auc_rain": float(average_precision_score(y_true, y_prob)),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist(),
        "classification_report": classification_report(
            y_true, y_pred, target_names=["No Rainfall (0)", "Rainfall (1)"], output_dict=True
        ),
    }


def run_evaluation_pipeline(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Evaluate all fitted models on the 20% test split and save pickle/CSV results."""
    df = load_clean_data()
    X, y = get_feature_target_split(df, feature_columns=RAW_FEATURE_COLUMNS)
    X_train, X_test, y_train, y_test = split_dataset(X, y)

    with open(models_dir / "training_bundle.pkl", "rb") as f:
        bundle = pickle.load(f)

    fitted_pipelines: Dict[str, Any] = bundle["pipelines"]
    metadata: Dict[str, Any] = bundle["metadata"]
    best_model_name = metadata["best_model_name"]

    comparison_rows = []
    test_eval: Dict[str, Any] = {}
    roc_curves: Dict[str, Any] = {}
    pr_curves: Dict[str, Any] = {}

    for name, pipe in fitted_pipelines.items():
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= 0.50).astype(int)
        metrics = _compute_metrics(y_test, y_pred, y_prob)
        test_eval[name] = metrics

        fpr, tpr, _ = roc_curve(y_test, y_prob)
        roc_curves[name] = {"fpr": fpr.tolist(), "tpr": tpr.tolist(), "roc_auc": metrics["roc_auc"]}

        prec, rec, _ = precision_recall_curve(y_test, y_prob)
        pr_curves[name] = {
            "precision": prec.tolist(),
            "recall": rec.tolist(),
            "pr_auc_rain": metrics["pr_auc_rain"],
        }

        comparison_rows.append(
            {
                "model": name,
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

    comparison_df = pd.DataFrame(comparison_rows).sort_values(
        by=["f1_macro", "roc_auc"], ascending=False
    )
    comparison_df.to_csv(models_dir / "model_comparison.csv", index=False)

    # Random Forest Feature Importance
    rf_key = "Random Forest (Tuned)" if "Random Forest (Tuned)" in fitted_pipelines else "Random Forest"
    rf_pipe = fitted_pipelines[rf_key]
    rf_features = list(
        rf_pipe.named_steps["pre"].named_steps["feature_engineering"].get_feature_names_out()
    )
    fi_df = pd.DataFrame(
        {"feature": rf_features, "rf_importance": rf_pipe.named_steps["clf"].feature_importances_}
    )

    # SHAP Explanations for final model
    best_pipe = fitted_pipelines[best_model_name]
    X_train_trans = best_pipe.named_steps["pre"].transform(X_train)
    X_test_trans = best_pipe.named_steps["pre"].transform(X_test)
    clf = best_pipe.named_steps["clf"]
    feature_names = list(X_test_trans.columns)

    if hasattr(clf, "coef_"):
        explainer = shap.LinearExplainer(clf, X_train_trans)
        shap_vals = np.asarray(explainer.shap_values(X_test_trans))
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

    shap_df = pd.DataFrame(
        {"feature": feature_names, "mean_abs_shap": np.abs(shap_vals).mean(axis=0)}
    )
    fi_merged = fi_df.merge(shap_df, on="feature", how="outer").sort_values(
        "mean_abs_shap", ascending=False
    )
    fi_merged.to_csv(models_dir / "feature_importance.csv", index=False)

    metadata["test_samples"] = int(len(X_test))
    metadata["test_class_counts"] = {
        "no_rainfall_0": int((y_test == 0).sum()),
        "rainfall_1": int((y_test == 1).sum()),
    }

    eval_bundle = {
        "metadata": metadata,
        "test_evaluation": test_eval,
        "roc_curves": roc_curves,
        "pr_curves": pr_curves,
        "shap": {
            "shap_values": shap_vals,
            "X_test_transformed": X_test_trans.to_numpy(),
            "feature_names": feature_names,
            "base_value": base_value,
            "y_test": y_test.to_numpy(),
            "y_prob": best_pipe.predict_proba(X_test)[:, 1],
        },
    }
    with open(models_dir / "evaluation_results.pkl", "wb") as f:
        pickle.dump(eval_bundle, f)

    return {
        "comparison": comparison_df,
        "best_model_name": best_model_name,
        "feature_importance": fi_merged,
    }


if __name__ == "__main__":
    results = run_evaluation_pipeline()
    print(f"Evaluation complete for final model: {results['best_model_name']}")
    cols = [
        "model",
        "accuracy",
        "precision_rain",
        "recall_rain",
        "f1_rain",
        "recall_no_rain",
        "f1_macro",
        "roc_auc",
    ]
    print(results["comparison"][cols].to_string(index=False))
