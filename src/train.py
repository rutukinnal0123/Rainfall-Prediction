"""Train and compare scikit-learn classification models using 5-fold Stratified CV and pickle."""

import pickle
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import (
    GridSearchCV,
    RandomizedSearchCV,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    CV_FOLDS,
    MODELS_DIR,
    ORIGINAL_BASELINE_FEATURES,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
)
from src.data_loader import get_feature_target_split, load_clean_data
from src.preprocessing import build_preprocessing_pipeline, split_dataset

warnings.filterwarnings("ignore", category=FutureWarning)

CV_SCORING = {
    "accuracy": "accuracy",
    "balanced_accuracy": "balanced_accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "f1_macro": "f1_macro",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def _summarize_cv(name: str, cv_out: Dict[str, np.ndarray], category: str) -> Dict[str, Any]:
    return {
        "model": name,
        "category": category,
        "cv_accuracy_mean": float(np.mean(cv_out["test_accuracy"])),
        "cv_balanced_acc_mean": float(np.mean(cv_out["test_balanced_accuracy"])),
        "cv_precision_mean": float(np.mean(cv_out["test_precision"])),
        "cv_recall_mean": float(np.mean(cv_out["test_recall"])),
        "cv_f1_rain_mean": float(np.mean(cv_out["test_f1"])),
        "cv_f1_macro_mean": float(np.mean(cv_out["test_f1_macro"])),
        "cv_roc_auc_mean": float(np.mean(cv_out["test_roc_auc"])),
        "cv_pr_auc_mean": float(np.mean(cv_out["test_pr_auc"])),
    }


def run_training_pipeline(models_dir: Path = MODELS_DIR) -> Dict[str, Any]:
    """Train baseline, candidate, balanced, and tuned models; save best pipeline with pickle."""
    models_dir.mkdir(parents=True, exist_ok=True)

    df = load_clean_data()
    X, y = get_feature_target_split(df, feature_columns=RAW_FEATURE_COLUMNS)
    X_train, _, y_train, _ = split_dataset(X, y)

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)

    models_to_compare: Dict[str, tuple[str, Pipeline]] = {
        "Logistic Regression (Orig 5 Baseline)": (
            "baseline",
            Pipeline(
                [
                    (
                        "pre",
                        build_preprocessing_pipeline(
                            use_feature_engineering=False,
                            scale_features=True,
                            input_columns=ORIGINAL_BASELINE_FEATURES,
                        ),
                    ),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        "Logistic Regression": (
            "candidate",
            Pipeline(
                [
                    ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=True)),
                    ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        "Logistic Regression (Balanced)": (
            "imbalance",
            Pipeline(
                [
                    ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=True)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000, class_weight="balanced", random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
        ),
        "Decision Tree": (
            "candidate",
            Pipeline(
                [
                    ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)),
                    ("clf", DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        "Random Forest": (
            "candidate",
            Pipeline(
                [
                    ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)),
                    ("clf", RandomForestClassifier(n_estimators=150, random_state=RANDOM_STATE)),
                ]
            ),
        ),
        "Random Forest (Balanced)": (
            "imbalance",
            Pipeline(
                [
                    ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=150, class_weight="balanced", random_state=RANDOM_STATE
                        ),
                    ),
                ]
            ),
        ),
        "Gradient Boosting": (
            "candidate",
            Pipeline(
                [
                    ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)),
                    ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
                ]
            ),
        ),
    }

    cv_records = []
    fitted_pipelines: Dict[str, Pipeline] = {}

    for name, (category, pipe) in models_to_compare.items():
        cv_out = cross_validate(pipe, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1)
        cv_records.append(_summarize_cv(name, cv_out, category))
        pipe.fit(X_train, y_train)
        fitted_pipelines[name] = pipe

    # Hyperparameter tuning with cross-validation (on training split only)
    rf_search = RandomizedSearchCV(
        estimator=Pipeline(
            [
                ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)),
                ("clf", RandomForestClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        param_distributions={
            "clf__n_estimators": [100, 150, 200],
            "clf__max_depth": [None, 4, 6, 8, 12],
            "clf__min_samples_split": [2, 5, 10],
            "clf__min_samples_leaf": [1, 2, 4],
            "clf__class_weight": [None, "balanced"],
        },
        n_iter=25,
        cv=cv,
        scoring="f1_macro",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    rf_search.fit(X_train, y_train)
    rf_tuned_cv = cross_validate(
        rf_search.best_estimator_, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1
    )
    cv_records.append(_summarize_cv("Random Forest (Tuned)", rf_tuned_cv, "tuned"))
    fitted_pipelines["Random Forest (Tuned)"] = rf_search.best_estimator_

    gb_search = RandomizedSearchCV(
        estimator=Pipeline(
            [
                ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=False)),
                ("clf", GradientBoostingClassifier(random_state=RANDOM_STATE)),
            ]
        ),
        param_distributions={
            "clf__n_estimators": [50, 100, 150],
            "clf__learning_rate": [0.03, 0.05, 0.1, 0.2],
            "clf__max_depth": [2, 3, 4],
            "clf__min_samples_leaf": [1, 3, 5],
            "clf__subsample": [0.8, 1.0],
        },
        n_iter=25,
        cv=cv,
        scoring="f1_macro",
        random_state=RANDOM_STATE,
        n_jobs=-1,
    )
    gb_search.fit(X_train, y_train)
    gb_tuned_cv = cross_validate(
        gb_search.best_estimator_, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1
    )
    cv_records.append(_summarize_cv("Gradient Boosting (Tuned)", gb_tuned_cv, "tuned"))
    fitted_pipelines["Gradient Boosting (Tuned)"] = gb_search.best_estimator_

    lr_search = GridSearchCV(
        estimator=Pipeline(
            [
                ("pre", build_preprocessing_pipeline(use_feature_engineering=True, scale_features=True)),
                ("clf", LogisticRegression(max_iter=1000, random_state=RANDOM_STATE)),
            ]
        ),
        param_grid={"clf__C": [0.1, 0.5, 1.0, 5.0, 10.0], "clf__class_weight": [None, "balanced"]},
        cv=cv,
        scoring="f1_macro",
        n_jobs=-1,
    )
    lr_search.fit(X_train, y_train)
    lr_tuned_cv = cross_validate(
        lr_search.best_estimator_, X_train, y_train, cv=cv, scoring=CV_SCORING, n_jobs=-1
    )
    cv_records.append(_summarize_cv("Logistic Regression (Tuned)", lr_tuned_cv, "tuned"))
    fitted_pipelines["Logistic Regression (Tuned)"] = lr_search.best_estimator_

    cv_df = pd.DataFrame(cv_records).sort_values(
        by=["cv_f1_macro_mean", "cv_roc_auc_mean"], ascending=False
    )
    cv_df.to_csv(models_dir / "cv_results.csv", index=False)

    best_model_name = str(cv_df.iloc[0]["model"])
    best_pipeline = fitted_pipelines[best_model_name]

    feature_names_out = list(
        best_pipeline.named_steps["pre"]
        .named_steps["feature_engineering"]
        .get_feature_names_out()
    )

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": "Highest 5-Fold Stratified CV Macro F1 on training split",
        "optimal_threshold": 0.50,
        "raw_features": RAW_FEATURE_COLUMNS,
        "engineered_features": feature_names_out,
        "train_samples": int(len(X_train)),
        "train_class_counts": {
            "no_rainfall_0": int((y_train == 0).sum()),
            "rainfall_1": int((y_train == 1).sum()),
        },
        "cv_folds": CV_FOLDS,
        "random_state": RANDOM_STATE,
        "tuning_results": {
            "Random Forest (Tuned)": {
                "best_cv_f1_macro": float(rf_search.best_score_),
                "best_params": rf_search.best_params_,
            },
            "Gradient Boosting (Tuned)": {
                "best_cv_f1_macro": float(gb_search.best_score_),
                "best_params": gb_search.best_params_,
            },
            "Logistic Regression (Tuned)": {
                "best_cv_f1_macro": float(lr_search.best_score_),
                "best_params": lr_search.best_params_,
            },
        },
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
    }

    with open(models_dir / "rainfall_model.pkl", "wb") as f:
        pickle.dump(best_pipeline, f)

    with open(models_dir / "baseline_model.pkl", "wb") as f:
        pickle.dump(fitted_pipelines["Logistic Regression (Orig 5 Baseline)"], f)

    with open(models_dir / "training_bundle.pkl", "wb") as f:
        pickle.dump({"pipelines": fitted_pipelines, "metadata": metadata}, f)

    return {"best_model_name": best_model_name, "cv_results": cv_df, "metadata": metadata}


if __name__ == "__main__":
    summary = run_training_pipeline()
    print(f"Selected final model: {summary['best_model_name']}")
    print("\n5-Fold CV Results (Training Set):")
    cols = ["model", "cv_accuracy_mean", "cv_f1_rain_mean", "cv_f1_macro_mean", "cv_roc_auc_mean"]
    print(summary["cv_results"][cols].to_string(index=False))
