"""Train, evaluate, and persist regression and classification models for traffic volume and accident risk."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor

from preprocessing import (
    ACCIDENT_CATEGORICAL_FEATURES,
    ACCIDENT_NUMERIC_FEATURES,
    TRAFFIC_CATEGORICAL_FEATURES,
    TRAFFIC_NUMERIC_FEATURES,
    build_accident_preprocessor,
    build_traffic_preprocessor,
    clean_and_engineer_accident_features,
    clean_and_engineer_traffic_features,
)
from utils.data_loader import load_or_download_datasets

PROJECT_ROOT = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
ASSETS_DIR = PROJECT_ROOT / "assets"
SUMMARY_PATH = MODELS_DIR / "training_summary.json"


def _extract_feature_importance(pipeline: Pipeline, top_n: int = 15) -> List[Dict[str, Any]]:
    """Extract readable feature importances or standardized coefficient magnitudes from a fitted pipeline."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    raw_names = preprocessor.get_feature_names_out()
    clean_names = [
        name.replace("num__", "").replace("cat__", "")
        for name in raw_names
    ]

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        coef = np.asarray(model.coef_, dtype=float)
        importances = np.abs(coef.ravel() if coef.ndim > 1 else coef)
        total = importances.sum()
        if total > 0:
            importances = importances / total
    else:
        return []

    pairs = sorted(
        zip(clean_names, importances),
        key=lambda x: x[1],
        reverse=True,
    )[:top_n]
    return [{"feature": feat, "importance": round(float(val), 6)} for feat, val in pairs]


def _save_evaluation_plots(reg_results: Dict[str, Any], clf_results: Dict[str, Any]) -> None:
    """Save clean Matplotlib/Seaborn summary figures into assets/."""
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    plt.style.use("dark_background")

    # Regression R2 and RMSE plot
    reg_names = list(reg_results.keys())
    r2_vals = [reg_results[n]["metrics"]["R2"] for n in reg_names]
    rmse_vals = [reg_results[n]["metrics"]["RMSE"] for n in reg_names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.patch.set_facecolor("#0A1120")
    for ax in axes:
        ax.set_facecolor("#111C33")
    sns.barplot(x=reg_names, y=r2_vals, ax=axes[0], color="#00D4FF")
    axes[0].set_title("Regression Models: R² Score", color="#E6EDF7")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(x=reg_names, y=rmse_vals, ax=axes[1], color="#38BDF8")
    axes[1].set_title("Regression Models: RMSE (vehicles/hr)", color="#E6EDF7")
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "regression_comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)

    # Classification F1 and ROC-AUC plot
    clf_names = list(clf_results.keys())
    f1_vals = [clf_results[n]["metrics"]["F1"] for n in clf_names]
    auc_vals = [clf_results[n]["metrics"]["ROC_AUC"] or 0.0 for n in clf_names]

    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    fig.patch.set_facecolor("#0A1120")
    for ax in axes:
        ax.set_facecolor("#111C33")
    sns.barplot(x=clf_names, y=f1_vals, ax=axes[0], color="#00D4FF")
    axes[0].set_title("Classification Models: F1-Score", color="#E6EDF7")
    axes[0].set_ylim(0, 1.05)
    axes[0].tick_params(axis="x", rotation=15)

    sns.barplot(x=clf_names, y=auc_vals, ax=axes[1], color="#38BDF8")
    axes[1].set_title("Classification Models: ROC-AUC", color="#E6EDF7")
    axes[1].set_ylim(0, 1.05)
    axes[1].tick_params(axis="x", rotation=15)
    plt.tight_layout()
    fig.savefig(ASSETS_DIR / "classification_comparison.png", dpi=150, facecolor=fig.get_facecolor())
    plt.close(fig)


def train_regression_models(traffic_clean: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train and evaluate all traffic volume regression models without temporal leakage."""
    feature_cols = TRAFFIC_NUMERIC_FEATURES + TRAFFIC_CATEGORICAL_FEATURES
    ordered = traffic_clean.sort_values("date_time").reset_index(drop=True)
    X = ordered[feature_cols]
    y = ordered["traffic_volume"].astype(float)

    split_idx = int(len(ordered) * 0.80)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    model_specs = {
        "Linear Regression": (
            "reg_linear_regression.joblib",
            LinearRegression(),
        ),
        "Decision Tree Regressor": (
            "reg_decision_tree.joblib",
            DecisionTreeRegressor(max_depth=12, min_samples_leaf=5, random_state=42),
        ),
        "Random Forest Regressor": (
            "reg_random_forest.joblib",
            RandomForestRegressor(
                n_estimators=120,
                max_depth=16,
                min_samples_leaf=3,
                n_jobs=-1,
                random_state=42,
            ),
        ),
    }

    results: Dict[str, Any] = {}
    for display_name, (filename, estimator) in model_specs.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_traffic_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = np.clip(pipeline.predict(X_test), 0.0, None)

        mae = float(mean_absolute_error(y_test, preds))
        mse = float(mean_squared_error(y_test, preds))
        rmse = float(np.sqrt(mse))
        r2 = float(r2_score(y_test, preds))

        model_path = MODELS_DIR / filename
        joblib.dump(pipeline, model_path)

        # Keep a compact sample of actual vs predicted for diagnostic plotting
        sample_step = max(1, len(y_test) // 250)
        results[display_name] = {
            "model_file": filename,
            "metrics": {
                "MAE": round(mae, 2),
                "MSE": round(mse, 2),
                "RMSE": round(rmse, 2),
                "R2": round(r2, 4),
            },
            "feature_importance": _extract_feature_importance(pipeline, top_n=15),
            "sample_actual": [round(float(v), 1) for v in y_test.iloc[::sample_step].tolist()[:250]],
            "sample_predicted": [round(float(v), 1) for v in preds[::sample_step].tolist()[:250]],
        }

    best_model = max(results.items(), key=lambda item: item[1]["metrics"]["R2"])[0]
    split_info = {
        "split_strategy": "Chronological 80/20 split (no future leakage)",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "best_model": best_model,
    }
    return results, split_info


def train_classification_models(accident_clean: pd.DataFrame) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """Train and evaluate all accident severity-risk classification models."""
    feature_cols = ACCIDENT_NUMERIC_FEATURES + ACCIDENT_CATEGORICAL_FEATURES
    X = accident_clean[feature_cols]
    y = accident_clean["severe_risk"].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )

    model_specs = {
        "Logistic Regression": (
            "clf_logistic_regression.joblib",
            LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42),
        ),
        "Decision Tree Classifier": (
            "clf_decision_tree.joblib",
            DecisionTreeClassifier(
                max_depth=5,
                min_samples_leaf=60,
                class_weight="balanced",
                random_state=42,
            ),
        ),
        "Random Forest Classifier": (
            "clf_random_forest.joblib",
            RandomForestClassifier(
                n_estimators=120,
                max_depth=14,
                min_samples_leaf=5,
                class_weight="balanced",
                n_jobs=-1,
                random_state=42,
            ),
        ),
    }

    results: Dict[str, Any] = {}
    for display_name, (filename, estimator) in model_specs.items():
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_accident_preprocessor()),
                ("model", estimator),
            ]
        )
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        probs = pipeline.predict_proba(X_test)[:, 1] if hasattr(pipeline, "predict_proba") else None

        acc = float(accuracy_score(y_test, preds))
        prec = float(precision_score(y_test, preds, zero_division=0))
        rec = float(recall_score(y_test, preds, zero_division=0))
        f1 = float(f1_score(y_test, preds, zero_division=0))
        roc_auc = float(roc_auc_score(y_test, probs)) if probs is not None and len(np.unique(y_test)) > 1 else None
        cm = confusion_matrix(y_test, preds, labels=[0, 1]).tolist()

        model_path = MODELS_DIR / filename
        joblib.dump(pipeline, model_path)

        results[display_name] = {
            "model_file": filename,
            "metrics": {
                "Accuracy": round(acc, 4),
                "Precision": round(prec, 4),
                "Recall": round(rec, 4),
                "F1": round(f1, 4),
                "ROC_AUC": round(roc_auc, 4) if roc_auc is not None else None,
            },
            "confusion_matrix": cm,
            "feature_importance": _extract_feature_importance(pipeline, top_n=15),
        }

    best_model = max(
        results.items(),
        key=lambda item: (item[1]["metrics"]["ROC_AUC"] or 0.0, item[1]["metrics"]["F1"]),
    )[0]
    split_info = {
        "split_strategy": "Stratified 80/20 train-test split",
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "positive_rate_pct": round(float(y.mean() * 100.0), 2),
        "best_model": best_model,
    }
    return results, split_info


def run_training_pipeline(force_download: bool = False) -> Dict[str, Any]:
    """Execute full data loading, preprocessing, training, evaluation, and artifact persistence."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    ASSETS_DIR.mkdir(parents=True, exist_ok=True)

    raw_traffic, raw_accidents, dataset_meta = load_or_download_datasets(force_download=force_download)

    traffic_clean, traffic_report = clean_and_engineer_traffic_features(raw_traffic)
    accident_clean, accident_report = clean_and_engineer_accident_features(raw_accidents)

    reg_results, reg_split = train_regression_models(traffic_clean)
    clf_results, clf_split = train_classification_models(accident_clean)

    _save_evaluation_plots(reg_results, clf_results)

    summary = {
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "datasets": dataset_meta,
        "preprocessing_reports": {
            "traffic": traffic_report,
            "accidents": accident_report,
        },
        "regression": {
            "target": "traffic_volume",
            "split": reg_split,
            "models": reg_results,
        },
        "classification": {
            "target": "severe_risk (1 = Serious / Fatal Accident, 0 = Slight Accident)",
            "split": clf_split,
            "models": clf_results,
        },
        "ui_options": {
            "traffic_weather_main": sorted(traffic_clean["weather_main"].dropna().unique().tolist()),
            "accident_weather": sorted(accident_clean["weather_condition"].value_counts().head(10).index.tolist()),
            "accident_lighting": sorted(accident_clean["lighting_condition"].value_counts().head(8).index.tolist()),
            "accident_surface": sorted(accident_clean["roadway_surface_cond"].value_counts().head(8).index.tolist()),
            "accident_control": sorted(accident_clean["traffic_control_device"].value_counts().head(10).index.tolist()),
            "accident_road_type": sorted(accident_clean["road_type"].value_counts().head(8).index.tolist()),
        },
    }

    SUMMARY_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    summary = run_training_pipeline()
    print("=== TRAINING COMPLETE ===")
    print("Traffic dataset:", summary["datasets"]["traffic"]["dataset_name"], "| synthetic:", summary["datasets"]["traffic"]["is_synthetic"])
    print("Accident dataset:", summary["datasets"]["accidents"]["dataset_name"], "| synthetic:", summary["datasets"]["accidents"]["is_synthetic"])
    print("\n--- Regression Results ---")
    for name, info in summary["regression"]["models"].items():
        print(f"{name}: {info['metrics']}")
    print("\n--- Classification Results ---")
    for name, info in summary["classification"]["models"].items():
        print(f"{name}: {info['metrics']} | CM={info['confusion_matrix']}")
