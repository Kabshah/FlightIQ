"""
MLflow Experiment Tracking — Flight Delay Prediction
=====================================================

Production training script with full MLflow experiment tracking and SHAP
explainability. Logs all parameters, metrics, models, and SHAP artifacts
to MLflow for reproducibility and comparison.

Usage:
    uv run python -m models.train_mlflow

What Gets Logged to MLflow:
    - All model hyperparameters
    - Classification metrics: Accuracy, F1, ROC-AUC, Overfit Gap
    - Regression metrics: MAE, RMSE, R², Overfit Gap
    - Best model artifacts (.joblib files)
    - SHAP summary plot (PNG)
    - SHAP feature importance (CSV)
    - Model metadata (JSON)
"""

import json
import logging
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")  # Non-interactive backend for saving plots
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor

logger = logging.getLogger(__name__)

# ============================================================
# CONSTANTS
# ============================================================
SEED: int = 42
TEST_SIZE: float = 0.2
SHAP_SAMPLE_SIZE: int = 5000

# Leakage-safe feature columns (available before departure)
FEATURE_COLS: list[str] = [
    "Month", "DayOfWeek", "DepDelay", "Distance",
    "is_weekend", "distance_bucket_encoded",
    "airline_encoded", "origin_encoded", "dest_encoded",
    "route_frequency", "airline_delay_rate",
]

TARGET_CLASS: str = "is_delayed"
TARGET_REG: str = "ArrDelay"

MLFLOW_EXPERIMENT: str = "Flight-Delay-Prediction"


def get_classifiers(scale_pos_weight: float) -> dict:
    """
    Return a dict of classifier name → (model instance, params dict).

    All models include anti-overfitting hyperparameters.
    scale_pos_weight handles class imbalance for XGBoost.

    Args:
        scale_pos_weight: Ratio of negative/positive class count

    Returns:
        Dict mapping model name to tuple of (estimator, params_dict)
    """
    return {
        "Logistic_Regression": {
            "model": LogisticRegression(
                random_state=SEED, max_iter=1000, C=1.0, solver="lbfgs",
            ),
            "params": {
                "C": 1.0, "solver": "lbfgs", "max_iter": 1000,
                "model_type": "LogisticRegression",
            },
        },
        "Random_Forest": {
            "model": RandomForestClassifier(
                n_estimators=200, max_depth=15, min_samples_leaf=20,
                max_features="sqrt", random_state=SEED, n_jobs=-1,
                class_weight="balanced",
            ),
            "params": {
                "n_estimators": 200, "max_depth": 15, "min_samples_leaf": 20,
                "max_features": "sqrt", "class_weight": "balanced",
                "model_type": "RandomForest",
            },
        },
        "XGBoost": {
            "model": XGBClassifier(
                n_estimators=300, learning_rate=0.1, max_depth=6,
                reg_alpha=0.1, reg_lambda=1.0, subsample=0.8,
                colsample_bytree=0.8, random_state=SEED,
                use_label_encoder=False, eval_metric="logloss",
                n_jobs=-1, scale_pos_weight=scale_pos_weight,
            ),
            "params": {
                "n_estimators": 300, "learning_rate": 0.1, "max_depth": 6,
                "reg_alpha": 0.1, "reg_lambda": 1.0, "subsample": 0.8,
                "colsample_bytree": 0.8,
                "scale_pos_weight": round(scale_pos_weight, 4),
                "model_type": "XGBoost",
            },
        },
        "LightGBM": {
            "model": LGBMClassifier(
                n_estimators=300, learning_rate=0.1, num_leaves=31,
                min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
                random_state=SEED, is_unbalance=True, verbose=-1, n_jobs=-1,
            ),
            "params": {
                "n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31,
                "min_child_samples": 20, "reg_alpha": 0.1, "reg_lambda": 1.0,
                "feature_fraction": 0.8, "bagging_fraction": 0.8,
                "is_unbalance": True, "model_type": "LightGBM",
            },
        },
    }


def get_regressors() -> dict:
    """Return a dict of regressor name → (model instance, params dict)."""
    return {
        "Ridge_Regression": {
            "model": Ridge(alpha=1.0, random_state=SEED),
            "params": {"alpha": 1.0, "model_type": "Ridge"},
        },
        "Random_Forest_Regressor": {
            "model": RandomForestRegressor(
                n_estimators=200, max_depth=15, min_samples_leaf=20,
                max_features="sqrt", random_state=SEED, n_jobs=-1,
            ),
            "params": {
                "n_estimators": 200, "max_depth": 15, "min_samples_leaf": 20,
                "max_features": "sqrt", "model_type": "RandomForest",
            },
        },
        "XGBoost_Regressor": {
            "model": XGBRegressor(
                n_estimators=300, learning_rate=0.1, max_depth=6,
                reg_alpha=0.1, reg_lambda=1.0, subsample=0.8,
                colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
            ),
            "params": {
                "n_estimators": 300, "learning_rate": 0.1, "max_depth": 6,
                "reg_alpha": 0.1, "reg_lambda": 1.0, "subsample": 0.8,
                "colsample_bytree": 0.8, "model_type": "XGBoost",
            },
        },
        "LightGBM_Regressor": {
            "model": LGBMRegressor(
                n_estimators=300, learning_rate=0.1, num_leaves=31,
                min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
                feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
                random_state=SEED, verbose=-1, n_jobs=-1,
            ),
            "params": {
                "n_estimators": 300, "learning_rate": 0.1, "num_leaves": 31,
                "min_child_samples": 20, "reg_alpha": 0.1, "reg_lambda": 1.0,
                "feature_fraction": 0.8, "bagging_fraction": 0.8,
                "model_type": "LightGBM",
            },
        },
    }


def compute_shap_values(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    artifact_dir: Path,
    model_name: str,
    task_type: str,
) -> None:
    """
    Compute SHAP values and save summary plot + importance CSV.

    Uses TreeExplainer for tree-based models (XGBoost, RF, LightGBM).
    Falls back to a no-op for linear models (not worth the compute).

    Args:
        pipeline: Trained sklearn Pipeline with scaler + model
        X_sample: Sample of test features (max 5000 rows)
        artifact_dir: Directory to save SHAP artifacts
        model_name: Name of the model for file naming
        task_type: 'classification' or 'regression'
    """
    try:
        # Extract the raw model from the pipeline
        raw_model = pipeline.named_steps["model"]

        # Scale the sample data using the pipeline's scaler
        scaler = pipeline.named_steps["scaler"]
        X_scaled = pd.DataFrame(
            scaler.transform(X_sample),
            columns=X_sample.columns,
            index=X_sample.index,
        )

        # Use TreeExplainer for tree-based models
        if hasattr(raw_model, "feature_importances_"):
            explainer = shap.TreeExplainer(raw_model)
            shap_values = explainer.shap_values(X_scaled)

            # For binary classification, shap_values might be a list
            if isinstance(shap_values, list):
                shap_values = shap_values[1]  # Use class 1 (delayed)

            # Save summary plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values, X_scaled,
                feature_names=X_sample.columns.tolist(),
                show=False,
            )
            plot_path = artifact_dir / f"shap_summary_{task_type}_{model_name}.png"
            plt.savefig(str(plot_path), bbox_inches="tight", dpi=150)
            plt.close()
            mlflow.log_artifact(str(plot_path))
            logger.info(f"Saved SHAP summary plot → {plot_path}")

            # Save bar plot
            plt.figure(figsize=(12, 8))
            shap.summary_plot(
                shap_values, X_scaled,
                feature_names=X_sample.columns.tolist(),
                plot_type="bar", show=False,
            )
            bar_path = artifact_dir / f"shap_bar_{task_type}_{model_name}.png"
            plt.savefig(str(bar_path), bbox_inches="tight", dpi=150)
            plt.close()
            mlflow.log_artifact(str(bar_path))
            logger.info(f"Saved SHAP bar plot → {bar_path}")

            # Save mean absolute SHAP values
            mean_shap = pd.DataFrame({
                "feature": X_sample.columns,
                "shap_importance": np.abs(shap_values).mean(axis=0),
            }).sort_values("shap_importance", ascending=False)

            csv_path = artifact_dir / f"shap_importance_{task_type}_{model_name}.csv"
            mean_shap.to_csv(csv_path, index=False)
            mlflow.log_artifact(str(csv_path))
            logger.info(f"Saved SHAP importance CSV → {csv_path}")

            # Log individual SHAP importances as metrics
            for _, row in mean_shap.iterrows():
                mlflow.log_metric(
                    f"shap_{task_type}_{row['feature']}",
                    round(float(row["shap_importance"]), 6),
                )
        else:
            logger.info(f"Skipping SHAP for {model_name} (linear model)")

    except Exception as e:
        logger.warning(f"SHAP computation failed for {model_name}: {e}")


def train_with_mlflow(
    data_path: Path,
    save_dir: Path,
) -> dict:
    """
    Full training pipeline with MLflow experiment tracking & SHAP.

    Every model is trained inside an MLflow run that logs:
    - Hyperparameters
    - Evaluation metrics
    - Trained model pipeline (.joblib)
    - SHAP explainability artifacts (for best models)

    Args:
        data_path: Path to featured CSV
        save_dir: Directory to save models and metadata

    Returns:
        Dict with best model names and metrics
    """
    # --- Setup MLflow ---
    mlflow.set_tracking_uri(f"file:///{save_dir.parent.parent / 'mlruns'}")
    mlflow.set_experiment(MLFLOW_EXPERIMENT)
    logger.info(f"MLflow tracking URI: {mlflow.get_tracking_uri()}")
    logger.info(f"MLflow experiment: {MLFLOW_EXPERIMENT}")

    # --- Load Data ---
    logger.info(f"Loading data from {data_path}")
    df = pd.read_csv(data_path)
    X = df[FEATURE_COLS].copy()
    y_class = df[TARGET_CLASS].copy()
    y_reg = df[TARGET_REG].copy()

    # --- Split ---
    X_train, X_test, y_train_c, y_test_c = train_test_split(
        X, y_class, test_size=TEST_SIZE, random_state=SEED, stratify=y_class,
    )
    y_train_r = y_reg.loc[X_train.index]
    y_test_r = y_reg.loc[X_test.index]

    logger.info(f"Train: {len(X_train):,}  Test: {len(X_test):,}")
    logger.info(f"Class balance — Delayed: {y_train_c.mean():.3f}")

    # SHAP sample (max 5000 rows for speed)
    n_shap = min(SHAP_SAMPLE_SIZE, len(X_test))
    X_shap_sample = X_test.sample(n=n_shap, random_state=SEED)

    # Create artifact directory
    artifact_dir = save_dir / "mlflow_artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)

    # ============================================================
    # CLASSIFICATION
    # ============================================================
    spw = float((y_train_c == 0).sum() / (y_train_c == 1).sum())
    classifiers = get_classifiers(spw)
    clf_results: dict = {}

    for name, config in classifiers.items():
        model = config["model"]
        params = config["params"]

        with mlflow.start_run(run_name=f"clf_{name}"):
            logger.info(f"Training classifier: {name}")

            # Log params
            mlflow.log_param("task", "classification")
            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", TEST_SIZE)
            mlflow.log_param("seed", SEED)
            mlflow.log_param("n_features", len(FEATURE_COLS))
            mlflow.log_param("n_train_samples", len(X_train))
            mlflow.log_param("n_test_samples", len(X_test))
            mlflow.log_param("scale_pos_weight", round(spw, 4))
            for k, v in params.items():
                mlflow.log_param(k, v)

            # Train
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", model),
            ])
            pipe.fit(X_train, y_train_c)

            # Evaluate
            y_pred = pipe.predict(X_test)
            y_proba = pipe.predict_proba(X_test)[:, 1]
            train_acc = accuracy_score(y_train_c, pipe.predict(X_train))
            test_acc = accuracy_score(y_test_c, y_pred)
            test_f1 = f1_score(y_test_c, y_pred)
            test_auc = roc_auc_score(y_test_c, y_proba)
            overfit_gap = train_acc - test_acc

            # Log metrics
            mlflow.log_metric("train_accuracy", round(train_acc, 6))
            mlflow.log_metric("test_accuracy", round(test_acc, 6))
            mlflow.log_metric("f1_score", round(test_f1, 6))
            mlflow.log_metric("roc_auc", round(test_auc, 6))
            mlflow.log_metric("overfit_gap", round(overfit_gap, 6))

            # Log model
            mlflow.sklearn.log_model(pipe, artifact_path=f"model_{name}")

            clf_results[name] = {
                "pipeline": pipe,
                "accuracy": test_acc,
                "f1": test_f1,
                "roc_auc": test_auc,
                "train_acc": train_acc,
                "overfit_gap": overfit_gap,
            }

            logger.info(
                f"  ROC-AUC: {test_auc:.4f}  F1: {test_f1:.4f}  "
                f"Gap: {overfit_gap:.4f}"
            )

    # ============================================================
    # REGRESSION
    # ============================================================
    regressors = get_regressors()
    reg_results: dict = {}

    for name, config in regressors.items():
        model = config["model"]
        params = config["params"]

        with mlflow.start_run(run_name=f"reg_{name}"):
            logger.info(f"Training regressor: {name}")

            # Log params
            mlflow.log_param("task", "regression")
            mlflow.log_param("model_name", name)
            mlflow.log_param("test_size", TEST_SIZE)
            mlflow.log_param("seed", SEED)
            mlflow.log_param("n_features", len(FEATURE_COLS))
            mlflow.log_param("n_train_samples", len(X_train))
            mlflow.log_param("n_test_samples", len(X_test))
            for k, v in params.items():
                mlflow.log_param(k, v)

            # Train
            pipe = Pipeline([
                ("scaler", StandardScaler()),
                ("model", model),
            ])
            pipe.fit(X_train, y_train_r)

            # Evaluate
            y_pred = pipe.predict(X_test)
            train_r2 = r2_score(y_train_r, pipe.predict(X_train))
            test_r2 = r2_score(y_test_r, y_pred)
            test_mae = mean_absolute_error(y_test_r, y_pred)
            test_rmse = float(np.sqrt(mean_squared_error(y_test_r, y_pred)))
            overfit_gap = train_r2 - test_r2

            # Log metrics
            mlflow.log_metric("train_r2", round(train_r2, 6))
            mlflow.log_metric("test_r2", round(test_r2, 6))
            mlflow.log_metric("mae", round(test_mae, 6))
            mlflow.log_metric("rmse", round(test_rmse, 6))
            mlflow.log_metric("overfit_gap", round(overfit_gap, 6))

            # Log model
            mlflow.sklearn.log_model(pipe, artifact_path=f"model_{name}")

            reg_results[name] = {
                "pipeline": pipe,
                "mae": test_mae,
                "rmse": test_rmse,
                "r2": test_r2,
                "train_r2": train_r2,
                "overfit_gap": overfit_gap,
            }

            logger.info(
                f"  R²: {test_r2:.4f}  MAE: {test_mae:.2f}  "
                f"Gap: {overfit_gap:.4f}"
            )

    # ============================================================
    # SAVE BEST MODELS + SHAP
    # ============================================================
    save_dir.mkdir(parents=True, exist_ok=True)

    best_clf_name = max(clf_results, key=lambda k: clf_results[k]["roc_auc"])
    best_reg_name = max(reg_results, key=lambda k: reg_results[k]["r2"])

    # Save best models with joblib
    clf_path = save_dir / "best_classifier.joblib"
    reg_path = save_dir / "best_regressor.joblib"
    joblib.dump(clf_results[best_clf_name]["pipeline"], clf_path)
    joblib.dump(reg_results[best_reg_name]["pipeline"], reg_path)

    logger.info(f"Best classifier: {best_clf_name} → {clf_path}")
    logger.info(f"Best regressor: {best_reg_name} → {reg_path}")

    # --- SHAP for best models (logged to a parent MLflow run) ---
    with mlflow.start_run(run_name="best_models_shap"):
        mlflow.log_param("best_classifier", best_clf_name)
        mlflow.log_param("best_regressor", best_reg_name)

        # Log best classifier metrics
        mlflow.log_metric("best_clf_roc_auc", round(clf_results[best_clf_name]["roc_auc"], 6))
        mlflow.log_metric("best_clf_f1", round(clf_results[best_clf_name]["f1"], 6))
        mlflow.log_metric("best_clf_accuracy", round(clf_results[best_clf_name]["accuracy"], 6))

        # Log best regressor metrics
        mlflow.log_metric("best_reg_r2", round(reg_results[best_reg_name]["r2"], 6))
        mlflow.log_metric("best_reg_mae", round(reg_results[best_reg_name]["mae"], 6))
        mlflow.log_metric("best_reg_rmse", round(reg_results[best_reg_name]["rmse"], 6))

        # SHAP for best classifier
        logger.info(f"Computing SHAP for best classifier: {best_clf_name}")
        compute_shap_values(
            clf_results[best_clf_name]["pipeline"],
            X_shap_sample, artifact_dir, best_clf_name, "classification",
        )

        # SHAP for best regressor
        logger.info(f"Computing SHAP for best regressor: {best_reg_name}")
        compute_shap_values(
            reg_results[best_reg_name]["pipeline"],
            X_shap_sample, artifact_dir, best_reg_name, "regression",
        )

        # Log saved model files
        mlflow.log_artifact(str(clf_path))
        mlflow.log_artifact(str(reg_path))

    # Save metadata
    meta = {
        "feature_columns": FEATURE_COLS,
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "clf_roc_auc": clf_results[best_clf_name]["roc_auc"],
        "clf_f1": clf_results[best_clf_name]["f1"],
        "clf_accuracy": clf_results[best_clf_name]["accuracy"],
        "reg_r2": reg_results[best_reg_name]["r2"],
        "reg_mae": reg_results[best_reg_name]["mae"],
        "reg_rmse": reg_results[best_reg_name]["rmse"],
        "seed": SEED,
        "all_classifier_results": {
            name: {k: v for k, v in r.items() if k != "pipeline"}
            for name, r in clf_results.items()
        },
        "all_regressor_results": {
            name: {k: v for k, v in r.items() if k != "pipeline"}
            for name, r in reg_results.items()
        },
    }
    meta_path = save_dir / "model_metadata.json"
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)
    logger.info(f"Metadata saved → {meta_path}")

    return meta


# ============================================================
# CLI ENTRY POINT
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "cleaned" / "flight_data_featured.csv"
    save_dir = project_root / "models" / "saved"

    results = train_with_mlflow(data_path, save_dir)
    logger.info(
        f"Training complete! Best: {results['best_classifier']} / "
        f"{results['best_regressor']}"
    )
    logger.info("Run `mlflow ui` to view experiment results in the browser.")
