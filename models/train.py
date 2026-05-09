"""
Model Training Script — Flight Delay Prediction
=================================================

Production training script that trains classification and regression
models, evaluates them, and saves the best performers.

This is the script version of notebooks/03_model_training.ipynb.
Use this for automated/CI training. Use the notebook for exploration.

Usage:
    uv run python -m models.train

Models Trained:
    Classification: LogisticRegression, RandomForest, XGBoost, LightGBM
    Regression: Ridge, RandomForest, XGBoost, LightGBM

Anti-Overfitting:
    - Stratified splits (preserves class balance)
    - Regularization on every model
    - Depth limits on tree models
    - Subsample/feature-fraction for boosted models
    - Train/test gap monitoring
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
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
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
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

# Leakage-safe feature columns (available before departure)
FEATURE_COLS: list[str] = [
    "Month", "DayOfWeek", "DepDelay", "Distance",
    "is_weekend", "distance_bucket_encoded",
    "airline_encoded", "origin_encoded", "dest_encoded",
    "route_frequency", "airline_delay_rate",
]

TARGET_CLASS: str = "is_delayed"
TARGET_REG: str = "ArrDelay"


def get_classifiers(scale_pos_weight: float) -> dict:
    """
    Return a dict of classifier name → model instance.

    All models include anti-overfitting hyperparameters.
    scale_pos_weight handles class imbalance for XGBoost.

    Args:
        scale_pos_weight: Ratio of negative/positive class count

    Returns:
        Dict mapping model name to sklearn-compatible estimator
    """
    return {
        "Logistic Regression": LogisticRegression(
            random_state=SEED, max_iter=1000, C=1.0, solver="lbfgs",
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=200, max_depth=15, min_samples_leaf=20,
            max_features="sqrt", random_state=SEED, n_jobs=-1,
            class_weight="balanced",
        ),
        "XGBoost": XGBClassifier(
            n_estimators=300, learning_rate=0.1, max_depth=6,
            reg_alpha=0.1, reg_lambda=1.0, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED,
            use_label_encoder=False, eval_metric="logloss",
            n_jobs=-1, scale_pos_weight=scale_pos_weight,
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=300, learning_rate=0.1, num_leaves=31,
            min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
            random_state=SEED, is_unbalance=True, verbose=-1, n_jobs=-1,
        ),
    }


def get_regressors() -> dict:
    """Return a dict of regressor name → model instance."""
    return {
        "Ridge Regression": Ridge(alpha=1.0, random_state=SEED),
        "Random Forest Regressor": RandomForestRegressor(
            n_estimators=200, max_depth=15, min_samples_leaf=20,
            max_features="sqrt", random_state=SEED, n_jobs=-1,
        ),
        "XGBoost Regressor": XGBRegressor(
            n_estimators=300, learning_rate=0.1, max_depth=6,
            reg_alpha=0.1, reg_lambda=1.0, subsample=0.8,
            colsample_bytree=0.8, random_state=SEED, n_jobs=-1,
        ),
        "LightGBM Regressor": LGBMRegressor(
            n_estimators=300, learning_rate=0.1, num_leaves=31,
            min_child_samples=20, reg_alpha=0.1, reg_lambda=1.0,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=5,
            random_state=SEED, verbose=-1, n_jobs=-1,
        ),
    }


def train_and_evaluate(
    data_path: Path,
    save_dir: Path,
) -> dict:
    """
    Full training pipeline: load data → train models → evaluate → save best.

    Args:
        data_path: Path to featured CSV
        save_dir: Directory to save models and metadata

    Returns:
        Dict with best model names and metrics
    """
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

    # --- Classification ---
    spw = (y_train_c == 0).sum() / (y_train_c == 1).sum()
    classifiers = get_classifiers(spw)
    clf_results = {}

    for name, model in classifiers.items():
        logger.info(f"Training classifier: {name}")
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train_c)

        y_pred = pipe.predict(X_test)
        y_proba = pipe.predict_proba(X_test)[:, 1]
        train_acc = accuracy_score(y_train_c, pipe.predict(X_train))

        clf_results[name] = {
            "pipeline": pipe,
            "accuracy": accuracy_score(y_test_c, y_pred),
            "f1": f1_score(y_test_c, y_pred),
            "roc_auc": roc_auc_score(y_test_c, y_proba),
            "train_acc": train_acc,
            "overfit_gap": train_acc - accuracy_score(y_test_c, y_pred),
        }
        logger.info(
            f"  ROC-AUC: {clf_results[name]['roc_auc']:.4f}  "
            f"F1: {clf_results[name]['f1']:.4f}  "
            f"Gap: {clf_results[name]['overfit_gap']:.4f}"
        )

    # --- Regression ---
    regressors = get_regressors()
    reg_results = {}

    for name, model in regressors.items():
        logger.info(f"Training regressor: {name}")
        pipe = Pipeline([("scaler", StandardScaler()), ("model", model)])
        pipe.fit(X_train, y_train_r)

        y_pred = pipe.predict(X_test)
        train_r2 = r2_score(y_train_r, pipe.predict(X_train))
        test_r2 = r2_score(y_test_r, y_pred)

        reg_results[name] = {
            "pipeline": pipe,
            "mae": mean_absolute_error(y_test_r, y_pred),
            "rmse": float(np.sqrt(mean_squared_error(y_test_r, y_pred))),
            "r2": test_r2,
            "train_r2": train_r2,
            "overfit_gap": train_r2 - test_r2,
        }
        logger.info(
            f"  R²: {test_r2:.4f}  MAE: {reg_results[name]['mae']:.2f}  "
            f"Gap: {reg_results[name]['overfit_gap']:.4f}"
        )

    # --- Save Best Models ---
    save_dir.mkdir(parents=True, exist_ok=True)

    best_clf_name = max(clf_results, key=lambda k: clf_results[k]["roc_auc"])
    best_reg_name = max(reg_results, key=lambda k: reg_results[k]["r2"])

    clf_path = save_dir / "best_classifier.joblib"
    reg_path = save_dir / "best_regressor.joblib"
    joblib.dump(clf_results[best_clf_name]["pipeline"], clf_path)
    joblib.dump(reg_results[best_reg_name]["pipeline"], reg_path)

    logger.info(f"Best classifier: {best_clf_name} → {clf_path}")
    logger.info(f"Best regressor: {best_reg_name} → {reg_path}")

    # Save metadata
    meta = {
        "feature_columns": FEATURE_COLS,
        "best_classifier": best_clf_name,
        "best_regressor": best_reg_name,
        "clf_roc_auc": clf_results[best_clf_name]["roc_auc"],
        "clf_f1": clf_results[best_clf_name]["f1"],
        "reg_r2": reg_results[best_reg_name]["r2"],
        "reg_mae": reg_results[best_reg_name]["mae"],
        "seed": SEED,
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

    results = train_and_evaluate(data_path, save_dir)
    logger.info(f"Training complete! Best: {results['best_classifier']} / {results['best_regressor']}")
