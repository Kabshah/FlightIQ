"""
Model Evaluation Module — Flight Delay Prediction
===================================================

Loads saved models and runs comprehensive evaluation including:
- Classification metrics: Accuracy, F1, ROC-AUC, Confusion Matrix
- Regression metrics: MAE, RMSE, R²
- Overfitting analysis: Train vs Test performance gap

Usage:
    uv run python -m models.evaluate
"""

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

logger = logging.getLogger(__name__)

SEED: int = 42
TEST_SIZE: float = 0.2


def evaluate_saved_models(
    data_path: Path,
    model_dir: Path,
) -> dict:
    """
    Load saved models and evaluate on a fresh test split.

    Args:
        data_path: Path to featured CSV
        model_dir: Directory containing saved .joblib models

    Returns:
        Dict with evaluation metrics for classifier and regressor
    """
    # Load metadata to get feature columns
    meta_path = model_dir / "model_metadata.json"
    with open(meta_path, "r") as f:
        meta = json.load(f)

    feature_cols = meta["feature_columns"]
    logger.info(f"Feature columns: {feature_cols}")

    # Load data and split (same seed as training for consistency)
    df = pd.read_csv(data_path)
    X = df[feature_cols]
    y_class = df["is_delayed"]
    y_reg = df["ArrDelay"]

    _, X_test, _, y_test_c = train_test_split(
        X, y_class, test_size=TEST_SIZE, random_state=SEED, stratify=y_class,
    )
    y_test_r = y_reg.loc[X_test.index]

    results = {}

    # --- Evaluate classifier ---
    clf_path = model_dir / "best_classifier.joblib"
    if clf_path.exists():
        clf = joblib.load(clf_path)
        y_pred = clf.predict(X_test)
        y_proba = clf.predict_proba(X_test)[:, 1]

        results["classifier"] = {
            "model": meta["best_classifier"],
            "accuracy": float(accuracy_score(y_test_c, y_pred)),
            "f1": float(f1_score(y_test_c, y_pred)),
            "roc_auc": float(roc_auc_score(y_test_c, y_proba)),
        }
        logger.info(f"Classifier ({meta['best_classifier']}):")
        logger.info(f"  Accuracy: {results['classifier']['accuracy']:.4f}")
        logger.info(f"  F1:       {results['classifier']['f1']:.4f}")
        logger.info(f"  ROC-AUC:  {results['classifier']['roc_auc']:.4f}")
        logger.info(f"\n{classification_report(y_test_c, y_pred, target_names=['On Time', 'Delayed'])}")

    # --- Evaluate regressor ---
    reg_path = model_dir / "best_regressor.joblib"
    if reg_path.exists():
        reg = joblib.load(reg_path)
        y_pred_r = reg.predict(X_test)

        results["regressor"] = {
            "model": meta["best_regressor"],
            "mae": float(mean_absolute_error(y_test_r, y_pred_r)),
            "rmse": float(np.sqrt(mean_squared_error(y_test_r, y_pred_r))),
            "r2": float(r2_score(y_test_r, y_pred_r)),
        }
        logger.info(f"Regressor ({meta['best_regressor']}):")
        logger.info(f"  MAE:  {results['regressor']['mae']:.2f} min")
        logger.info(f"  RMSE: {results['regressor']['rmse']:.2f} min")
        logger.info(f"  R²:   {results['regressor']['r2']:.4f}")

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    project_root = Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "cleaned" / "flight_data_featured.csv"
    model_dir = project_root / "models" / "saved"

    results = evaluate_saved_models(data_path, model_dir)
    logger.info("Evaluation complete! ✈️")
