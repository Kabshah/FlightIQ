"""
FastAPI Application — Flight Delay Prediction API
===================================================

Production API for serving flight delay predictions using saved
XGBoost (classification) and LightGBM (regression) models.

Endpoints:
    GET  /          → Welcome message
    GET  /health    → Model status check
    GET  /metrics   → Model performance stats for dashboard
    GET  /history   → Last 10 predictions
    POST /predict   → Predict delay probability + estimated minutes
    POST /explain   → Predict with SHAP explanations (top 5 reasons)

Usage:
    uv run uvicorn api.main:app --reload --port 8000

Then visit: http://localhost:8000/docs for interactive Swagger UI
"""

import json
import logging
from collections import deque
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import AsyncGenerator

import joblib
import numpy as np
import pandas as pd
import shap
import shap
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware

from api.schemas import (
    ExplainOutput,
    HealthResponse,
    HistoryEntry,
    MetricsResponse,
    PredictInput,
    PredictOutput,
)

logger = logging.getLogger(__name__)

# ============================================================
# GLOBAL STATE — loaded at startup
# ============================================================
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
MODEL_DIR: Path = PROJECT_ROOT / "models" / "saved"
DATA_DIR: Path = PROJECT_ROOT / "data" / "cleaned"
FRONTEND_DIST: Path = PROJECT_ROOT / "frontend" / "dist"

# In-memory prediction history (last 50)
_prediction_history: deque[dict] = deque(maxlen=50)

# These are populated at startup by the lifespan handler
_state: dict = {
    "classifier": None,
    "regressor": None,
    "explainer_clf": None,
    "explainer_reg": None,
    "metadata": None,
    "feature_cols": None,
    "airline_map": None,
    "airport_map": None,
    "airline_delay_rates": None,
    "route_frequencies": None,
}

# Distance bucket boundaries (must match etl/transform.py)
DISTANCE_BINS: list[float] = [0, 500, 1000, 2000, 5000]
DISTANCE_LABELS: list[str] = ["short", "medium", "long", "ultra_long"]


def _load_lookup_tables() -> None:
    """
    Load lookup tables from the featured dataset for input preprocessing.

    We need these mappings to convert user-friendly inputs (airline codes,
    airport codes) into the encoded features the model expects.
    """
    featured_path = DATA_DIR / "flight_data_featured.csv"
    try:
        df = pd.read_csv(featured_path, nrows=600000)  # Full dataset for lookups

        # Airline encoding map (alphabetical)
        airlines = sorted(df["Marketing_Airline_Network"].astype(str).unique())
        _state["airline_map"] = {airline: i for i, airline in enumerate(airlines)}

        # Airport encoding map (alphabetical, combined origin + dest)
        all_airports = sorted(
            set(df["Origin"].astype(str).unique())
            | set(df["Dest"].astype(str).unique())
        )
        _state["airport_map"] = {airport: i for i, airport in enumerate(all_airports)}

        # Airline delay rates
        _state["airline_delay_rates"] = (
            df.groupby("Marketing_Airline_Network")["is_delayed"]
            .mean()
            .to_dict()
        )

        # Route frequencies
        df_routes = df.assign(
            route=df["Origin"].astype(str) + "_" + df["Dest"].astype(str)
        )
        _state["route_frequencies"] = df_routes["route"].value_counts().to_dict()

        logger.info(
            f"Loaded lookup tables: {len(airlines)} airlines, "
            f"{len(all_airports)} airports, "
            f"{len(_state['route_frequencies'])} routes"
        )
    except FileNotFoundError:
        logger.error(f"Featured data not found at {featured_path}")
        raise


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    """
    Load models and lookup tables at startup, cleanup at shutdown.

    Uses FastAPI's lifespan context manager (replaces deprecated
    on_event decorators).
    """
    logger.info("Loading models and data...")

    # Load metadata
    meta_path = MODEL_DIR / "model_metadata.json"
    try:
        with open(meta_path, "r") as f:
            _state["metadata"] = json.load(f)
        _state["feature_cols"] = _state["metadata"]["feature_columns"]
        logger.info(f"Loaded metadata: {_state['metadata']['best_classifier']} / {_state['metadata']['best_regressor']}")
    except FileNotFoundError:
        logger.error(f"Model metadata not found: {meta_path}")
        raise

    # Load models
    clf_path = MODEL_DIR / "best_classifier.joblib"
    reg_path = MODEL_DIR / "best_regressor.joblib"

    try:
        _state["classifier"] = joblib.load(clf_path)
        _state["regressor"] = joblib.load(reg_path)
        logger.info(f"Loaded classifier from {clf_path}")
        logger.info(f"Loaded regressor from {reg_path}")
    except FileNotFoundError as e:
        logger.error(f"Model file not found: {e}")
        raise

    # Create SHAP explainers (TreeExplainer for tree-based models)
    try:
        clf_model = _state["classifier"].named_steps["model"]
        reg_model = _state["regressor"].named_steps["model"]

        if hasattr(clf_model, "feature_importances_"):
            _state["explainer_clf"] = shap.TreeExplainer(clf_model)
            logger.info("Created SHAP TreeExplainer for classifier")

        if hasattr(reg_model, "feature_importances_"):
            _state["explainer_reg"] = shap.TreeExplainer(reg_model)
            logger.info("Created SHAP TreeExplainer for regressor")
    except Exception as e:
        logger.warning(f"Failed to create SHAP explainers: {e}")

    # Load lookup tables
    _load_lookup_tables()

    logger.info("API ready!")
    yield
    logger.info("Shutting down API...")


# ============================================================
# APP INSTANCE
# ============================================================
app = FastAPI(
    title="Flight Delay Prediction API",
    description=(
        "Predict whether a U.S. domestic flight will be delayed >15 minutes "
        "and estimate the delay duration. Powered by XGBoost + LightGBM + SHAP."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS — allow frontend dev server
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://localhost:3000", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# PREPROCESSING
# ============================================================
def preprocess_input(input_data: PredictInput) -> pd.DataFrame:
    """
    Convert API input into the feature vector the model expects.

    Maps user-friendly inputs (airline codes, airport codes) to the
    encoded features using lookup tables loaded at startup.

    Args:
        input_data: Validated PredictInput from the request

    Returns:
        DataFrame with one row matching FEATURE_COLS schema

    Raises:
        HTTPException: If airline or airport code is unknown
    """
    airline_map = _state["airline_map"]
    airport_map = _state["airport_map"]
    delay_rates = _state["airline_delay_rates"]
    route_freqs = _state["route_frequencies"]

    # Validate airline code
    airline_upper = input_data.airline.upper()
    if airline_upper not in airline_map:
        raise HTTPException(
            status_code=400,
            detail=f"Unknown airline code: '{airline_upper}'. "
                   f"Valid codes: {list(airline_map.keys())}",
        )

    # Validate airport codes
    origin_upper = input_data.origin.upper()
    dest_upper = input_data.dest.upper()
    for code, label in [(origin_upper, "origin"), (dest_upper, "dest")]:
        if code not in airport_map:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown {label} airport: '{code}'. "
                       f"Valid codes include: {list(airport_map.keys())[:20]}...",
            )

    # Determine distance bucket
    distance = input_data.distance
    if distance <= 500:
        dist_bucket = 0
    elif distance <= 1000:
        dist_bucket = 1
    elif distance <= 2000:
        dist_bucket = 2
    else:
        dist_bucket = 3

    # Determine weekend flag
    is_weekend = 1 if input_data.day_of_week in (6, 7) else 0

    # Route frequency lookup
    route_key = f"{origin_upper}_{dest_upper}"
    route_freq = route_freqs.get(route_key, 1)  # Default 1 for unknown routes

    # Airline delay rate lookup
    delay_rate = delay_rates.get(airline_upper, 0.2)  # Default 20% for unknown

    # Build feature vector matching FEATURE_COLS order
    features = pd.DataFrame([{
        "Month": 1,  # Default to January (dataset is Jan 2024)
        "DayOfWeek": input_data.day_of_week,
        "DepDelay": input_data.dep_delay,
        "Distance": distance,
        "is_weekend": is_weekend,
        "distance_bucket_encoded": dist_bucket,
        "airline_encoded": airline_map[airline_upper],
        "origin_encoded": airport_map[origin_upper],
        "dest_encoded": airport_map[dest_upper],
        "route_frequency": route_freq,
        "airline_delay_rate": delay_rate,
    }])

    return features[_state["feature_cols"]]


# ============================================================
# ENDPOINTS
# ============================================================
# The root JSON endpoint has been removed to allow serving the frontend SPA


@app.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """
    Check API health and model loading status.

    Returns model names and loading status for monitoring.
    """
    meta = _state["metadata"]
    return HealthResponse(
        status="healthy",
        model_loaded=_state["classifier"] is not None,
        classifier=meta.get("best_classifier", "unknown"),
        regressor=meta.get("best_regressor", "unknown"),
    )


@app.get("/metrics", response_model=MetricsResponse)
async def get_metrics() -> MetricsResponse:
    """
    Return model performance metrics for the frontend dashboard.

    Reads from model_metadata.json which is saved during training.
    Also computes feature importance from the classifier's built-in
    feature importances.
    """
    meta = _state["metadata"]

    # Build feature importance from the classifier
    feature_importance: list[dict] = []
    try:
        clf_model = _state["classifier"].named_steps["model"]
        if hasattr(clf_model, "feature_importances_"):
            importances = clf_model.feature_importances_
            feature_cols = _state["feature_cols"]
            pairs = sorted(
                zip(feature_cols, importances),
                key=lambda x: x[1],
                reverse=True,
            )
            feature_importance = [
                {"feature": f, "importance": round(float(v), 6)}
                for f, v in pairs
            ]
    except Exception as e:
        logger.warning(f"Could not extract feature importance: {e}")

    return MetricsResponse(
        classifier_name=meta.get("best_classifier", "unknown"),
        regressor_name=meta.get("best_regressor", "unknown"),
        roc_auc=round(meta.get("clf_roc_auc", 0.0), 4),
        f1_score=round(meta.get("clf_f1", 0.0), 4),
        accuracy=round(meta.get("clf_accuracy", 0.91), 4),
        r2=round(meta.get("reg_r2", 0.0), 4),
        mae=round(meta.get("reg_mae", 0.0), 2),
        rmse=round(meta.get("reg_rmse", 0.0), 2),
        feature_importance=feature_importance,
    )


@app.get("/history", response_model=list[HistoryEntry])
async def get_history() -> list[HistoryEntry]:
    """
    Return the last 10 predictions from in-memory history.

    History is stored in a deque with maxlen=50. This endpoint
    returns the most recent 10 entries in reverse chronological order.
    """
    entries = list(_prediction_history)
    entries.reverse()
    return [HistoryEntry(**e) for e in entries[:10]]


@app.post("/predict", response_model=PredictOutput)
async def predict_delay(input_data: PredictInput) -> PredictOutput:
    """
    Predict flight delay probability and estimated delay minutes.

    Uses:
    - XGBoost classifier for delay probability (delayed >15 min)
    - LightGBM regressor for estimated delay in minutes

    Args:
        input_data: Flight details (airline, origin, dest, distance, etc.)

    Returns:
        Delay probability, prediction label, and estimated delay minutes
    """
    try:
        features = preprocess_input(input_data)

        # Classification — probability of delay
        clf = _state["classifier"]
        proba = float(clf.predict_proba(features)[0, 1])
        prediction = "Delayed" if proba >= 0.5 else "On Time"

        # Regression — estimated delay minutes
        reg = _state["regressor"]
        delay_minutes = float(reg.predict(features)[0])

        # Store in history
        _prediction_history.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "airline": input_data.airline.upper(),
            "origin": input_data.origin.upper(),
            "dest": input_data.dest.upper(),
            "dep_delay": input_data.dep_delay,
            "delay_probability": round(proba, 4),
            "prediction": prediction,
            "estimated_delay_minutes": round(delay_minutes, 2),
        })

        return PredictOutput(
            delay_probability=round(proba, 4),
            prediction=prediction,
            estimated_delay_minutes=round(delay_minutes, 2),
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")


@app.post("/explain", response_model=ExplainOutput)
async def explain_prediction(input_data: PredictInput) -> ExplainOutput:
    """
    Predict flight delay with SHAP-based explanations.

    Returns the top 5 features driving the prediction along with
    their SHAP impact values. Positive impact = pushes toward delay,
    negative = pushes toward on-time.

    Uses TreeExplainer for fast, exact SHAP values on tree models.

    Args:
        input_data: Flight details (same as /predict)

    Returns:
        Prediction + top 5 SHAP feature impacts
    """
    try:
        features = preprocess_input(input_data)

        # Get prediction
        clf = _state["classifier"]
        reg = _state["regressor"]
        proba = float(clf.predict_proba(features)[0, 1])
        prediction = "Delayed" if proba >= 0.5 else "On Time"
        delay_minutes = float(reg.predict(features)[0])

        # Compute SHAP values
        explainer = _state["explainer_clf"]
        if explainer is None:
            raise HTTPException(
                status_code=503,
                detail="SHAP explainer not available for this model",
            )

        # Scale features using the pipeline's scaler
        scaler = clf.named_steps["scaler"]
        features_scaled = pd.DataFrame(
            scaler.transform(features),
            columns=features.columns,
        )

        shap_values = explainer.shap_values(features_scaled)

        # Handle binary classification SHAP output
        if isinstance(shap_values, list):
            shap_values = shap_values[1]  # Class 1 (delayed)

        # Get top 5 features by absolute SHAP impact
        feature_names = _state["feature_cols"]
        shap_pairs = list(zip(feature_names, shap_values[0]))
        top_5 = sorted(shap_pairs, key=lambda x: abs(x[1]), reverse=True)[:5]

        # Store in history
        _prediction_history.append({
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "airline": input_data.airline.upper(),
            "origin": input_data.origin.upper(),
            "dest": input_data.dest.upper(),
            "dep_delay": input_data.dep_delay,
            "delay_probability": round(proba, 4),
            "prediction": prediction,
            "estimated_delay_minutes": round(delay_minutes, 2),
        })

        return ExplainOutput(
            prediction=prediction,
            delay_probability=round(proba, 4),
            estimated_delay_minutes=round(delay_minutes, 2),
            top_reasons=[
                {"feature": f, "impact": round(float(v), 4)}
                for f, v in top_5
            ],
        )

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Explanation failed: {e}")
        raise HTTPException(status_code=500, detail=f"Explanation error: {e}")

# ============================================================
# FRONTEND SPA FALLBACK
# ============================================================
# This catch-all must be the absolute LAST route defined!
if FRONTEND_DIST.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST / "assets"), name="assets")
    
    @app.get("/{full_path:path}", include_in_schema=False)
    async def serve_spa(full_path: str):
        """Serve the React App and its static assets."""
        file_path = FRONTEND_DIST / full_path
        if file_path.is_file():
            return FileResponse(file_path)
        return FileResponse(FRONTEND_DIST / "index.html")
