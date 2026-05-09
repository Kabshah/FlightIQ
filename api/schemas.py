"""
Pydantic Schemas — Flight Delay Prediction API
================================================

Defines request/response models for the FastAPI endpoints using
Pydantic v2. All inputs are validated with field constraints.

Endpoints:
    POST /predict   → PredictInput  → PredictOutput
    POST /explain   → PredictInput  → ExplainOutput
    GET  /health    → HealthResponse
    GET  /metrics   → MetricsResponse
    GET  /history   → list[HistoryEntry]
"""

from datetime import datetime

from pydantic import BaseModel, Field


class PredictInput(BaseModel):
    """
    Input schema for flight delay prediction.

    All fields are validated with realistic constraints:
    - airline: 2-letter IATA carrier code (e.g. 'AA', 'DL', 'UA')
    - origin/dest: 3-letter IATA airport codes (e.g. 'JFK', 'LAX')
    - distance: must be positive miles
    - day_of_week: 1 (Monday) through 7 (Sunday)
    - dep_delay: departure delay in minutes (can be negative for early)
    """

    airline: str = Field(
        ...,
        min_length=2,
        max_length=3,
        description="IATA airline code (e.g. 'AA', 'DL', 'UA')",
        examples=["AA"],
    )
    origin: str = Field(
        ...,
        min_length=3,
        max_length=4,
        description="Origin airport IATA code (e.g. 'JFK')",
        examples=["JFK"],
    )
    dest: str = Field(
        ...,
        min_length=3,
        max_length=4,
        description="Destination airport IATA code (e.g. 'LAX')",
        examples=["LAX"],
    )
    distance: float = Field(
        ...,
        gt=0,
        le=10000,
        description="Flight distance in miles",
        examples=[2475.0],
    )
    day_of_week: int = Field(
        ...,
        ge=1,
        le=7,
        description="Day of week (1=Monday, 7=Sunday)",
        examples=[3],
    )
    dep_delay: float = Field(
        ...,
        ge=-60,
        le=600,
        description="Departure delay in minutes (negative = early)",
        examples=[10.0],
    )

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "airline": "AA",
                    "origin": "JFK",
                    "dest": "LAX",
                    "distance": 2475.0,
                    "day_of_week": 3,
                    "dep_delay": 10.0,
                }
            ]
        }
    }


class PredictOutput(BaseModel):
    """
    Output schema for flight delay prediction.

    Returns both classification (delayed/on-time) and regression
    (estimated delay minutes) predictions.
    """

    delay_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability that the flight will be delayed >15 min",
    )
    prediction: str = Field(
        ...,
        description="'Delayed' or 'On Time'",
    )
    estimated_delay_minutes: float = Field(
        ...,
        description="Estimated arrival delay in minutes",
    )


class ExplainOutput(BaseModel):
    """
    Output schema for SHAP-based prediction explanation.

    Returns the prediction along with the top contributing features
    and their SHAP impact values.
    """

    prediction: str = Field(
        ...,
        description="'Delayed' or 'On Time'",
    )
    delay_probability: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability of delay >15 min",
    )
    estimated_delay_minutes: float = Field(
        ...,
        description="Estimated arrival delay in minutes",
    )
    top_reasons: list[dict] = Field(
        ...,
        description="Top 5 features driving the prediction with SHAP impact",
    )


class HealthResponse(BaseModel):
    """Health check response."""

    status: str = Field(default="healthy")
    model_loaded: bool
    classifier: str
    regressor: str


class MetricsResponse(BaseModel):
    """Model performance metrics for the dashboard."""

    classifier_name: str
    regressor_name: str
    roc_auc: float
    f1_score: float
    accuracy: float
    r2: float
    mae: float
    rmse: float
    feature_importance: list[dict] = Field(
        ...,
        description="SHAP feature importance: [{feature, importance}]",
    )


class HistoryEntry(BaseModel):
    """A single prediction history record."""

    timestamp: str
    airline: str
    origin: str
    dest: str
    dep_delay: float
    delay_probability: float
    prediction: str
    estimated_delay_minutes: float
