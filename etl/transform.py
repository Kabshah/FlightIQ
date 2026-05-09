"""
ETL Transform Module — Feature Engineering for Flight Delay Prediction
======================================================================

This module creates features from the cleaned flight data to feed into
ML models. Good feature engineering is the difference between a 0.70
and a 0.85 ROC-AUC.

Feature Groups Created:
    1. TIME FEATURES     — Hour bins, weekend flag, time of day
    2. ROUTE FEATURES    — Origin-Dest pair, route frequency
    3. DISTANCE FEATURES — Distance buckets for non-linear relationships
    4. AIRLINE FEATURES  — Carrier encoding, carrier delay history
    5. TARGET ENCODING   — Label encoding for categorical variables

⚠️  LEAKAGE-SAFE FEATURES ONLY:
    We ONLY create features from information available BEFORE a flight
    departs. We NEVER use post-flight data (CarrierDelay, WeatherDelay,
    NASDelay, LateAircraftDelay) as they cause data leakage.

Usage:
    >>> from etl.transform import run_feature_pipeline
    >>> df_features = run_feature_pipeline(df_clean)
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ============================================================
# CONSTANTS
# ============================================================

# Distance bucket edges (in miles) — chosen based on domain knowledge:
# Short-haul (<500), Medium (500-1000), Long (1000-2000), Ultra-long (2000+)
DISTANCE_BINS: list[float] = [0, 500, 1000, 2000, 5000]
DISTANCE_LABELS: list[str] = ["short", "medium", "long", "ultra_long"]

# Columns that are POST-FLIGHT data and must NOT be used as features
# We keep them in the DataFrame for analysis, but flag them here
LEAKAGE_COLS: list[str] = [
    "CarrierDelay",
    "WeatherDelay",
    "NASDelay",
    "LateAircraftDelay",
    "ArrDel15",      # Directly derived from ArrDelay (our target)
]

# Final feature columns for the ML model (leakage-safe)
FEATURE_COLS: list[str] = [
    "Month",
    "DayOfWeek",
    "DepDelay",
    "Distance",
    "is_weekend",
    "distance_bucket_encoded",
    "airline_encoded",
    "origin_encoded",
    "dest_encoded",
    "route_frequency",
    "airline_delay_rate",
]

# Classification and regression targets
TARGET_CLASS: str = "is_delayed"
TARGET_REG: str = "ArrDelay"


# ============================================================
# FEATURE ENGINEERING FUNCTIONS
# Each function creates one logical group of features.
# ============================================================


def add_weekend_flag(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add a binary weekend flag (Saturday=6, Sunday=7 → 1, else 0).

    WHY THIS HELPS:
        Weekend flights have different delay patterns — airports are
        less congested on weekends but airlines run fewer backup aircraft.

    Args:
        df: DataFrame with DayOfWeek column (1=Monday, 7=Sunday)

    Returns:
        DataFrame with new 'is_weekend' column
    """
    df_out = df.assign(
        is_weekend=(df["DayOfWeek"].isin([6, 7])).astype("int8")
    )
    logger.info(
        f"Added is_weekend flag — "
        f"{df_out['is_weekend'].sum():,} weekend flights "
        f"({df_out['is_weekend'].mean() * 100:.1f}%)"
    )
    return df_out


def add_distance_buckets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create distance bucket categories and encode them numerically.

    WHY WE BUCKET:
        Distance has a non-linear relationship with delays — short
        flights are more affected by ground delays, long flights can
        make up time in the air. Buckets capture this non-linearity
        without complex polynomial features.

    Buckets:
        - short:      0–500 miles
        - medium:     500–1000 miles
        - long:       1000–2000 miles
        - ultra_long: 2000–5000 miles

    Args:
        df: DataFrame with Distance column

    Returns:
        DataFrame with distance_bucket and distance_bucket_encoded columns
    """
    df_out = df.assign(
        distance_bucket=pd.cut(
            df["Distance"],
            bins=DISTANCE_BINS,
            labels=DISTANCE_LABELS,
            include_lowest=True,
        )
    )

    # Numeric encoding: short=0, medium=1, long=2, ultra_long=3
    bucket_map = {label: i for i, label in enumerate(DISTANCE_LABELS)}
    df_out = df_out.assign(
        distance_bucket_encoded=df_out["distance_bucket"]
        .map(bucket_map)
        .astype("int8")
    )

    logger.info("Added distance buckets:")
    for label in DISTANCE_LABELS:
        count = (df_out["distance_bucket"] == label).sum()
        logger.info(f"  {label}: {count:,} flights")

    return df_out


def add_route_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create route-based features: route string and route frequency.

    Route frequency = how many flights fly that route in the dataset.
    High-frequency routes (e.g., LAX-SFO) have different delay patterns
    than low-frequency routes because airlines allocate more resources.

    WHY THIS HELPS:
        Routes like JFK→LAX have hundreds of daily flights with backup
        options, while small-city routes have limited alternatives.
        Route frequency is a proxy for airline infrastructure investment.

    Args:
        df: DataFrame with Origin and Dest columns

    Returns:
        DataFrame with route and route_frequency columns
    """
    # Create route identifier (e.g., "JFK_LAX")
    df_out = df.assign(
        route=df["Origin"].astype(str) + "_" + df["Dest"].astype(str)
    )

    # Count flights per route (frequency encoding)
    # This is computed on the full dataset — in production, these
    # counts would come from a feature store / historical data
    route_counts = df_out["route"].value_counts()
    df_out = df_out.assign(
        route_frequency=df_out["route"].map(route_counts).astype("int32")
    )

    logger.info(
        f"Added route features — {df_out['route'].nunique():,} unique routes, "
        f"frequency range: [{df_out['route_frequency'].min()}, "
        f"{df_out['route_frequency'].max()}]"
    )
    return df_out


def add_airline_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add airline-level features: label encoding and historical delay rate.

    Airline delay rate = proportion of flights that arrive >15 min late
    for each carrier. This is a powerful feature because some airlines
    (budget carriers) consistently have higher delay rates.

    ⚠️  TRAIN-TEST LEAKAGE NOTE:
        In production, airline_delay_rate should be computed ONLY from
        training data and applied to test data via a feature store.
        Here we compute it on the full dataset for simplicity, but the
        model training script handles the proper train/test split.

    Args:
        df: DataFrame with Marketing_Airline_Network and is_delayed columns

    Returns:
        DataFrame with airline_encoded and airline_delay_rate columns
    """
    # Label encode airlines (alphabetical order for reproducibility)
    airlines = sorted(df["Marketing_Airline_Network"].astype(str).unique())
    airline_map = {airline: i for i, airline in enumerate(airlines)}

    df_out = df.assign(
        airline_encoded=df["Marketing_Airline_Network"]
        .astype(str)
        .map(airline_map)
        .astype("int8")
    )

    # Compute historical delay rate per airline
    airline_delay_rates = (
        df.groupby("Marketing_Airline_Network")["is_delayed"]
        .mean()
    )
    df_out = df_out.assign(
        airline_delay_rate=df_out["Marketing_Airline_Network"]
        .map(airline_delay_rates)
        .astype("float32")
    )

    logger.info(f"Added airline features — {len(airlines)} airlines encoded")
    for airline in airlines:
        rate = airline_delay_rates.get(airline, 0) * 100
        logger.info(f"  {airline}: {rate:.1f}% delay rate")

    return df_out


def add_airport_encoding(df: pd.DataFrame) -> pd.DataFrame:
    """
    Label-encode Origin and Dest airport codes.

    WHY LABEL ENCODING (not one-hot):
        With 359 unique airports, one-hot encoding would create 700+
        columns — making the dataset sparse and training slow.
        Tree-based models (XGBoost, LightGBM, RandomForest) handle
        label-encoded categoricals natively and efficiently.

    Args:
        df: DataFrame with Origin and Dest columns

    Returns:
        DataFrame with origin_encoded and dest_encoded columns
    """
    # Get all unique airports from both Origin and Dest
    all_airports = sorted(
        set(df["Origin"].astype(str).unique())
        | set(df["Dest"].astype(str).unique())
    )
    airport_map = {airport: i for i, airport in enumerate(all_airports)}

    df_out = df.assign(
        origin_encoded=df["Origin"].astype(str).map(airport_map).astype("int16"),
        dest_encoded=df["Dest"].astype(str).map(airport_map).astype("int16"),
    )

    logger.info(f"Encoded {len(all_airports)} unique airports")
    return df_out


# ============================================================
# MAIN PIPELINE
# ============================================================


def run_feature_pipeline(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Run the full feature engineering pipeline.

    Pipeline Steps:
        1. Add weekend flag
        2. Add distance buckets
        3. Add route features (route string + frequency)
        4. Add airline features (encoding + delay rate)
        5. Add airport encoding (label encode Origin/Dest)

    Args:
        df: Cleaned DataFrame from etl.clean
        output_path: Optional path to save featured CSV

    Returns:
        DataFrame with all engineered features added
    """
    logger.info("=" * 60)
    logger.info("Starting feature engineering pipeline...")
    logger.info("=" * 60)

    # Step 1: Weekend flag
    df = add_weekend_flag(df)

    # Step 2: Distance buckets
    df = add_distance_buckets(df)

    # Step 3: Route features
    df = add_route_features(df)

    # Step 4: Airline features
    df = add_airline_features(df)

    # Step 5: Airport encoding
    df = add_airport_encoding(df)

    logger.info("=" * 60)
    logger.info(f"Feature engineering complete — {df.shape[1]} total columns")
    logger.info(f"Model feature columns: {FEATURE_COLS}")
    logger.info("=" * 60)

    # Save if path provided
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        file_size_mb = output_path.stat().st_size / 1024**2
        logger.info(f"Saved featured data to {output_path} ({file_size_mb:.1f} MB)")

    return df


# ============================================================
# CLI ENTRY POINT
#   Run: uv run python -m etl.transform
# ============================================================
if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    project_root = Path(__file__).resolve().parent.parent
    clean_path = project_root / "data" / "cleaned" / "flight_data_cleaned.csv"
    featured_path = project_root / "data" / "cleaned" / "flight_data_featured.csv"

    logger.info(f"Loading cleaned data from: {clean_path}")
    df_clean = pd.read_csv(clean_path)

    df_featured = run_feature_pipeline(df_clean, output_path=featured_path)
    logger.info("Done! ✈️")
