"""
ETL Clean Module — Flight Delay Prediction
===========================================

This module handles all data cleaning operations for the BTS Airline
On-Time Performance dataset. It transforms raw, messy CSV data into a
clean, analysis-ready DataFrame.

Cleaning Pipeline (in order):
    1. remove_duplicates()     → Remove exact duplicate rows (~3.5% of data)
    2. remove_cancelled()      → Remove cancelled flights (no arrival data)
    3. remove_null_targets()   → Remove diverted flights with null ARR_DELAY
    4. fill_delay_breakdowns() → Fill NaN delay breakdowns with 0 for on-time flights
    5. drop_redundant_cols()   → Drop columns not needed for modeling
    6. rename_columns()        → Rename to project schema (snake_case)
    7. create_targets()        → Create is_delayed binary target
    8. clip_outliers()         → Clip extreme delay values to prevent overfitting
    9. cast_types()            → Optimize memory with correct dtypes

Design Decisions:
    - Cancelled flights are REMOVED, not imputed (fundamentally different from delays)
    - Delay breakdown NaNs are filled with 0 (on-time = no delay cause)
    - Outliers are CLIPPED, not removed (extreme delays are real events)
    - All functions return new DataFrames (never use inplace=True per project rules)

Usage:
    >>> from etl.clean import run_cleaning_pipeline
    >>> df_clean = run_cleaning_pipeline(df_raw)

Author: Flight Delay ML Team
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

# ============================================================
# LOGGING SETUP
# We use the Python logging module (never print()) per project rules.
# This gives us timestamps, levels, and the ability to log to files.
# ============================================================
logger = logging.getLogger(__name__)


# ============================================================
# CONSTANTS
# All magic numbers and column names are defined here so they're
# easy to find and change. No hardcoded values in functions.
# ============================================================

# Columns that describe the CAUSE of delay — only populated for
# delayed flights (ARR_DEL15 == 1). NaN for on-time flights = 0.
DELAY_BREAKDOWN_COLS: list[str] = [
    "CARRIER_DELAY",
    "WEATHER_DELAY",
    "NAS_DELAY",
    "LATE_AIRCRAFT_DELAY",
]

# Columns to drop — redundant or not useful for modeling
# See docstrings in drop_redundant_cols() for rationale per column
REDUNDANT_COLS: list[str] = [
    "DEP_DELAY_NEW",     # Redundant: max(DEP_DELAY, 0)
    "ARR_DELAY_NEW",     # Redundant: max(ARR_DELAY, 0)
    "DEP_DEL15",         # We predict ARRIVAL delay, not departure
    "CANCELLED",         # All 0s after cancelled removal — no info
    "ORIGIN_CITY_NAME",  # High cardinality; Origin code is sufficient
    "ORIGIN_STATE_NM",   # High cardinality; can derive from Origin
    "DEST_CITY_NAME",    # High cardinality; Dest code is sufficient
    "DEST_STATE_NM",     # High cardinality; can derive from Dest
]

# Mapping from BTS column names → project schema names (CLAUDE.md)
RENAME_MAP: dict[str, str] = {
    "MONTH": "Month",
    "DAY_OF_WEEK": "DayOfWeek",
    "MKT_UNIQUE_CARRIER": "Marketing_Airline_Network",
    "ORIGIN": "Origin",
    "DEST": "Dest",
    "DEP_DELAY": "DepDelay",
    "ARR_DELAY": "ArrDelay",
    "ARR_DEL15": "ArrDel15",
    "DISTANCE": "Distance",
    "CARRIER_DELAY": "CarrierDelay",
    "WEATHER_DELAY": "WeatherDelay",
    "NAS_DELAY": "NASDelay",
    "LATE_AIRCRAFT_DELAY": "LateAircraftDelay",
}

# Outlier clipping bounds — based on domain knowledge:
# - Departure delays can be negative (early departure) down to ~60 min
# - Arrival delays can be negative (early arrival) down to ~90 min
# - 600 min (10 hours) is a reasonable max for delay prediction
CLIP_BOUNDS: dict[str, tuple[float, float]] = {
    "DepDelay": (-60.0, 600.0),
    "ArrDelay": (-90.0, 600.0),
}

# Memory-efficient dtypes for the final cleaned DataFrame
FINAL_DTYPES: dict[str, str] = {
    "Month": "int8",
    "DayOfWeek": "int8",
    "is_delayed": "int8",
    "DepDelay": "float32",
    "ArrDelay": "float32",
    "ArrDel15": "float32",
    "Distance": "float32",
    "CarrierDelay": "float32",
    "WeatherDelay": "float32",
    "NASDelay": "float32",
    "LateAircraftDelay": "float32",
}

# Explicit dtype map for loading raw CSV efficiently
RAW_DTYPE_MAP: dict[str, str] = {
    "MONTH": "int8",
    "DAY_OF_WEEK": "int8",
    "MKT_UNIQUE_CARRIER": "category",
    "ORIGIN": "category",
    "ORIGIN_CITY_NAME": "category",
    "ORIGIN_STATE_NM": "category",
    "DEST": "category",
    "DEST_CITY_NAME": "category",
    "DEST_STATE_NM": "category",
    "DEP_DELAY": "float32",
    "DEP_DELAY_NEW": "float32",
    "DEP_DEL15": "float32",
    "ARR_DELAY": "float32",
    "ARR_DELAY_NEW": "float32",
    "ARR_DEL15": "float32",
    "CANCELLED": "float32",
    "DISTANCE": "float32",
    "CARRIER_DELAY": "float32",
    "WEATHER_DELAY": "float32",
    "NAS_DELAY": "float32",
    "LATE_AIRCRAFT_DELAY": "float32",
}


# ============================================================
# CLEANING FUNCTIONS
# Each function is small, single-purpose, and well-documented.
# They all follow the pattern: take DataFrame → return NEW DataFrame.
# ============================================================


def load_raw_data(filepath: Path) -> pd.DataFrame:
    """
    Load the raw BTS flight data CSV with explicit dtypes.

    We specify dtypes at load time for two reasons:
    1. Memory efficiency — category & int8 use far less RAM than object & int64
    2. Correctness — ensures numeric columns aren't read as strings

    Args:
        filepath: Path to the raw CSV file (e.g., data/raw/flight_data.csv)

    Returns:
        Raw DataFrame with ~603k rows and 21 columns

    Raises:
        FileNotFoundError: If the CSV file doesn't exist at the given path
    """
    try:
        df = pd.read_csv(filepath, dtype=RAW_DTYPE_MAP)
        logger.info(f"Loaded raw data: {df.shape[0]:,} rows x {df.shape[1]} columns")
        logger.info(f"Memory usage: {df.memory_usage(deep=True).sum() / 1024**2:.1f} MB")
        return df
    except FileNotFoundError:
        logger.error(f"Raw data file not found: {filepath}")
        raise


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove exact duplicate rows from the dataset.

    The BTS dataset contains ~20,984 duplicate rows (~3.5% of data).
    These are likely data loading artifacts from the BTS download process.

    WHY THIS MATTERS FOR ML:
        If duplicates leak into both train and test sets, they cause
        data leakage — the model memorizes training examples that appear
        in the test set, giving artificially high evaluation metrics.

    Args:
        df: Input DataFrame (may contain duplicates)

    Returns:
        DataFrame with duplicate rows removed (keeps first occurrence)
    """
    n_before = len(df)
    n_duplicates = df.duplicated().sum()

    # Use .copy() per project rules — never modify the original
    df_clean = df.drop_duplicates(keep="first").copy()

    n_after = len(df_clean)
    logger.info(
        f"Removed {n_duplicates:,} duplicate rows "
        f"({n_before:,} → {n_after:,})"
    )
    return df_clean


def remove_cancelled(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove cancelled flights from the dataset.

    WHY WE REMOVE (not impute):
        - Cancelled flights have NO arrival data (ARR_DELAY is always null)
        - They are fundamentally different from delayed flights
        - Our ML task is: "given a flight that WILL fly, will it be late?"
        - Imputing ARR_DELAY for cancelled flights would inject noise
          and create a data distribution the model can't learn from

    Args:
        df: Input DataFrame containing cancelled flights

    Returns:
        DataFrame with cancelled flights removed
    """
    n_cancelled = (df["CANCELLED"] == 1.0).sum()
    df_clean = df[df["CANCELLED"] != 1.0].copy()

    logger.info(
        f"Removed {n_cancelled:,} cancelled flights "
        f"({n_cancelled / len(df) * 100:.2f}%)"
    )
    return df_clean


def remove_null_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove rows where the target variable (ARR_DELAY) is null.

    After removing cancelled flights, ~1,276 non-cancelled flights
    still have null ARR_DELAY. These are DIVERTED flights that departed
    but never arrived at the intended destination.

    WHY WE REMOVE (not impute):
        - Diverted flights didn't reach their planned destination
        - ARR_DELAY is meaningless for a flight that went somewhere else
        - Only ~0.2% of remaining data — safe to remove
        - Imputing would be guessing at a value that doesn't exist

    Args:
        df: Input DataFrame (should already have cancelled flights removed)

    Returns:
        DataFrame with null ARR_DELAY rows removed
    """
    n_null = df["ARR_DELAY"].isnull().sum()
    df_clean = df.dropna(subset=["ARR_DELAY"]).copy()

    logger.info(
        f"Removed {n_null:,} rows with null ARR_DELAY "
        f"(likely diverted flights)"
    )
    return df_clean


def fill_delay_breakdowns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fill NaN values in delay breakdown columns with 0.

    BTS only populates CARRIER_DELAY, WEATHER_DELAY, NAS_DELAY, and
    LATE_AIRCRAFT_DELAY for flights that were delayed >15 minutes.
    For on-time flights, these columns are NaN.

    The correct fill value is 0 because:
        - On-time flight → no delay → no delay CAUSE → 0 minutes of each cause
        - This is NOT missing data — it's a known value that BTS doesn't record

    ⚠️  IMPORTANT OVERFITTING WARNING:
        These delay breakdown columns are only available AFTER a flight
        lands. They MUST NOT be used as model features because they
        would cause massive data leakage. We keep them for analysis only.

    Args:
        df: Input DataFrame with NaN in delay breakdown columns

    Returns:
        DataFrame with delay breakdowns filled to 0
    """
    df_clean = df.copy()
    for col in DELAY_BREAKDOWN_COLS:
        n_filled = df_clean[col].isnull().sum()
        df_clean[col] = df_clean[col].fillna(0)
        logger.info(f"Filled {n_filled:,} NaN values in {col} with 0")

    return df_clean


def drop_redundant_cols(df: pd.DataFrame) -> pd.DataFrame:
    """
    Drop columns that are redundant or not useful for modeling.

    Columns dropped and why:
        - DEP_DELAY_NEW: Same as max(DEP_DELAY, 0) — redundant
        - ARR_DELAY_NEW: Same as max(ARR_DELAY, 0) — redundant
        - DEP_DEL15: Departure delay flag — we predict arrival delay
        - CANCELLED: All 0s after our filter — carries no information
        - ORIGIN_CITY_NAME/STATE: High cardinality; airport code is enough
        - DEST_CITY_NAME/STATE: High cardinality; airport code is enough

    Args:
        df: Input DataFrame with all original columns

    Returns:
        DataFrame with redundant columns removed
    """
    # Only drop columns that actually exist (defensive coding)
    cols_to_drop = [c for c in REDUNDANT_COLS if c in df.columns]
    df_clean = df.drop(columns=cols_to_drop)

    logger.info(
        f"Dropped {len(cols_to_drop)} redundant columns: {cols_to_drop}"
    )
    return df_clean


def rename_columns(df: pd.DataFrame) -> pd.DataFrame:
    """
    Rename BTS column names to match the project schema defined in CLAUDE.md.

    The BTS uses UPPER_SNAKE_CASE (e.g., MKT_UNIQUE_CARRIER) but our
    project schema uses CamelCase (e.g., Marketing_Airline_Network) to
    match the API contract and sklearn pipeline conventions.

    Args:
        df: Input DataFrame with BTS column names

    Returns:
        DataFrame with renamed columns matching project schema
    """
    # Only rename columns that exist in the DataFrame
    rename_map = {k: v for k, v in RENAME_MAP.items() if k in df.columns}
    df_clean = df.rename(columns=rename_map)

    logger.info(f"Renamed {len(rename_map)} columns to project schema")
    return df_clean


def create_targets(df: pd.DataFrame) -> pd.DataFrame:
    """
    Create the classification target variable: is_delayed.

    Classification target:
        is_delayed = 1 if ArrDelay > 15 minutes, else 0

    Regression target:
        ArrDelay already exists as a continuous variable (minutes)

    We use df.assign() per project coding rules (no direct column assignment).

    Args:
        df: Input DataFrame with ArrDelay column

    Returns:
        DataFrame with new is_delayed column added
    """
    df_clean = df.assign(
        is_delayed=(df["ArrDelay"] > 15).astype(int)
    )

    delay_rate = df_clean["is_delayed"].mean()
    logger.info(
        f"Created is_delayed target — "
        f"delay rate: {delay_rate * 100:.1f}% "
        f"({df_clean['is_delayed'].sum():,} delayed / "
        f"{len(df_clean):,} total)"
    )
    return df_clean


def clip_outliers(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clip extreme delay values to prevent outliers from dominating the model.

    WHY WE CLIP (not remove):
        - Extreme delays are REAL events — removing them loses valid data
        - Clipping preserves the sample while bounding the value
        - Prevents a few 3000+ minute delays from dominating MSE loss
        - The model still learns "very late" but not "absurdly late"

    Bounds (based on domain knowledge):
        - DepDelay: [-60, 600] minutes (10 hour max)
        - ArrDelay: [-90, 600] minutes (10 hour max)

    Args:
        df: Input DataFrame with delay columns

    Returns:
        DataFrame with clipped delay values
    """
    df_clean = df.copy()

    for col, (lower, upper) in CLIP_BOUNDS.items():
        if col in df_clean.columns:
            n_clipped_low = (df_clean[col] < lower).sum()
            n_clipped_high = (df_clean[col] > upper).sum()
            df_clean[col] = df_clean[col].clip(lower, upper)

            logger.info(
                f"Clipped {col}: {n_clipped_low:,} below {lower}, "
                f"{n_clipped_high:,} above {upper}"
            )

    return df_clean


def cast_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Cast columns to memory-efficient dtypes.

    Uses int8 for small integers (Month, DayOfWeek, is_delayed) and
    float32 for decimal values. This cuts memory usage significantly
    compared to the default int64/float64.

    Args:
        df: Input DataFrame with default dtypes

    Returns:
        DataFrame with optimized dtypes
    """
    # Only cast columns that exist
    type_map = {k: v for k, v in FINAL_DTYPES.items() if k in df.columns}
    df_clean = df.astype(type_map)

    mem_mb = df_clean.memory_usage(deep=True).sum() / 1024**2
    logger.info(f"Cast types — final memory usage: {mem_mb:.1f} MB")
    return df_clean


def validate_cleaned_data(df: pd.DataFrame) -> bool:
    """
    Run validation assertions on the cleaned DataFrame.

    This is our safety net — if any check fails, we know the cleaning
    pipeline has a bug. These checks catch issues before bad data
    reaches the model training step.

    Args:
        df: Cleaned DataFrame to validate

    Returns:
        True if all validations pass

    Raises:
        AssertionError: If any validation check fails
    """
    # 1. No null values anywhere
    total_nulls = df.isnull().sum().sum()
    assert total_nulls == 0, f"Found {total_nulls} null values!"
    logger.info("✅ No null values")

    # 2. No duplicate rows
    n_dups = df.duplicated().sum()
    assert n_dups == 0, f"Found {n_dups} duplicate rows!"
    logger.info("✅ No duplicate rows")

    # 3. Target variable is binary
    assert set(df["is_delayed"].unique()) <= {0, 1}, \
        f"is_delayed has unexpected values: {df['is_delayed'].unique()}"
    logger.info("✅ is_delayed is binary (0/1)")

    # 4. All required columns present
    required = [
        "Month", "DayOfWeek", "Marketing_Airline_Network",
        "Origin", "Dest", "DepDelay", "ArrDelay", "Distance", "is_delayed"
    ]
    missing = [col for col in required if col not in df.columns]
    assert not missing, f"Missing required columns: {missing}"
    logger.info("✅ All required columns present")

    # 5. Value ranges are reasonable
    assert df["Month"].min() >= 1 and df["Month"].max() <= 12
    assert df["DayOfWeek"].min() >= 1 and df["DayOfWeek"].max() <= 7
    assert df["Distance"].min() > 0
    logger.info("✅ Value ranges are valid")

    logger.info(
        f"✅ All validations passed — "
        f"{len(df):,} rows x {df.shape[1]} columns"
    )
    return True


# ============================================================
# MAIN PIPELINE
# Orchestrates all cleaning steps in the correct order.
# This is the single entry point for the cleaning pipeline.
# ============================================================


def run_cleaning_pipeline(
    df: pd.DataFrame,
    output_path: Optional[Path] = None,
) -> pd.DataFrame:
    """
    Run the full data cleaning pipeline on raw BTS flight data.

    Pipeline Steps (in order):
        1. Remove duplicate rows (~21k rows)
        2. Remove cancelled flights (~29k rows)
        3. Remove null ARR_DELAY rows (~1.3k diverted flights)
        4. Fill delay breakdown NaN with 0
        5. Drop redundant columns
        6. Rename columns to project schema
        7. Create target variables (is_delayed)
        8. Clip extreme outlier values
        9. Cast to memory-efficient types
        10. Validate final dataset

    Args:
        df: Raw DataFrame loaded from BTS CSV
        output_path: Optional path to save cleaned CSV. If None, data
                     is returned without saving.

    Returns:
        Cleaned, validated DataFrame ready for feature engineering

    Raises:
        AssertionError: If final validation checks fail
    """
    logger.info("=" * 60)
    logger.info("Starting data cleaning pipeline...")
    logger.info("=" * 60)
    n_original = len(df)

    # Step 1: Remove duplicates
    df = remove_duplicates(df)

    # Step 2: Remove cancelled flights
    df = remove_cancelled(df)

    # Step 3: Remove rows where target (ARR_DELAY) is null
    df = remove_null_targets(df)

    # Step 4: Fill delay breakdown NaNs with 0
    df = fill_delay_breakdowns(df)

    # Step 5: Drop redundant columns
    df = drop_redundant_cols(df)

    # Step 6: Rename to project schema
    df = rename_columns(df)

    # Step 7: Create target variables
    df = create_targets(df)

    # Step 8: Clip extreme outliers
    df = clip_outliers(df)

    # Step 9: Cast to efficient types
    df = cast_types(df)

    # Step 10: Validate
    validate_cleaned_data(df)

    # Summary
    n_removed = n_original - len(df)
    logger.info("=" * 60)
    logger.info(f"Cleaning complete: {n_original:,} → {len(df):,} rows")
    logger.info(f"Removed {n_removed:,} rows ({n_removed / n_original * 100:.1f}%)")
    logger.info("=" * 60)

    # Optionally save to disk
    if output_path is not None:
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(output_path, index=False)
        file_size_mb = output_path.stat().st_size / 1024**2
        logger.info(f"Saved cleaned data to {output_path} ({file_size_mb:.1f} MB)")

    return df


# ============================================================
# CLI ENTRY POINT
#   Run: uv run python -m etl.clean
# ============================================================
if __name__ == "__main__":
    # Configure logging for CLI usage
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # Define paths using pathlib (per project rules — no os.path)
    project_root = Path(__file__).resolve().parent.parent
    raw_path = project_root / "data" / "raw" / "flight_data.csv"
    clean_path = project_root / "data" / "cleaned" / "flight_data_cleaned.csv"

    logger.info(f"Project root: {project_root}")
    logger.info(f"Raw data path: {raw_path}")
    logger.info(f"Clean output path: {clean_path}")

    # Load and clean
    df_raw = load_raw_data(raw_path)
    df_clean = run_cleaning_pipeline(df_raw, output_path=clean_path)

    logger.info("Done! ✈️")
