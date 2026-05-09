# ✈️ Flight Delay Prediction — Project Context for Claude Code

## 🎯 Project Goal
End-to-End ML System: ETL → ML → MLOps → Cloud Deployment  
**Dataset:** BTS Airline On-Time Performance (January 2024, ~603k rows)

### Tasks:
- **Classification:** Will flight be delayed >15 min? (Yes/No)
- **Regression:** Predict arrival delay in minutes

---

## 📁 Project Structure
```
flight_delay/
├── CLAUDE.md               ← you are here
├── pyproject.toml          ← uv project file
├── .env                    ← secrets (DB URL etc), never commit
├── .gitignore
├── Dockerfile              ← Production Docker image
├── .dockerignore           ← Docker build exclusions
├── data/
│   ├── raw/                ← BTS CSV goes here
│   └── cleaned/            ← Cleaned + featured CSVs
├── etl/
│   ├── __init__.py
│   ├── clean.py            ← null handling, type fixes
│   └── transform.py        ← feature engineering
├── models/
│   ├── __init__.py
│   ├── train.py            ← Original training pipeline
│   ├── train_mlflow.py     ← MLflow + SHAP training pipeline ⭐
│   ├── evaluate.py         ← metrics
│   └── saved/              ← joblib saved models + metadata
│       ├── best_classifier.joblib
│       ├── best_regressor.joblib
│       ├── model_metadata.json
│       └── mlflow_artifacts/  ← SHAP plots & CSVs
├── api/
│   ├── __init__.py
│   ├── main.py             ← FastAPI app ⭐
│   └── schemas.py          ← Pydantic models ⭐
├── mlruns/                 ← MLflow tracking directory
├── notebooks/
│   ├── 01_data_cleaning.ipynb
│   ├── 02_feature_engineering.ipynb
│   └── 03_model_training.ipynb
└── tests/
    └── test_etl.py
```

---

## 🗃️ Dataset Info
- **Source:** BTS TranStats — Reporting Carrier On-Time Performance
- **File:** Raw CSV in `data/raw/`
- **Rows:** ~603,000
- **Year/Month:** 2024, January

### Selected Columns:
| Column | Description |
|--------|-------------|
| `FlightDate` | Flight date |
| `Month`, `DayOfWeek` | Time features |
| `Marketing_Airline_Network` | Airline code |
| `Origin`, `Dest` | Airport codes |
| `DepDelay` | Departure delay (minutes) |
| `ArrDelay` | Arrival delay (minutes) ← regression target |
| `ArrDel15` | Delayed >15min indicator ← classification target |
| `Distance` | Flight distance (miles) |
| `Cancelled` | Cancelled flag |
| `CarrierDelay` | Carrier caused delay |
| `WeatherDelay` | Weather caused delay |
| `NASDelay` | National Air System delay |
| `LateAircraftDelay` | Late aircraft delay |

---

## ⚙️ Tech Stack
```
Runtime:      Python 3.11+, uv (package manager)
ETL:          pandas, numpy
ML:           scikit-learn, XGBoost, LightGBM
Explainability: SHAP (TreeExplainer)
Tracking:     MLflow
API:          FastAPI + uvicorn + Pydantic v2
Container:    Docker
CI/CD:        GitHub Actions (planned)
Cloud:        AWS EC2 + ECR  OR  GCP Cloud Run
```

---

## 🔄 Development Phases

### ✅ DONE
- [x] Dataset downloaded from BTS (603k rows, Jan 2024)
- [x] Fields selected: 13 relevant columns
- [x] Project structure planned
- [x] Setup uv project + install dependencies
- [x] Load CSV into pandas (data/raw/flight_data.csv)
- [x] Data cleaning pipeline (etl/clean.py + notebooks/01_data_cleaning.ipynb)
  - Removed 20,984 duplicates, 29,078 cancelled, 1,276 diverted
  - Final: 566,185 rows x 14 columns → data/cleaned/flight_data_cleaned.csv
- [x] Create target columns (is_delayed binary + ArrDelay regression)
- [x] Feature engineering (etl/transform.py + notebooks/02_feature_engineering.ipynb)
  - Weekend flag, distance buckets, route frequency, airline encoding/delay rate
  - Output: data/cleaned/flight_data_featured.csv
- [x] Model training notebook (notebooks/03_model_training.ipynb)
  - 4 classifiers: LogReg, RF, XGBoost, LightGBM
  - 4 regressors: Ridge, RF, XGBoost, LightGBM
  - Anti-overfitting: regularization, depth limits, subsampling, CV
- [x] Model training script (models/train.py)
- [x] Model evaluation script (models/evaluate.py)
- [x] Save model with joblib (models/saved/)
- [x] **MLflow experiment tracking** (models/train_mlflow.py) ⭐
  - Logs all hyperparameters, metrics, models to MLflow
  - 8+1 runs per training session (4 classifiers + 4 regressors + best_models_shap)
  - SHAP summary plots and feature importance CSVs as artifacts
- [x] **SHAP explainability** integrated into training + API ⭐
  - TreeExplainer for tree-based models
  - Global: summary plots, bar plots, importance CSVs
  - Local: /explain endpoint returns top 5 SHAP features per prediction
- [x] **FastAPI `/predict` endpoint** ⭐
  - POST /predict → classification + regression predictions
  - POST /explain → SHAP-based explanations
  - GET /health → model status check
  - Full input validation with Pydantic v2
- [x] **Dockerfile** for containerized deployment ⭐
  - python:3.11-slim base
  - uv for dependency management
  - Health check built in
  - Exposes port 8000

### ⏳ LEVEL 2 — Pending
- [ ] GitHub Actions CI/CD
- [ ] AWS/GCP deployment
- [ ] Model monitoring (Evidently AI)
- [ ] Retraining pipeline (Airflow/cron)

---

## 🧠 ML Details

### Feature Columns (Leakage-Safe):
```python
FEATURE_COLS = [
    "Month", "DayOfWeek", "DepDelay", "Distance",
    "is_weekend", "distance_bucket_encoded",
    "airline_encoded", "origin_encoded", "dest_encoded",
    "route_frequency", "airline_delay_rate",
]
```

### 🏆 Model Results:
| Task | Best Model | Key Metrics |
|------|-----------|-------------|
| Classification | **XGBoost** | ROC-AUC: **0.9417**, F1: **0.776**, Accuracy: ~91% |
| Regression | **LightGBM** | R²: **0.924**, MAE: **10.4 min**, RMSE: ~17 min |

### Anti-Overfitting Measures:
- Regularization (L1/L2) on all models
- max_depth=6/15 limits on tree models
- subsample=0.8 + colsample_bytree=0.8 for XGBoost/LightGBM
- Stratified train/test split preserving class balance
- Post-flight leakage columns explicitly excluded
- Train/test gap monitoring in evaluation

---

## 🔍 SHAP Explainability

### Implementation:
- ✅ `TreeExplainer` for XGBoost/RF/LightGBM
- ✅ Summary plot + bar plot saved as MLflow artifacts
- ✅ Per-feature SHAP importance logged to MLflow as metrics
- ✅ `/explain` endpoint returns top 5 SHAP features per prediction
- ✅ Sample 5000 rows for SHAP plots (per rules)

---

## 🔌 API Contract

### POST `/predict`
```json
// Input
{
  "airline": "AA",
  "origin": "JFK",
  "dest": "LAX",
  "distance": 2475.0,
  "day_of_week": 3,
  "dep_delay": 10.0
}

// Output
{
  "delay_probability": 0.5415,
  "prediction": "Delayed",
  "estimated_delay_minutes": -0.14
}
```

### POST `/explain`
```json
// Output
{
  "prediction": "Delayed",
  "delay_probability": 0.5415,
  "estimated_delay_minutes": -0.14,
  "top_reasons": [
    {"feature": "DayOfWeek", "impact": -0.3497},
    {"feature": "DepDelay", "impact": -0.3161},
    {"feature": "airline_encoded", "impact": 0.2422},
    {"feature": "route_frequency", "impact": 0.2229},
    {"feature": "Distance", "impact": 0.2225}
  ]
}
```

---

## 🗺️ Current Session Task
> **Update this section every session so Claude knows where we left off**

**Last completed:** MLflow tracking, SHAP explainability, FastAPI /predict + /explain endpoints, Dockerfile  
**Currently working on:** Documentation finalization  
**Next immediate task:** GitHub Actions CI/CD, cloud deployment  

Files modified this session:
- `models/train_mlflow.py` — MLflow + SHAP training pipeline (NEW)
- `api/__init__.py` — API package init (NEW)
- `api/schemas.py` — Pydantic v2 schemas (NEW)
- `api/main.py` — FastAPI application with /predict, /explain, /health (NEW)
- `Dockerfile` — Production Docker image (NEW)
- `.dockerignore` — Docker build exclusions (NEW)
- `CLAUDE.md` — Updated with all new progress
- `AGENTS.md` — Updated project structure

---

## 📝 Notes & Decisions
- Using `uv` instead of pip for package management
- Starting with January 2024 data only (manageable size)
- MLflow for experiment tracking (not optional — graded)
- Azure student account available for cloud if needed
- SHAP requires numba — install numba separately with `uv pip install numba`
- Cancelled flights REMOVED (not imputed) — no arrival data exists
- Delay breakdown NaNs filled with 0 — on-time flights have 0 delay cause
- Outliers CLIPPED to [-90,600] not removed — extreme delays are real events
- Post-flight columns (CarrierDelay etc.) flagged as LEAKAGE — not used as features
- PostgreSQL step SKIPPED — using CSV-based pipeline instead