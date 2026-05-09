# ✈️ FlightIQ - U.S. Flight Delay Prediction System

![React](https://img.shields.io/badge/react-%2320232a.svg?style=for-the-badge&logo=react&logoColor=%2361DAFB)
![FastAPI](https://img.shields.io/badge/FastAPI-005571?style=for-the-badge&logo=fastapi)
![Python](https://img.shields.io/badge/python-3670A0?style=for-the-badge&logo=python&logoColor=ffdd54)
![Docker](https://img.shields.io/badge/docker-%230db7ed.svg?style=for-the-badge&logo=docker&logoColor=white)

An end-to-end Machine Learning web application designed to predict U.S. domestic flight delays. Built with **React** (Vite + Tailwind), served via **FastAPI**, and powered by **XGBoost** and **LightGBM** models, the application provides high-accuracy predictions and SHAP-based AI explainability for flight operations.

---

## 🚀 What Does It Predict?

FlightIQ answers two critical questions for any scheduled flight:
1. **Will it be delayed?** (Classification using XGBoost)
    - Predicts if the flight will experience a significant delay (>15 mins).
    - Achieves an outstanding **ROC-AUC of 0.941** and ~91% Accuracy.
2. **By exactly how many minutes?** (Regression using LightGBM)
    - Estimates the exact arrival delay duration in minutes.
    - Achieves an **R² of 0.924** and a Mean Absolute Error of ±10.4 mins.
3. **Why?** (Explainability using SHAP)
    - Uses `shap.TreeExplainer` to identify the **top 5 factors** causing the prediction (e.g., departure delay, airline's historical performance, route frequency) and quantifies their exact impact.

### Input Factors:
To get a prediction, users input realistic aviation data:
- **Airline:** 2-letter IATA code (e.g., `DL`, `AA`, `UA`)
- **Origin Airport:** 3-letter IATA code (e.g., `JFK`, `LGA`)
- **Destination Airport:** 3-letter IATA code (e.g., `LAX`, `MIA`)
- **Distance:** Flight distance in miles
- **Departure Delay:** Known or anticipated departure delay in minutes (can be negative for early departure)
- **Day of Week:** Monday (1) through Sunday (7)

---

## 🗃️ The Dataset

- **Source:** Bureau of Transportation Statistics (BTS) — Reporting Carrier On-Time Performance.
- **Period analyzed:** January 2024.
- **Size:** Originally ~603,000 rows.
- **ETL Pipeline:** Cleaned to remove duplicates (20k), cancelled flights (29k, since they technically never arrive to have a delay value), and diverted flights. Produced a highly refined dataset of **~566,000 unique flights**.
- **Internal Feature Engineering:** Automatically derives distance buckets, `is_weekend` flags, automated route frequency scores, and carrier historical delay rates based on user inputs.

---


### API Endpoints:

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Welcome message |
| GET | `/health` | Model status check |
| GET | `/metrics` | Model performance stats for dashboard |
| GET | `/history` | Last 10 predictions |
| POST | `/predict` | Predict delay probability + minutes |
| POST | `/explain` | Predict with SHAP explanations |


---


## 🧩 System Architecture 

- **Frontend:** React, Vite, Tailwind CSS v4, Recharts (for SHAP visualizations)
- **Backend API:** FastAPI, Pydantic v2 (strict validation), Pandas/Scikit-learn
- **ML Experiment Tracking:** MLflow (logs models, metrics, and SHAP PNG plots)
- **Containerization:** Multi-stage Docker, compiling the Vite frontend and exposing it statically through FastAPI in a single unified container on port `8000`.

---

### Install dependencies:
```bash
cd e:\etl-flight
uv sync
uv pip install numba   # Required for SHAP on Windows
```

---

## 1️⃣ Data Cleaning (ETL Step 1)

Cleans the raw BTS CSV: removes duplicates, cancelled flights, nulls, clips outliers.

```bash
uv run python -m etl.clean
```

**Input:** `data/raw/flight_data.csv` (603k rows)  
**Output:** `data/cleaned/flight_data_cleaned.csv` (566k rows)

---

## 2️⃣ Feature Engineering (ETL Step 2)

Creates ML features: weekend flag, distance buckets, route frequency, airline encoding.

```bash
uv run python -m etl.transform
```

**Input:** `data/cleaned/flight_data_cleaned.csv`  
**Output:** `data/cleaned/flight_data_featured.csv`

---

## 3️⃣ Model Training (Original — No MLflow)

Trains 4 classifiers + 4 regressors, saves best models with joblib.

```bash
uv run python -m models.train
```

**Output:**
- `models/saved/best_classifier.joblib`
- `models/saved/best_regressor.joblib`
- `models/saved/model_metadata.json`

---

## 4️⃣ Model Training with MLflow + SHAP ⭐

**This is the recommended training command.** Logs everything to MLflow and generates SHAP explainability artifacts.

```bash
uv run python -m models.train_mlflow
```

**What gets logged:**
- All 8 model hyperparameters → MLflow params
- All evaluation metrics → MLflow metrics
- Trained model pipelines → MLflow artifacts
- SHAP summary plots (PNG) → MLflow artifacts
- SHAP feature importance (CSV) → MLflow artifacts
- Best model files (.joblib) → MLflow artifacts

**Output:**
- `models/saved/best_classifier.joblib`
- `models/saved/best_regressor.joblib`
- `models/saved/model_metadata.json`
- `models/saved/mlflow_artifacts/` (SHAP plots + CSVs)
- `mlruns/` (MLflow tracking data)

### View MLflow UI:
```bash
uv run mlflow ui --backend-store-uri file:///E:/etl-flight/mlruns
```
Then open: **http://localhost:5000**

---

## 5️⃣ Model Evaluation

Run standalone evaluation on saved models:

```bash
uv run python -m models.evaluate
```

---

## 6️⃣ FastAPI Server ⭐

Start the prediction API:

```bash
.\.venv\Scripts\activate
```

```bash
uv run --no-sync uvicorn api.main:app --reload --port 8000
```

Then open: **http://localhost:8000/docs** (Swagger UI)


---

## 7️⃣ Frontend Web App ⭐

```bash
cd frontend

# Install dependencies (first time only)
npm install

# Start development server
npm run dev
```

Then open: **http://localhost:5173**

---

## 8️⃣ Docker ⭐ (Complete Step-by-Step Guide)

### 1. Build Image (First Time Only)
To create the Docker image from your code:
```bash
docker build -t flight-delay-api .
```

### 2. Create & Start Container (First Time Only)
To create and run a container from the image:
```bash
docker run -d -p 8000:8000 --name flight-delay-app flight-delay-api
```
*(Your app is now live at `http://localhost:8000`)*

### 3. Stop Container
To stop the running container:
```bash
docker stop flight-delay-app
```

### 4. Start Existing Container
If the container was created previously and is currently stopped, start it again without rebuilding:
```bash
docker start flight-delay-app
```

![alt text](image.png)
![alt text](image-2.png)