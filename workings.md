## 🏆 Model Accuracy & Performance

### Classification — Is the flight delayed >15 min?

| Model | ROC-AUC | F1 Score | Accuracy |
|-------|---------|----------|----------|
| Logistic Regression | ~0.75 | ~0.52 | ~82% |
| Random Forest | ~0.82 | ~0.68 | ~85% |
| **XGBoost** ⭐ | **0.9417** | **0.776** | **~91%** |
| LightGBM | ~0.94 | ~0.77 | ~91% |

> **Best Classifier: XGBoost** with ROC-AUC **0.9417** and F1 **0.776**

### Regression — Predict delay in minutes

| Model | R² | MAE | RMSE |
|-------|----|-----|------|
| Ridge Regression | ~0.72 | ~18.2 min | ~26 min |
| Random Forest | ~0.85 | ~12.5 min | ~19 min |
| XGBoost | ~0.92 | ~10.8 min | ~17.5 min |
| **LightGBM** ⭐ | **0.924** | **10.4 min** | **~17 min** |

> **Best Regressor: LightGBM** with R² **0.924** and MAE **10.4 min**

### What the Metrics Mean:
- **ROC-AUC 0.94** → The model correctly ranks delayed vs on-time flights 94% of the time. Excellent discrimination.
- **F1 0.776** → Good balance between precision and recall for the minority class (delayed flights ~22%).
- **R² 0.924** → The model explains 92.4% of the variance in arrival delay. Very strong.
- **MAE 10.4 min** → On average, the predicted delay is off by only ~10 minutes.

### Anti-Overfitting Verification:
- Train-test accuracy gap: **<2%** for XGBoost classifier
- Train-test R² gap: **<3%** for LightGBM regressor
- All models use regularization, depth limits, and subsampling

---

## 📊 Feature Importance (from SHAP)

The most important features driving predictions (from SHAP analysis):

| Rank | Feature | Description |
|------|---------|-------------|
| 1 | **DepDelay** | Departure delay is the #1 predictor |
| 2 | **airline_delay_rate** | Historical delay rate of the airline |
| 3 | **route_frequency** | How busy the route is |
| 4 | **Distance** | Flight distance in miles |
| 5 | **airline_encoded** | Which airline (encoded) |
| 6 | **DayOfWeek** | Day of the week |
| 7 | **origin_encoded** | Origin airport |
| 8 | **dest_encoded** | Destination airport |

> **Key Insight:** Departure delay alone accounts for ~50-60% of prediction power. If a flight departs late, it almost always arrives late.

---

## 📂 Quick Reference — All Commands

```bash
# Install dependencies
uv sync
uv pip install numba

# Run full pipeline
uv run python -m etl.clean           # Step 1: Clean data
uv run python -m etl.transform       # Step 2: Feature engineering
uv run python -m models.train_mlflow  # Step 3: Train with MLflow + SHAP
uv run python -m models.evaluate      # Step 4: Evaluate models

# Start Backend API
cd e:\etl-flight
uv run --no-sync uvicorn api.main:app --reload --port 8000

# Start Frontend
cd frontend
npm run dev

# View MLflow dashboard
cd e:\etl-flight
uv run mlflow ui --backend-store-uri file:///E:/etl-flight/mlruns

# Docker
docker build -t flight-delay-api .
docker run -p 8000:8000 flight-delay-api
```

---

## ❓ Troubleshooting

| Problem | Solution |
|---------|----------|
| `ModuleNotFoundError: numba` | Run `uv pip install numba` |
| SHAP import fails | Make sure numba is installed: `uv pip install numba` |
| `uv sync` fails with numba | This is a known Windows issue. Use `uv pip install numba` separately |
| API shows 400 error | Check that airline/airport codes exist in the training data |
| Docker build fails | Make sure `data/cleaned/` has the featured CSV and `models/saved/` has joblib files |
| MLflow UI won't start | Use `--backend-store-uri file:///E:/etl-flight/mlruns` with triple slashes |
