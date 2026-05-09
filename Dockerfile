# ============================================================
# Dockerfile — Flight Delay Prediction API
# ============================================================
# Multi-stage build for a lean production image.
#
# Build:  docker build -t flight-delay-api .
# Run:    docker run -p 8000:8000 flight-delay-api
# Docs:   http://localhost:8000/docs
# ============================================================

# ============================================================
# Stage 1: Build the React Frontend
# ============================================================
FROM node:20-slim AS frontend-build
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm install
COPY frontend/ ./
# Build the Vite application to /frontend/dist
RUN npm run build


# ============================================================
# Stage 2: Build the FastAPI Backend
# ============================================================
FROM python:3.11-slim AS base

# Prevent Python from writing .pyc files and enable unbuffered output
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# Install system dependencies for LightGBM + XGBoost
RUN apt-get update && apt-get install -y --no-install-recommends \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# ============================================================
# Install uv for dependency management
# ============================================================
COPY --from=ghcr.io/astral-sh/uv:latest /uv /uvx /bin/

# Copy dependency files first for Docker layer caching
COPY pyproject.toml uv.lock ./

# Install dependencies (frozen to match local lockfile)
RUN uv sync --frozen --no-dev --no-install-project

# ============================================================
# Copy application code
# ============================================================
COPY api/ ./api/
COPY models/ ./models/
COPY etl/ ./etl/
COPY data/cleaned/ ./data/cleaned/

# Copy built frontend from Stage 1
COPY --from=frontend-build /frontend/dist ./frontend/dist

# ============================================================
# Runtime configuration
# ============================================================
EXPOSE 8000

# Health check for container orchestrators
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8000/health')" || exit 1

# Start the API server
CMD ["uv", "run", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
