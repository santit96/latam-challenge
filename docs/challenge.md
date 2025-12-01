# Flight Delay Prediction API - Implementation Decisions

## Overview

This document outlines the key decisions made to operationalize the flight delay prediction model for SCL airport.
Implementation focused on a minimal, maintainable production baseline: logistic regression for operational simplicity, clear architectural layering (model/service/API), early artifact creation and model load and CI/CD pipelines.

I implemented a complete ML service with FastAPI, added proper error handling and input validation, created a service layer for better architecture, configured Docker for dev and production environments, and set up CI/CD pipelines with automated testing and model training.


## Model Implementation

### Preprocessing
Only three steps kept from DS notebook:
1. Categorical dummies for `OPERA`, `TIPOVUELO`, `MES`
2. Restrict to provided TOP_10_FEATURES (missing ones filled with 0)
3. Compute `min_diff` then binary `delay` (>15 min)

Only added these operations because the rest of the operations made in the notebook, like the creation of new columns and data transformation, were not used for training but mainly for data analysis and were discarded later.
There were many original raw columns deliberately excluded per DS choice.
I did not extended feature set or changed any DS decisions made.

### Model Selection
Chose **Logistic Regression** over XGBoost (both showed similar performance). Although it may have some disadvantages like may miss complex feature interactions or it may perform worst if new features are added, I think it's the right decision for a production ready model for the following reasons:

- Simpler and faster to train/infer
- Lighter on CPU/RAM
- Smaller model size
- Easier to explain and tune
- Lower maintenance overhead

Given the minimal feature set and production requirements, logistic regression provides the best baseline. More variables might improve performance but remained out of scope.

### Prediction & Persistence
- **Prediction:** Model loaded once; raises `DelayModelError` if untrained
- **Persistence:** `save_model` / `load_model` using `joblib` in `artifacts/` for reuse across deployments
- Custom `DelayModelError` exception for controlled failure modes

---

## Service Layer

Created `delay_detection_service.py` to centralize model operations:
- `train_and_save_model`: Orchestrates data prep, training, and persistence
- `predict_delay`: Handles preprocessing and prediction

Did this to separate business logic from API and model layer. Enables dependency injection pattern: API loads `DelayModel` once at startup, avoiding per-request initialization overhead.

---

## API Design

FastAPI application with:
- Model load optimization: Model loaded during lifespan event at app startup (single load, reduced latency)
- Input validation: Pydantic request/response models ensure data validation
- Service creation: `/predict` endpoint delegates to service layer
- Error handling: Custom exception handlers return clean, user-friendly responses

---

## CI/CD & Operational Choices

### Model Training in CD
Model artifact built and saved during CD pipeline, not at runtime:

- Faster application startup
- No cold training delays
- Consistent, reproducible model across environments
- Lower production compute costs
- The possibility to have version-controlled models

Tests were adjusted to expect pre-trained artifacts.

### Docker Strategy
- Separated images for dev and production
- Multi-stage builds in production: Final image optimized for size and faster deployment

### CI testing and code format
- Unit tests with coverage reporting
- Pre-commit hooks for code quality
- Integrated into CI for early failure detection

---

## How to Use the API locally

### Option 1: Local Development (without Docker)

1. **Install dependencies:**
   ```bash
   make install
   ```

2. **Train the model:**
   ```bash
   make model-test
   ```

3. **Run the API:**
   ```bash
   make run
   ```
   The API will be available at `http://localhost:8000`

4. **Run tests:**
   ```bash
   make model-test
   make api-test
   ```

### Option 2: Docker

1. **Start the application:**
   ```bash
   docker-compose up
   ```
   The API will be available at `http://localhost:8000`

2. **Run commands inside the container:**
   ```bash
   # Access container shell
   docker-compose exec api bash

   # Inside container, run make commands
   make model-test
   make api-test
   ```

**Note:** When using Docker, all dependencies and the model are already included in the image. You don't need to install dependencies or train the model separately.

---

## Cloud Deployment

The API is deployed on Google Cloud Platform (GCP) using Cloud Run. The CD pipeline automatically deploys on pushes to the main branch.

**Deployment process:**
1. CI pipeline trains model and runs tests
2. Docker production image is built with multi-stage optimization
3. Image is pushed to Google Artifact Registry
4. Cloud Run service is automatically updated with the new image

The production URL is configured in the `Makefile` for stress testing.

---

## API Endpoints

#### Health Check
```bash
GET /health
```
Returns API status.

#### Predict Flight Delays
```bash
POST /predict
```

**Request body example:**
```json
{
  "flights": [
    {
      "OPERA": "Grupo LATAM",
      "TIPOVUELO": "N",
      "MES": 7
    }
  ]
}
```

**Field descriptions:**
- `OPERA`: Airline operator name (e.g., "Grupo LATAM", "Sky Airline", "Copa Air")
- `TIPOVUELO`: Flight type - `"N"` for National, `"I"` for International
- `MES`: Month number (1-12)

**Response example:**
```json
{
  "predict": [0]
}
```

Where `0` = no delay, `1` = delay expected.


## Testing

Run all tests:
```bash
make model-test
make api-test
```

Run with coverage:
```bash
make test-coverage
```

Run stress tests (against deployed API):
```bash
make stress-test
```


## Potential Improvements

While the current implementation provides a solid production baseline, there are several areas where the project could be improved:

- Experiment tracking & model versioning: add an experiment tracker (e.g., MLflow) to record runs, parameters, metrics and artifacts. Use model versioning to tag production candidates and enable rollbacks. This lets us pick the best model and compare training metrics with production behavior.
- Observability & monitoring: log predictions and outcomes to a DB (or event store), monitor data drift and performance, and add alerts (Prometheus/Grafana, Sentry). This enables troubleshooting and checks in production.
- Model improvements: try richer features (time windows, origin/destination encodings, etc.), collect more labeled data, and run hyperparameter search and cross-validation to potentially improve predictions.
- Deployment policy: Now model is deployed on every push to main. The best would be to only deploy a new model when it demonstrates meaningful improvement over the current production model or when data distribution changes require it.
- Scalability & latency: we could add caching for frequent requests, and use async workers with fastapi async tools for higher concurrency.
