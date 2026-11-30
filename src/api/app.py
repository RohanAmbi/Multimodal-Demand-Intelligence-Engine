"""
===============================================================================
Project : Multimodal Retail Demand Intelligence Platform
File    : app.py

Purpose
-------
FastAPI inference service for the trained XGBoost demand model.

Endpoints
---------
GET  /health
POST /predict
POST /predict/batch
POST /predict/christmas-lift
POST /predict/price-scenarios

Run locally
-----------
uvicorn src.api.app:app --reload --host 0.0.0.0 --port 8000

Docs: http://127.0.0.1:8000/docs

===============================================================================
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from config import config
from src.api.predictor import DemandPredictor
from src.api.schemas import (
    BatchPredictRequest,
    BatchPredictResponse,
    ChristmasLiftResponse,
    DemandFeatures,
    DemandPrediction,
    HealthResponse,
    PriceScenarioResponse,
)
from src.utils.logger import logger

predictor = DemandPredictor()


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load model files once when the server starts."""

    try:
        predictor.load()
    except FileNotFoundError as error:
        logger.error(str(error))
        raise

    yield


app = FastAPI(
    title="Retail Demand Intelligence API",
    description=(
        "Inference for the locked XGBoost potential-demand model. "
        "Training stays offline."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


@app.get(
    "/health",
    response_model=HealthResponse,
)
def health() -> HealthResponse:
    # Paths relative to the project root: a public health check should not
    # reveal the server's directory layout.
    root = config.paths.project_root
    return HealthResponse(
        status="ok" if predictor.is_ready else "loading",
        model_loaded=predictor.is_ready,
        preprocessor_path=predictor.preprocessor_path.relative_to(root).as_posix(),
        model_path=predictor.model_path.relative_to(root).as_posix(),
    )


@app.post(
    "/predict",
    response_model=DemandPrediction,
)
def predict(row: DemandFeatures) -> DemandPrediction:
    try:
        result = predictor.predict_rows([row])[0]
    except Exception as error:
        logger.error(f"Prediction failed: {error}")
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error

    return DemandPrediction(**result)


@app.post(
    "/predict/batch",
    response_model=BatchPredictResponse,
)
def predict_batch(
    request: BatchPredictRequest,
) -> BatchPredictResponse:
    try:
        results = predictor.predict_rows(request.rows)
    except Exception as error:
        logger.error(f"Batch prediction failed: {error}")
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error

    return BatchPredictResponse(
        predictions=[
            DemandPrediction(**item)
            for item in results
        ]
    )


@app.post(
    "/predict/christmas-lift",
    response_model=ChristmasLiftResponse,
)
def christmas_lift(
    row: DemandFeatures,
) -> ChristmasLiftResponse:
    """Same week and price; only christmas_flag is flipped."""

    try:
        result = predictor.christmas_lift(row)
    except Exception as error:
        logger.error(f"Christmas lift failed: {error}")
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error

    return ChristmasLiftResponse(**result)


@app.post(
    "/predict/price-scenarios",
    response_model=PriceScenarioResponse,
)
def price_scenarios(
    row: DemandFeatures,
) -> PriceScenarioResponse:
    """Demand at relative_price 0.97, 1.00, and 1.03."""

    try:
        result = predictor.price_scenarios(row)
    except Exception as error:
        logger.error(f"Price scenarios failed: {error}")
        raise HTTPException(
            status_code=500,
            detail=str(error),
        ) from error

    return PriceScenarioResponse(**result)
