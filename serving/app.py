"""Production FastAPI REST service for real-time financial fraud detection.

Endpoints:
- GET  /health        : Liveness/readiness check with model version & fallback counters.
- POST /predict       : Single-transaction real-time scoring with Pydantic validation.
- POST /predict/batch : Vectorized micro-batch scoring (up to 1,000 records/request).
"""

from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

from fastapi import FastAPI, HTTPException, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from serving.inference import FraudInferenceEngine
from serving.schemas import (
    BatchPredictionResponse,
    BatchPredictRequest,
    HealthResponse,
    PredictionResponse,
    TransactionPayload,
)
from src.config import ARTIFACTS_DIR

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fraud_api")


def create_app(artifacts_dir: Path | None = None) -> FastAPI:
    """Application factory enabling clean dependency injection for testing."""
    resolved_dir = artifacts_dir or Path(os.environ.get("ARTIFACTS_DIR", str(ARTIFACTS_DIR)))
    engine = FraudInferenceEngine(artifacts_dir=resolved_dir)

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        engine.load()
        yield

    app = FastAPI(
        title="Real-Time Financial Fraud Detection API",
        description=(
            "Production-grade ML inference service with leak-free preprocessing, "
            "cost-sensitive XGBoost scoring, Pydantic v2 payload validation, "
            "and automatic heuristic fallback under service degradation."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )
    app.state.engine = engine

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            content={
                "error_code": "SCHEMA_VALIDATION_ERROR",
                "message": "Malformed transaction payload rejected by API schema contract.",
                "details": exc.errors(),
            },
        )

    @app.get("/health", response_model=HealthResponse, tags=["Operations"])
    def health() -> HealthResponse:
        return HealthResponse(**app.state.engine.health_status())

    @app.post("/predict", response_model=PredictionResponse, tags=["Inference"])
    def predict(payload: TransactionPayload) -> PredictionResponse:
        try:
            results, _, _ = app.state.engine.score_records([payload.model_dump()])
            return PredictionResponse(**results[0])
        except Exception as exc:
            logger.exception("Unhandled inference error")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error_code": "INFERENCE_FAILURE", "message": str(exc)},
            ) from exc

    @app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["Inference"])
    def predict_batch(request: BatchPredictRequest) -> BatchPredictionResponse:
        try:
            records = [tx.model_dump() for tx in request.transactions]
            results, engine_used, total_ms = app.state.engine.score_records(records)
            flagged = sum(1 for r in results if r["is_fraud"])
            return BatchPredictionResponse(
                count=len(results),
                flagged_fraud_count=flagged,
                scoring_engine=engine_used,
                total_latency_ms=total_ms,
                predictions=[PredictionResponse(**r) for r in results],
            )
        except Exception as exc:
            logger.exception("Unhandled batch inference error")
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail={"error_code": "BATCH_INFERENCE_FAILURE", "message": str(exc)},
            ) from exc

    return app


app = create_app()
