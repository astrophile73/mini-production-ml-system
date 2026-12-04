"""Strict Pydantic v2 request/response contracts for the Fraud Detection REST API.

Enforces finite numeric bounds, non-negative Amount and Time, optional nullable PCA
fields (imputed gracefully by the serialized pipeline), and structured error details.
"""

from __future__ import annotations

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator


def _check_finite_or_none(v: float | None) -> float | None:
    if v is None:
        return None
    if math.isnan(v) or math.isinf(v):
        raise ValueError("Numeric values must be finite (NaN/Inf rejected at API boundary).")
    return v


class TransactionPayload(BaseModel):
    """Single financial transaction payload for real-time fraud scoring."""

    model_config = ConfigDict(extra="forbid")

    transaction_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional client-supplied idempotency/tracing identifier.",
    )
    Time: float = Field(..., ge=0.0, le=1e8, description="Elapsed seconds since reference epoch.")
    Amount: float = Field(..., ge=0.0, le=1e7, description="Transaction amount in currency units.")

    # PCA-anonymized features V1..V28; nullable so missing values are gracefully imputed
    V1: float | None = Field(default=None, ge=-1e4, le=1e4)
    V2: float | None = Field(default=None, ge=-1e4, le=1e4)
    V3: float | None = Field(default=None, ge=-1e4, le=1e4)
    V4: float | None = Field(default=None, ge=-1e4, le=1e4)
    V5: float | None = Field(default=None, ge=-1e4, le=1e4)
    V6: float | None = Field(default=None, ge=-1e4, le=1e4)
    V7: float | None = Field(default=None, ge=-1e4, le=1e4)
    V8: float | None = Field(default=None, ge=-1e4, le=1e4)
    V9: float | None = Field(default=None, ge=-1e4, le=1e4)
    V10: float | None = Field(default=None, ge=-1e4, le=1e4)
    V11: float | None = Field(default=None, ge=-1e4, le=1e4)
    V12: float | None = Field(default=None, ge=-1e4, le=1e4)
    V13: float | None = Field(default=None, ge=-1e4, le=1e4)
    V14: float | None = Field(default=None, ge=-1e4, le=1e4)
    V15: float | None = Field(default=None, ge=-1e4, le=1e4)
    V16: float | None = Field(default=None, ge=-1e4, le=1e4)
    V17: float | None = Field(default=None, ge=-1e4, le=1e4)
    V18: float | None = Field(default=None, ge=-1e4, le=1e4)
    V19: float | None = Field(default=None, ge=-1e4, le=1e4)
    V20: float | None = Field(default=None, ge=-1e4, le=1e4)
    V21: float | None = Field(default=None, ge=-1e4, le=1e4)
    V22: float | None = Field(default=None, ge=-1e4, le=1e4)
    V23: float | None = Field(default=None, ge=-1e4, le=1e4)
    V24: float | None = Field(default=None, ge=-1e4, le=1e4)
    V25: float | None = Field(default=None, ge=-1e4, le=1e4)
    V26: float | None = Field(default=None, ge=-1e4, le=1e4)
    V27: float | None = Field(default=None, ge=-1e4, le=1e4)
    V28: float | None = Field(default=None, ge=-1e4, le=1e4)

    @field_validator("*", mode="after")
    @classmethod
    def validate_finite(cls, v: object) -> object:
        if isinstance(v, float):
            return _check_finite_or_none(v)
        return v


class BatchPredictRequest(BaseModel):
    """Micro-batch scoring request (1 to 1,000 transactions per HTTP call)."""

    model_config = ConfigDict(extra="forbid")

    transactions: list[TransactionPayload] = Field(
        ..., min_length=1, max_length=1000, description="Non-empty list of transactions to score."
    )


class PredictionResponse(BaseModel):
    """Real-time fraud decision response."""

    transaction_id: str | None = None
    fraud_probability: float = Field(..., ge=0.0, le=1.0)
    is_fraud: bool
    risk_tier: Literal["LOW", "MEDIUM", "HIGH"]
    decision_threshold: float
    model_version: str
    scoring_engine: Literal["xgboost_primary", "heuristic_fallback"]
    missing_feature_count: int
    outlier_warning: bool
    latency_ms: float


class BatchPredictionResponse(BaseModel):
    """Batch scoring response with aggregate latency telemetry."""

    count: int
    flagged_fraud_count: int
    scoring_engine: Literal["xgboost_primary", "heuristic_fallback"]
    total_latency_ms: float
    predictions: list[PredictionResponse]


class HealthResponse(BaseModel):
    """Service liveness and readiness status."""

    status: Literal["healthy", "degraded"]
    model_loaded: bool
    model_version: str
    active_engine: Literal["xgboost_primary", "heuristic_fallback"]
    decision_threshold: float
    requests_served: int
    fallback_count: int
    uptime_seconds: float
