"""Comprehensive automated unit & integration tests for schema validation,
inference integrity, edge-case robustness, leakage safeguards, and fallback logic.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from serving.app import create_app
from src.config import ARTIFACTS_DIR, RAW_FEATURES
from src.data_pipeline import FraudFeatureEngineer, temporal_train_val_test_split


def _valid_transaction(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "transaction_id": "tx-test-001",
        "Time": 50000.0,
        "Amount": 84.50,
    }
    for i in range(1, 29):
        base[f"V{i}"] = 0.05 * ((i % 5) - 2)
    base.update(overrides)
    return base


@pytest.fixture(scope="module")
def api_client() -> TestClient:
    app = create_app(artifacts_dir=ARTIFACTS_DIR)
    with TestClient(app) as client:
        yield client


def test_health_endpoint_healthy(api_client: TestClient) -> None:
    resp = api_client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "healthy"
    assert body["model_loaded"] is True
    assert body["active_engine"] == "xgboost_primary"


def test_single_prediction_contract(api_client: TestClient) -> None:
    resp = api_client.post("/predict", json=_valid_transaction())
    assert resp.status_code == 200
    body = resp.json()
    assert body["transaction_id"] == "tx-test-001"
    assert 0.0 <= body["fraud_probability"] <= 1.0
    assert isinstance(body["is_fraud"], bool)
    assert body["risk_tier"] in {"LOW", "MEDIUM", "HIGH"}
    assert body["scoring_engine"] == "xgboost_primary"
    assert body["missing_feature_count"] == 0


def test_high_risk_fraud_pattern_scored_higher(api_client: TestClient) -> None:
    legit_resp = api_client.post("/predict", json=_valid_transaction(transaction_id="tx-legit"))
    fraud_like = _valid_transaction(
        transaction_id="tx-fraud-like",
        V14=-11.5,
        V17=-9.8,
        V12=-8.5,
        V10=-7.2,
        V4=5.8,
        Amount=210.0,
    )
    fraud_resp = api_client.post("/predict", json=fraud_like)
    assert legit_resp.status_code == 200
    assert fraud_resp.status_code == 200
    assert fraud_resp.json()["fraud_probability"] > legit_resp.json()["fraud_probability"]


def test_missing_pca_values_imputed_gracefully(api_client: TestClient) -> None:
    payload = _valid_transaction(transaction_id="tx-missing", V1=None, V14=None, V28=None)
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["missing_feature_count"] == 3
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_extreme_outlier_flagged_and_scored(api_client: TestClient) -> None:
    payload = _valid_transaction(transaction_id="tx-outlier", Amount=250000.0, V14=-250.0)
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["outlier_warning"] is True
    assert 0.0 <= body["fraud_probability"] <= 1.0


def test_malformed_negative_amount_rejected_422(api_client: TestClient) -> None:
    payload = _valid_transaction(Amount=-45.0)
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "SCHEMA_VALIDATION_ERROR"


def test_extra_unknown_field_rejected_422(api_client: TestClient) -> None:
    payload = _valid_transaction(unexpected_column=123)
    resp = api_client.post("/predict", json=payload)
    assert resp.status_code == 422
    assert resp.json()["error_code"] == "SCHEMA_VALIDATION_ERROR"


def test_batch_prediction_endpoint(api_client: TestClient) -> None:
    req = {
        "transactions": [
            _valid_transaction(transaction_id="b-1", Amount=12.0),
            _valid_transaction(transaction_id="b-2", Amount=120.0, V14=-10.0, V17=-8.0),
        ]
    }
    resp = api_client.post("/predict/batch", json=req)
    assert resp.status_code == 200
    body = resp.json()
    assert body["count"] == 2
    assert len(body["predictions"]) == 2
    assert body["predictions"][0]["transaction_id"] == "b-1"
    assert body["predictions"][1]["transaction_id"] == "b-2"


def test_graceful_heuristic_fallback_when_artifacts_missing(tmp_path: Path) -> None:
    degraded_app = create_app(artifacts_dir=tmp_path / "nonexistent_artifacts")
    with TestClient(degraded_app) as degraded_client:
        health = degraded_client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["active_engine"] == "heuristic_fallback"

        resp = degraded_client.post("/predict", json=_valid_transaction(V14=-9.0, V17=-7.0))
        assert resp.status_code == 200
        body = resp.json()
        assert body["scoring_engine"] == "heuristic_fallback"
        assert 0.0 <= body["fraud_probability"] <= 1.0


def test_temporal_split_leakage_audit() -> None:
    n = 100
    rng = np.random.default_rng(7)
    data = {col: rng.normal(size=n) for col in RAW_FEATURES}
    data["Time"] = np.arange(n, dtype=float) * 10.0
    data["Amount"] = np.abs(rng.normal(50.0, 20.0, size=n))
    data["Class"] = np.zeros(n, dtype=int)
    data["Class"][[10, 40, 75, 92]] = 1
    df = pd.DataFrame(data)

    train_df, val_df, test_df, audit = temporal_train_val_test_split(df)
    assert audit.temporal_order_valid is True
    assert audit.cross_split_hash_overlap == 0
    assert train_df["Time"].max() < val_df["Time"].min()
    assert val_df["Time"].max() < test_df["Time"].min()

    # Stateless feature engineering consistency check (single row == batch row)
    fe = FraudFeatureEngineer()
    batch_out = fe.transform(df[RAW_FEATURES].iloc[:5])
    single_out = fe.transform(df[RAW_FEATURES].iloc[[2]])
    np.testing.assert_allclose(batch_out.iloc[2].to_numpy(), single_out.iloc[0].to_numpy())
