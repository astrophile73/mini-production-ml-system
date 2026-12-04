"""Decoupled production inference engine with automatic heuristic fallback.

Separates artifact loading, feature validation, outlier flagging, primary XGBoost
scoring, and graceful fallback into a clean, testable service class.
"""

from __future__ import annotations

import json
import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.config import ARTIFACTS_DIR, RAW_FEATURES
from src.heuristic import FraudHeuristicBaseline

logger = logging.getLogger("inference_engine")


class FraudInferenceEngine:
    """Thread-safe decoupled model loader and scorer with graceful degradation."""

    def __init__(self, artifacts_dir: Path = ARTIFACTS_DIR) -> None:
        self.artifacts_dir = Path(artifacts_dir)
        self.preprocessor: Any = None
        self.model: Any = None
        self.fallback_model = FraudHeuristicBaseline()
        self.metadata: dict[str, Any] = {}
        self.reference_stats: dict[str, Any] = {}
        self.model_loaded: bool = False
        self.model_version: str = "unknown"
        self.threshold: float = 0.50
        self.started_at: float = time.perf_counter()
        self.requests_served: int = 0
        self.fallback_count: int = 0

    def load(self) -> None:
        """Load serialized preprocessor, primary XGBoost model, and metadata."""
        try:
            preproc_path = self.artifacts_dir / "preprocessor.joblib"
            model_path = self.artifacts_dir / "model.joblib"
            meta_path = self.artifacts_dir / "model_metadata.json"
            ref_path = self.artifacts_dir / "reference_stats.json"

            self.preprocessor = joblib.load(preproc_path)
            self.model = joblib.load(model_path)
            # Pin single-threaded inference for low-latency online single-record scoring
            # (avoids OpenMP thread-pool synchronization overhead per HTTP request)
            if hasattr(self.model, "set_params"):
                try:
                    self.model.set_params(n_jobs=1)
                except Exception:
                    pass

            if meta_path.exists():
                with meta_path.open("r", encoding="utf-8") as f:
                    self.metadata = json.load(f)
                self.model_version = str(self.metadata.get("model_version", "1.0.0"))
                self.threshold = float(
                    self.metadata.get("thresholds", {}).get("xgboost_cost_optimal", 0.50)
                )
                heur_thresh = float(
                    self.metadata.get("thresholds", {}).get("heuristic_cost_optimal", 0.50)
                )
                self.fallback_model.decision_threshold = heur_thresh

            if ref_path.exists():
                with ref_path.open("r", encoding="utf-8") as f:
                    self.reference_stats = json.load(f)

            self.model_loaded = True
            logger.info(
                "Loaded production artifacts | version=%s | threshold=%.4f",
                self.model_version,
                self.threshold,
            )
        except Exception as exc:
            self.model_loaded = False
            logger.error(
                "Failed to load primary ML artifacts (%s). Service running in DEGRADED heuristic fallback mode.",
                exc,
            )

    def _detect_outliers(self, df: pd.DataFrame) -> list[bool]:
        """Flag records whose key features fall far outside train [p01, p99] bounds."""
        feats = self.reference_stats.get("features", {})
        if not feats:
            return [False] * len(df)

        flags = np.zeros(len(df), dtype=bool)
        # Check Amount and top fraud-relevant PCA axes
        for col in ("Amount", "V14", "V17", "V12", "V10", "V4"):
            if col in feats and col in df.columns:
                p01 = feats[col]["p01"]
                p99 = feats[col]["p99"]
                span = max(abs(p99 - p01), 1.0)
                vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
                extreme = np.isfinite(vals) & ((vals < p01 - 5.0 * span) | (vals > p99 + 5.0 * span))
                flags |= extreme
        return flags.tolist()

    @staticmethod
    def _risk_tier(prob: float, threshold: float) -> str:
        if prob >= threshold:
            return "HIGH"
        if prob >= threshold * 0.4:
            return "MEDIUM"
        return "LOW"

    def score_records(
        self,
        records: list[dict[str, Any]],
        force_fallback: bool = False,
    ) -> tuple[list[dict[str, Any]], str, float]:
        """Score a batch of raw transaction dicts with automatic fallback on failure."""
        t0 = time.perf_counter()
        tx_ids = [rec.get("transaction_id") for rec in records]
        raw_rows = [{col: rec.get(col, np.nan) for col in RAW_FEATURES} for rec in records]
        df = pd.DataFrame(raw_rows, columns=RAW_FEATURES)
        missing_counts = df[RAW_FEATURES].isna().sum(axis=1).astype(int).tolist()
        outlier_flags = self._detect_outliers(df)

        engine_used = "xgboost_primary"
        active_threshold = self.threshold

        if force_fallback or not self.model_loaded or self.preprocessor is None or self.model is None:
            probs = self.fallback_model.predict_proba(df)
            engine_used = "heuristic_fallback"
            active_threshold = self.fallback_model.decision_threshold
            self.fallback_count += len(records)
        else:
            try:
                X_transformed = self.preprocessor.transform(df)
                probs = self.model.predict_proba(X_transformed)[:, 1]
            except Exception as exc:
                logger.warning("Primary XGBoost scoring failed (%s); falling back to heuristic.", exc)
                probs = self.fallback_model.predict_proba(df)
                engine_used = "heuristic_fallback"
                active_threshold = self.fallback_model.decision_threshold
                self.fallback_count += len(records)

        total_ms = (time.perf_counter() - t0) * 1000.0
        per_record_ms = total_ms / max(len(records), 1)
        self.requests_served += len(records)

        results: list[dict[str, Any]] = []
        for i, prob in enumerate(probs):
            p = float(np.clip(prob, 0.0, 1.0))
            results.append(
                {
                    "transaction_id": tx_ids[i],
                    "fraud_probability": round(p, 6),
                    "is_fraud": bool(p >= active_threshold),
                    "risk_tier": self._risk_tier(p, active_threshold),
                    "decision_threshold": round(float(active_threshold), 4),
                    "model_version": self.model_version if engine_used == "xgboost_primary" else "heuristic-1.0",
                    "scoring_engine": engine_used,
                    "missing_feature_count": int(missing_counts[i]),
                    "outlier_warning": bool(outlier_flags[i]),
                    "latency_ms": round(per_record_ms, 3),
                }
            )
        return results, engine_used, round(total_ms, 3)

    def health_status(self) -> dict[str, Any]:
        return {
            "status": "healthy" if self.model_loaded else "degraded",
            "model_loaded": self.model_loaded,
            "model_version": self.model_version,
            "active_engine": "xgboost_primary" if self.model_loaded else "heuristic_fallback",
            "decision_threshold": round(float(self.threshold), 4),
            "requests_served": self.requests_served,
            "fallback_count": self.fallback_count,
            "uptime_seconds": round(time.perf_counter() - self.started_at, 2),
        }
