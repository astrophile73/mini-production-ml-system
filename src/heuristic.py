"""Interpretable rule-based fraud heuristic.

Serves a dual role in the production ML system:
1. Phase 2 interpretable baseline (zero-ML ground truth utility).
2. Phase 4 graceful degradation fallback when the primary ML model is unavailable
   or raises a runtime exception during online serving.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


class FraudHeuristicBaseline:
    """Domain-informed anomaly rule over key fraud-correlated PCA components.

    Fraudulent transactions in the ULB dataset exhibit strong negative shifts in
    V14, V17, V12, and V10 and positive shifts in V4 and V11. This heuristic computes
    a deterministic sigmoid risk score from these threshold violations with zero
    fitted parameters (or train-derived thresholds).
    """

    def __init__(
        self,
        v14_thresh: float = -4.0,
        v17_thresh: float = -3.5,
        v12_thresh: float = -4.0,
        v10_thresh: float = -3.5,
        v4_thresh: float = 3.5,
        decision_threshold: float = 0.50,
    ) -> None:
        self.v14_thresh = v14_thresh
        self.v17_thresh = v17_thresh
        self.v12_thresh = v12_thresh
        self.v10_thresh = v10_thresh
        self.v4_thresh = v4_thresh
        self.decision_threshold = decision_threshold

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        """Return deterministic risk scores in [0, 1] for each transaction row."""
        v14 = pd.to_numeric(df.get("V14", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        v17 = pd.to_numeric(df.get("V17", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        v12 = pd.to_numeric(df.get("V12", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        v10 = pd.to_numeric(df.get("V10", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)
        v4 = pd.to_numeric(df.get("V4", 0.0), errors="coerce").fillna(0.0).to_numpy(dtype=float)

        # Continuous excess beyond anomaly thresholds
        score_raw = (
            0.9 * np.maximum(0.0, self.v14_thresh - v14)
            + 0.7 * np.maximum(0.0, self.v17_thresh - v17)
            + 0.6 * np.maximum(0.0, self.v12_thresh - v12)
            + 0.5 * np.maximum(0.0, self.v10_thresh - v10)
            + 0.4 * np.maximum(0.0, v4 - self.v4_thresh)
        )
        # Map raw excess into (0, 1) via shifted logistic curve (0 excess -> ~0.018)
        probs = 1.0 / (1.0 + np.exp(-(score_raw - 4.0)))
        return probs

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return (self.predict_proba(df) >= self.decision_threshold).astype(int)
