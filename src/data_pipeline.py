"""Leak-free data ingestion, cleaning, temporal splitting, and feature pipeline.

Design guarantees:
1. Strict chronological ordering by `Time` with non-overlapping Train / Val / Test cutoffs.
2. Exact duplicate removal before splitting to prevent cross-split memorization leakage.
3. Stateless per-row feature engineering so online single-record inference matches batch
   training identically (zero train-serve skew).
4. Stateful transformers (SimpleImputer, RobustScaler) are fitted strictly on X_train.
5. Explicit automated leakage audit verifiable at runtime and in unit tests.
"""

from __future__ import annotations

import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from src.config import (
    DEFAULT_DATA_PATH,
    MODEL_FEATURES,
    PCA_FEATURES,
    RAW_FEATURES,
    TARGET_COL,
    TRAIN_FRAC,
    VAL_FRAC,
)

logger = logging.getLogger("data_pipeline")


class FraudFeatureEngineer(BaseEstimator, TransformerMixin):
    """Stateless per-record feature transformer for fraud detection.

    Transforms raw columns (Time, V1..V28, Amount) into MODEL_FEATURES without
    using any cross-row or global statistics, eliminating train-serve skew.
    """

    def __init__(self, output_features: list[str] | None = None) -> None:
        self.output_features = output_features or list(MODEL_FEATURES)

    def fit(self, X: pd.DataFrame, y: Any = None) -> "FraudFeatureEngineer":
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(X, pd.DataFrame):
            X = pd.DataFrame(X, columns=RAW_FEATURES)

        df = X.copy()
        # Coerce missing required raw columns to NaN so imputer handles them safely
        for col in RAW_FEATURES:
            if col not in df.columns:
                df[col] = np.nan

        amount = pd.to_numeric(df["Amount"], errors="coerce").clip(lower=0.0)
        time_sec = pd.to_numeric(df["Time"], errors="coerce")

        # Cyclical time-of-day encoding (modulo 86,400 seconds = 24 hours)
        hour_angle = 2.0 * np.pi * ((time_sec % 86400.0) / 86400.0)
        df["hour_sin"] = np.sin(hour_angle)
        df["hour_cos"] = np.cos(hour_angle)

        # Heavy-tailed monetary amount transforms
        df["log1p_amount"] = np.log1p(amount)
        df["is_zero_amount"] = (amount == 0.0).astype(float)
        df.loc[amount.isna(), "is_zero_amount"] = np.nan

        # Aggregate anomaly magnitude across PCA components (handles NaNs gracefully)
        pca_vals = df[PCA_FEATURES].apply(pd.to_numeric, errors="coerce").to_numpy(dtype=float)
        pca_filled = np.nan_to_num(pca_vals, nan=0.0)
        df["v_l2_norm"] = np.sqrt(np.sum(pca_filled ** 2, axis=1))
        df["v_max_abs"] = np.max(np.abs(pca_filled), axis=1)

        # Preserve exact column order
        return df[self.output_features].astype(float)


@dataclass
class SplitAuditReport:
    """Structured audit report proving leak-free temporal partitioning."""

    raw_rows: int
    duplicates_removed: int
    clean_rows: int
    train_rows: int
    val_rows: int
    test_rows: int
    train_fraud_count: int
    val_fraud_count: int
    test_fraud_count: int
    train_fraud_rate: float
    val_fraud_rate: float
    test_fraud_rate: float
    train_time_range: tuple[float, float]
    val_time_range: tuple[float, float]
    test_time_range: tuple[float, float]
    temporal_order_valid: bool
    cross_split_hash_overlap: int
    missing_values_total: int


def build_preprocessor() -> Pipeline:
    """Construct the leak-free sklearn preprocessing pipeline.

    RobustScaler is chosen over StandardScaler because financial transaction amounts
    and PCA anomaly scores exhibit heavy tails and extreme outliers.
    """
    return Pipeline(
        steps=[
            ("feature_engineer", FraudFeatureEngineer()),
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", RobustScaler()),
        ]
    )


def _row_hashes(df: pd.DataFrame) -> set[str]:
    """Compute row hashes of non-timestamp features to verify zero cross-split overlap."""
    dedup_cols = [*PCA_FEATURES, "Amount"]
    hashed = pd.util.hash_pandas_object(df[dedup_cols], index=False)
    return set(hashed.astype(str).tolist())


def load_and_clean_data(data_path: Path = DEFAULT_DATA_PATH) -> tuple[pd.DataFrame, int, int]:
    """Load dataset, enforce numeric types, remove exact duplicates, and sort by Time."""
    data_path = Path(data_path)
    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {data_path}. Run `python data/fetch_data.py` first."
        )

    if data_path.suffix == ".parquet":
        df = pd.read_parquet(data_path)
    else:
        df = pd.read_csv(data_path)

    expected_cols = set(RAW_FEATURES + [TARGET_COL])
    missing_cols = expected_cols - set(df.columns)
    if missing_cols:
        raise ValueError(f"Dataset missing required columns: {sorted(missing_cols)}")

    raw_rows = len(df)
    df = df[RAW_FEATURES + [TARGET_COL]].copy()
    for col in RAW_FEATURES:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df[TARGET_COL] = df[TARGET_COL].astype(int)

    # Enforce strict temporal ordering first, then drop exact feature duplicates keeping earliest
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)
    df = df.drop_duplicates(subset=[*PCA_FEATURES, "Amount"], keep="first").reset_index(drop=True)
    duplicates_removed = raw_rows - len(df)
    logger.info(
        "Loaded %d rows (%d exact duplicates removed) | clean=%d | frauds=%d (%.4f%%)",
        raw_rows,
        duplicates_removed,
        len(df),
        int(df[TARGET_COL].sum()),
        df[TARGET_COL].mean() * 100.0,
    )
    return df, raw_rows, duplicates_removed


def temporal_train_val_test_split(
    df: pd.DataFrame,
    raw_rows: int | None = None,
    duplicates_removed: int = 0,
    train_frac: float = TRAIN_FRAC,
    val_frac: float = VAL_FRAC,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, SplitAuditReport]:
    """Perform a strict chronological Train / Val / Test split with leakage audit."""
    n = len(df)
    train_end = int(n * train_frac)
    val_end = int(n * (train_frac + val_frac))

    train_df = df.iloc[:train_end].copy().reset_index(drop=True)
    val_df = df.iloc[train_end:val_end].copy().reset_index(drop=True)
    test_df = df.iloc[val_end:].copy().reset_index(drop=True)

    # Leakage check 1: strict non-decreasing temporal boundaries
    temporal_ok = (
        float(train_df["Time"].max()) <= float(val_df["Time"].min())
        and float(val_df["Time"].max()) <= float(test_df["Time"].min())
    )
    if not temporal_ok:
        raise RuntimeError("Leakage Audit FAILED: Temporal split boundaries overlap!")

    # Leakage check 2: zero identical feature rows across splits
    h_train = _row_hashes(train_df)
    h_val = _row_hashes(val_df)
    h_test = _row_hashes(test_df)
    overlap = len((h_train & h_val) | (h_train & h_test) | (h_val & h_test))

    audit = SplitAuditReport(
        raw_rows=raw_rows if raw_rows is not None else n,
        duplicates_removed=duplicates_removed,
        clean_rows=n,
        train_rows=len(train_df),
        val_rows=len(val_df),
        test_rows=len(test_df),
        train_fraud_count=int(train_df[TARGET_COL].sum()),
        val_fraud_count=int(val_df[TARGET_COL].sum()),
        test_fraud_count=int(test_df[TARGET_COL].sum()),
        train_fraud_rate=float(train_df[TARGET_COL].mean()),
        val_fraud_rate=float(val_df[TARGET_COL].mean()),
        test_fraud_rate=float(test_df[TARGET_COL].mean()),
        train_time_range=(float(train_df["Time"].min()), float(train_df["Time"].max())),
        val_time_range=(float(val_df["Time"].min()), float(val_df["Time"].max())),
        test_time_range=(float(test_df["Time"].min()), float(test_df["Time"].max())),
        temporal_order_valid=temporal_ok,
        cross_split_hash_overlap=overlap,
        missing_values_total=int(df[RAW_FEATURES].isna().sum().sum()),
    )
    return train_df, val_df, test_df, audit


def compute_reference_stats(train_df: pd.DataFrame, n_bins: int = 10) -> dict[str, Any]:
    """Compute training-only reference distributions for PSI/KS drift monitoring.

    Strictly computed on train_df only (zero validation/test leakage).
    """
    fe = FraudFeatureEngineer()
    X_eng = fe.transform(train_df[RAW_FEATURES])

    features_stats: dict[str, Any] = {}
    for col in MODEL_FEATURES:
        vals = X_eng[col].dropna().to_numpy(dtype=float)
        # Quantile-based bin edges for PSI
        quantiles = np.linspace(0.0, 1.0, n_bins + 1)
        edges = np.unique(np.quantile(vals, quantiles))
        if len(edges) < 3:
            edges = np.linspace(float(vals.min()), float(vals.max()) + 1e-6, 4)
        edges[0] = -np.inf
        edges[-1] = np.inf
        counts, _ = np.histogram(vals, bins=edges)
        proportions = (counts / max(len(vals), 1)).tolist()

        # Store a deterministic 2,000-sample reference subsample for two-sample KS tests
        rng = np.random.default_rng(42)
        sample_idx = rng.choice(len(vals), size=min(2000, len(vals)), replace=False)
        ref_sample = np.sort(vals[sample_idx]).tolist()

        features_stats[col] = {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals)),
            "median": float(np.median(vals)),
            "p01": float(np.quantile(vals, 0.01)),
            "p99": float(np.quantile(vals, 0.99)),
            "psi_bin_edges": [float(e) if np.isfinite(e) else None for e in edges],
            "psi_expected_props": proportions,
            "ks_reference_sample": ref_sample,
        }

    return {
        "n_reference_rows": int(len(train_df)),
        "fraud_prior": float(train_df[TARGET_COL].mean()),
        "features": features_stats,
    }


def save_json(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def audit_to_dict(audit: SplitAuditReport) -> dict[str, Any]:
    return asdict(audit)
