"""End-to-end training pipeline with baseline comparison, cost-sensitive XGBoost,
validation threshold optimization, and clean artifact serialization.

All preprocessing transformers, class weights, and reference statistics are fitted
strictly on the training partition. Decision thresholds are tuned strictly on the
validation partition. The temporal test partition is touched only once during final
evaluation.
"""

from __future__ import annotations

import argparse
import hashlib
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    COST_FN_USD,
    COST_FP_USD,
    DEFAULT_DATA_PATH,
    MODEL_FEATURES,
    MODEL_VERSION,
    RANDOM_SEED,
    RAW_FEATURES,
    TARGET_COL,
)
from src.data_pipeline import (
    audit_to_dict,
    build_preprocessor,
    compute_reference_stats,
    load_and_clean_data,
    save_json,
    temporal_train_val_test_split,
)
from src.heuristic import FraudHeuristicBaseline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("train")


def compute_business_cost(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    cost_fn: float = COST_FN_USD,
    cost_fp: float = COST_FP_USD,
) -> float:
    """Compute total expected business cost: C_FN * FN + C_FP * FP."""
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    return float(cost_fn * fn + cost_fp * fp)


def optimize_threshold_on_validation(
    y_val: np.ndarray,
    val_probs: np.ndarray,
    cost_fn: float = COST_FN_USD,
    cost_fp: float = COST_FP_USD,
) -> dict[str, Any]:
    """Sweep probability thresholds strictly on validation set to minimize business cost."""
    thresholds = np.linspace(0.01, 0.99, 197)
    best_cost = float("inf")
    best_thresh_cost = 0.50
    best_f1 = -1.0
    best_thresh_f1 = 0.50
    curve: list[dict[str, float]] = []

    for tau in thresholds:
        preds = (val_probs >= tau).astype(int)
        cost = compute_business_cost(y_val, preds, cost_fn=cost_fn, cost_fp=cost_fp)
        f1_fraud = float(f1_score(y_val, preds, zero_division=0))
        curve.append({"threshold": float(tau), "cost_usd": cost, "f1_fraud": f1_fraud})
        if cost < best_cost:
            best_cost = cost
            best_thresh_cost = float(tau)
        if f1_fraud > best_f1:
            best_f1 = f1_fraud
            best_thresh_f1 = float(tau)

    return {
        "optimal_threshold_cost": round(best_thresh_cost, 4),
        "val_min_cost_usd": round(best_cost, 2),
        "optimal_threshold_f1": round(best_thresh_f1, 4),
        "val_max_f1_fraud": round(best_f1, 4),
        "threshold_curve": curve,
    }


def _file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def train_pipeline(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
) -> dict[str, Any]:
    """Execute full leak-free training, baseline comparison, and artifact serialization."""
    artifacts_dir = Path(artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load, clean, and enforce strict temporal split + leakage audit
    df, raw_rows, duplicates_removed = load_and_clean_data(data_path)
    train_df, val_df, test_df, audit = temporal_train_val_test_split(
        df, raw_rows=raw_rows, duplicates_removed=duplicates_removed
    )
    logger.info(
        "Split complete | Train=%d (%d fraud) | Val=%d (%d fraud) | Test=%d (%d fraud)",
        audit.train_rows,
        audit.train_fraud_count,
        audit.val_rows,
        audit.val_fraud_count,
        audit.test_rows,
        audit.test_fraud_count,
    )

    X_train_raw = train_df[RAW_FEATURES]
    y_train = train_df[TARGET_COL].to_numpy(dtype=int)
    X_val_raw = val_df[RAW_FEATURES]
    y_val = val_df[TARGET_COL].to_numpy(dtype=int)

    # 2. Fit preprocessing pipeline STRICTLY on X_train
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_val = preprocessor.transform(X_val_raw)

    # 3. Compute class-imbalance weight strictly from y_train
    n_neg = int(np.sum(y_train == 0))
    n_pos = int(np.sum(y_train == 1))
    scale_pos_weight = float(n_neg / max(n_pos, 1))
    logger.info("Train class imbalance | neg=%d | pos=%d | scale_pos_weight=%.2f", n_neg, n_pos, scale_pos_weight)

    # 4. Baseline 1: Rule-based Heuristic
    heuristic = FraudHeuristicBaseline()
    val_probs_heur = heuristic.predict_proba(X_val_raw)
    heur_thresh_info = optimize_threshold_on_validation(y_val, val_probs_heur)
    heuristic.decision_threshold = heur_thresh_info["optimal_threshold_cost"]
    logger.info(
        "Heuristic Baseline | Val PR-AUC=%.4f | Opt Thresh=%.3f | Val Cost=$%.2f",
        average_precision_score(y_val, val_probs_heur),
        heuristic.decision_threshold,
        heur_thresh_info["val_min_cost_usd"],
    )

    # 5. Baseline 2: Class-Weighted Logistic Regression
    logreg = LogisticRegression(
        class_weight="balanced",
        C=0.5,
        max_iter=1000,
        random_state=RANDOM_SEED,
        solver="lbfgs",
    )
    logreg.fit(X_train, y_train)
    val_probs_lr = logreg.predict_proba(X_val)[:, 1]
    lr_thresh_info = optimize_threshold_on_validation(y_val, val_probs_lr)
    logger.info(
        "Logistic Regression Baseline | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Opt Thresh=%.3f | Val Cost=$%.2f",
        average_precision_score(y_val, val_probs_lr),
        roc_auc_score(y_val, val_probs_lr),
        lr_thresh_info["optimal_threshold_cost"],
        lr_thresh_info["val_min_cost_usd"],
    )

    # 6. Production Model: Cost-Sensitive XGBoost with Validation Early Stopping
    # Compare three principled imbalance weighting strategies strictly on validation PR-AUC:
    # (a) Full inverse prevalence (n_neg / n_pos)
    # (b) Damped square-root inverse prevalence
    # (c) Bayes-optimal business cost ratio (C_FN / C_FP = 15.0 per Elkan 2001)
    cost_ratio_weight = float(COST_FN_USD / COST_FP_USD)
    candidates = [
        {
            "name": "xgb_full_weight",
            "scale_pos_weight": scale_pos_weight,
            "max_depth": 4,
            "learning_rate": 0.05,
            "min_child_weight": 5,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 5.0,
            "reg_alpha": 1.0,
        },
        {
            "name": "xgb_damped_weight",
            "scale_pos_weight": float(np.sqrt(scale_pos_weight)),
            "max_depth": 5,
            "learning_rate": 0.05,
            "min_child_weight": 3,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.5,
        },
        {
            "name": "xgb_bayes_cost_weight",
            "scale_pos_weight": cost_ratio_weight,
            "max_depth": 4,
            "learning_rate": 0.03,
            "min_child_weight": 2,
            "subsample": 0.85,
            "colsample_bytree": 0.8,
            "reg_lambda": 2.0,
            "reg_alpha": 0.2,
        },
    ]

    best_xgb = None
    best_xgb_val_pr = -1.0
    best_xgb_cfg: dict[str, Any] = {}
    best_xgb_thresh: dict[str, Any] = {}
    candidate_results: list[dict[str, Any]] = []

    for cfg in candidates:
        model = XGBClassifier(
            n_estimators=600,
            max_depth=cfg["max_depth"],
            learning_rate=cfg["learning_rate"],
            min_child_weight=cfg["min_child_weight"],
            subsample=cfg["subsample"],
            colsample_bytree=cfg["colsample_bytree"],
            reg_lambda=cfg["reg_lambda"],
            reg_alpha=cfg["reg_alpha"],
            scale_pos_weight=cfg["scale_pos_weight"],
            eval_metric="aucpr",
            early_stopping_rounds=40,
            tree_method="hist",
            n_jobs=4,
            random_state=RANDOM_SEED,
        )
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        val_probs = model.predict_proba(X_val)[:, 1]
        val_pr = float(average_precision_score(y_val, val_probs))
        val_roc = float(roc_auc_score(y_val, val_probs))
        thresh_info = optimize_threshold_on_validation(y_val, val_probs)
        candidate_results.append(
            {
                "name": cfg["name"],
                "scale_pos_weight": round(cfg["scale_pos_weight"], 2),
                "best_iteration": int(model.best_iteration),
                "val_pr_auc": round(val_pr, 5),
                "val_roc_auc": round(val_roc, 5),
                "optimal_threshold_cost": thresh_info["optimal_threshold_cost"],
                "val_min_cost_usd": thresh_info["val_min_cost_usd"],
            }
        )
        logger.info(
            "Candidate %s | iter=%d | Val PR-AUC=%.4f | Val ROC-AUC=%.4f | Val Cost=$%.2f",
            cfg["name"],
            model.best_iteration,
            val_pr,
            val_roc,
            thresh_info["val_min_cost_usd"],
        )
        if val_pr > best_xgb_val_pr:
            best_xgb_val_pr = val_pr
            best_xgb = model
            best_xgb_cfg = cfg
            best_xgb_thresh = thresh_info

    assert best_xgb is not None

    # 7. Serialize clean decoupled artifacts
    preproc_path = artifacts_dir / "preprocessor.joblib"
    model_path = artifacts_dir / "model.joblib"
    logreg_path = artifacts_dir / "baseline_logreg.joblib"
    heuristic_path = artifacts_dir / "baseline_heuristic.joblib"

    joblib.dump(preprocessor, preproc_path, compress=3)
    joblib.dump(best_xgb, model_path, compress=3)
    joblib.dump(logreg, logreg_path, compress=3)
    joblib.dump(heuristic, heuristic_path, compress=3)

    # 8. Save training-only reference stats for drift monitoring (PSI / KS)
    ref_stats = compute_reference_stats(train_df)
    val_probs_best = best_xgb.predict_proba(X_val)[:, 1]
    # Store reference prediction score quantiles from train (computed on train predictions)
    train_probs = best_xgb.predict_proba(X_train)[:, 1]
    score_edges = np.unique(np.quantile(train_probs, np.linspace(0.0, 1.0, 11)))
    if len(score_edges) < 3:
        score_edges = np.linspace(0.0, 1.0, 11)
    score_edges[0] = -np.inf
    score_edges[-1] = np.inf
    score_counts, _ = np.histogram(train_probs, bins=score_edges)
    ref_stats["score_distribution"] = {
        "psi_bin_edges": [float(e) if np.isfinite(e) else None for e in score_edges],
        "psi_expected_props": (score_counts / max(len(train_probs), 1)).tolist(),
        "mean_score": float(np.mean(train_probs)),
    }
    save_json(ref_stats, artifacts_dir / "reference_stats.json")

    # 9. Save comprehensive model metadata & checksums
    metadata = {
        "model_name": "fraud-xgboost-cost-sensitive",
        "model_version": MODEL_VERSION,
        "trained_at_utc": datetime.now(timezone.utc).isoformat(),
        "raw_features": RAW_FEATURES,
        "model_features": MODEL_FEATURES,
        "selected_candidate": best_xgb_cfg["name"],
        "hyperparameters": {
            **best_xgb_cfg,
            "best_iteration": int(best_xgb.best_iteration),
        },
        "candidate_comparison": candidate_results,
        "class_imbalance": {
            "train_negatives": n_neg,
            "train_positives": n_pos,
            "raw_ratio_neg_to_pos": round(scale_pos_weight, 2),
        },
        "business_cost_matrix": {
            "cost_fn_usd": COST_FN_USD,
            "cost_fp_usd": COST_FP_USD,
        },
        "thresholds": {
            "xgboost_cost_optimal": best_xgb_thresh["optimal_threshold_cost"],
            "xgboost_f1_optimal": best_xgb_thresh["optimal_threshold_f1"],
            "logreg_cost_optimal": lr_thresh_info["optimal_threshold_cost"],
            "heuristic_cost_optimal": heur_thresh_info["optimal_threshold_cost"],
        },
        "validation_summary": {
            "xgboost_pr_auc": round(best_xgb_val_pr, 5),
            "xgboost_roc_auc": round(float(roc_auc_score(y_val, val_probs_best)), 5),
            "xgboost_min_cost_usd": best_xgb_thresh["val_min_cost_usd"],
            "logreg_pr_auc": round(float(average_precision_score(y_val, val_probs_lr)), 5),
            "logreg_min_cost_usd": lr_thresh_info["val_min_cost_usd"],
            "heuristic_pr_auc": round(float(average_precision_score(y_val, val_probs_heur)), 5),
            "heuristic_min_cost_usd": heur_thresh_info["val_min_cost_usd"],
        },
        "split_audit": audit_to_dict(audit),
        "artifact_checksums_sha256": {
            "preprocessor.joblib": _file_sha256(preproc_path),
            "model.joblib": _file_sha256(model_path),
            "baseline_logreg.joblib": _file_sha256(logreg_path),
        },
    }
    save_json(metadata, artifacts_dir / "model_metadata.json")
    save_json(
        {"val_threshold_curve": best_xgb_thresh["threshold_curve"]},
        artifacts_dir / "val_threshold_curve.json",
    )
    logger.info("Saved all serialized artifacts to %s", artifacts_dir)
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description="Train production fraud detection pipeline.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    args = parser.parse_args()
    train_pipeline(data_path=args.data, artifacts_dir=args.artifacts)


if __name__ == "__main__":
    main()
