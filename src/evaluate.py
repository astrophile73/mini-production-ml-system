"""Comprehensive offline evaluation on the held-out temporal test set.

Computes PR-AUC, ROC-AUC, F1-macro, Fraud F1, Precision, Recall, Recall@Precision,
Confusion Matrices, and Business Cost Savings across all models, and generates
publication-quality 300-DPI figures for the technical report.
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ARTIFACTS_DIR,
    COST_FN_USD,
    COST_FP_USD,
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    MODEL_FEATURES,
    RAW_FEATURES,
    TARGET_COL,
)
from src.data_pipeline import load_and_clean_data, save_json, temporal_train_val_test_split
from src.train import compute_business_cost

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("evaluate")


def recall_at_precision(y_true: np.ndarray, probs: np.ndarray, min_precision: float) -> float:
    """Return maximum recall achievable while maintaining precision >= min_precision."""
    prec, rec, _ = precision_recall_curve(y_true, probs)
    mask = prec >= min_precision
    return float(np.max(rec[mask])) if np.any(mask) else 0.0


def evaluate_model_predictions(
    name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    threshold: float,
    no_model_cost: float,
) -> dict[str, Any]:
    """Compute complete classification and business-cost metrics for a model."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds).ravel()
    cost_usd = compute_business_cost(y_true, preds, cost_fn=COST_FN_USD, cost_fp=COST_FP_USD)
    cost_savings_pct = ((no_model_cost - cost_usd) / max(no_model_cost, 1.0)) * 100.0

    return {
        "model": name,
        "threshold": round(float(threshold), 4),
        "pr_auc": round(float(average_precision_score(y_true, probs)), 5),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 5),
        "f1_macro": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 5),
        "f1_fraud": round(float(f1_score(y_true, preds, zero_division=0)), 5),
        "precision_fraud": round(float(precision_score(y_true, preds, zero_division=0)), 5),
        "recall_fraud": round(float(recall_score(y_true, preds, zero_division=0)), 5),
        "recall_at_80_precision": round(recall_at_precision(y_true, probs, 0.80), 5),
        "recall_at_90_precision": round(recall_at_precision(y_true, probs, 0.90), 5),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
        "business_cost_usd": round(cost_usd, 2),
        "cost_savings_vs_nomodel_usd": round(no_model_cost - cost_usd, 2),
        "cost_savings_vs_nomodel_pct": round(cost_savings_pct, 2),
    }


def _plot_temporal_split(
    df: pd.DataFrame,
    train_end_time: float,
    val_end_time: float,
    out_path: Path,
) -> None:
    """Plot hourly transaction volume and fraud count across the 48-hour timeline."""
    tmp = df[["Time", TARGET_COL]].copy()
    tmp["hour"] = (tmp["Time"] / 3600.0).astype(int)
    hourly = tmp.groupby("hour").agg(
        tx_count=(TARGET_COL, "size"),
        fraud_count=(TARGET_COL, "sum"),
    )

    fig, ax1 = plt.subplots(figsize=(8.2, 3.4), dpi=300)
    ax1.bar(hourly.index, hourly["tx_count"], color="#CBD5E1", alpha=0.85, label="Total Transactions / hr")
    ax1.set_xlabel("Elapsed Time (Hours from Start of Capture)", fontsize=9.5, fontweight="bold")
    ax1.set_ylabel("Transactions per Hour", color="#334155", fontsize=9.5, fontweight="bold")
    ax1.tick_params(axis="y", labelcolor="#334155")

    ax2 = ax1.twinx()
    ax2.plot(
        hourly.index,
        hourly["fraud_count"],
        color="#DC2626",
        marker="o",
        markersize=3.5,
        linewidth=1.8,
        label="Fraudulent Transactions / hr",
    )
    ax2.set_ylabel("Fraudulent Transactions / hr", color="#DC2626", fontsize=9.5, fontweight="bold")
    ax2.tick_params(axis="y", labelcolor="#DC2626")

    t1 = train_end_time / 3600.0
    t2 = val_end_time / 3600.0
    ax1.axvline(t1, color="#1D4ED8", linestyle="--", linewidth=1.6)
    ax1.axvline(t2, color="#047857", linestyle="--", linewidth=1.6)

    ymax = ax1.get_ylim()[1]
    ax1.text(t1 * 0.5, ymax * 0.90, "TRAIN (70%)\nStrict Past", ha="center", fontsize=8.5, fontweight="bold", color="#1E3A8A")
    ax1.text((t1 + t2) * 0.5, ymax * 0.90, "VAL\n(15%)", ha="center", fontsize=8.5, fontweight="bold", color="#065F46")
    ax1.text((t2 + 48.0) * 0.5, ymax * 0.90, "TEST\n(15%)", ha="center", fontsize=8.5, fontweight="bold", color="#7C2D12")

    ax1.set_title("Strict Chronological Train / Validation / Test Partitioning (Zero Look-Ahead Bias)", fontsize=10.5, fontweight="bold", pad=10)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", fontsize=8, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_pr_curves(
    y_test: np.ndarray,
    model_probs: dict[str, np.ndarray],
    out_path: Path,
) -> None:
    """Plot Precision-Recall curves for all models with iso-F1 contours."""
    fig, ax = plt.subplots(figsize=(6.8, 4.2), dpi=300)

    # Iso-F1 reference curves
    f_scores = [0.2, 0.4, 0.6, 0.8]
    x_grid = np.linspace(0.01, 1.0, 200)
    for f_val in f_scores:
        y_iso = (f_val * x_grid) / (2 * x_grid - f_val)
        mask = (y_iso >= 0) & (y_iso <= 1) & (2 * x_grid > f_val)
        ax.plot(x_grid[mask], y_iso[mask], color="#94A3B8", linestyle=":", linewidth=0.9, alpha=0.7)
        if np.any(mask):
            ax.annotate(f"F1={f_val:.1f}", xy=(0.91, y_iso[mask][-1] + 0.015), fontsize=7.5, color="#64748B")

    palette = {
        "Cost-Sensitive XGBoost": ("#1D4ED8", "-", 2.3),
        "Class-Weighted Logistic Regression": ("#D97706", "--", 1.8),
        "Rule-Based Heuristic Baseline": ("#64748B", "-.", 1.6),
    }
    for label, probs in model_probs.items():
        prec, rec, _ = precision_recall_curve(y_test, probs)
        ap = average_precision_score(y_test, probs)
        color, ls, lw = palette.get(label, ("#0F172A", "-", 1.8))
        ax.plot(rec, prec, label=f"{label} (PR-AUC = {ap:.4f})", color=color, linestyle=ls, linewidth=lw)

    base_rate = float(np.mean(y_test))
    ax.axhline(base_rate, color="#DC2626", linestyle=":", linewidth=1.2, label=f"No-Skill Prevalence ({base_rate:.4f})")

    ax.set_xlim(0.0, 1.02)
    ax.set_ylim(0.0, 1.04)
    ax.set_xlabel("Recall (Fraud Detection Rate)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Precision (Positive Predictive Value)", fontsize=9.5, fontweight="bold")
    ax.set_title("Held-Out Temporal Test Set: Precision-Recall Curve Comparison", fontsize=10.5, fontweight="bold")
    ax.legend(loc="lower left", fontsize=8.2, frameon=True, facecolor="white", framealpha=0.92)
    ax.grid(True, linestyle=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_cost_threshold(
    val_curve: list[dict[str, float]],
    y_test: np.ndarray,
    test_probs_xgb: np.ndarray,
    chosen_threshold: float,
    out_path: Path,
) -> None:
    """Plot Business Cost vs. Decision Threshold for Validation and Test sets."""
    taus = np.array([pt["threshold"] for pt in val_curve])
    val_costs = np.array([pt["cost_usd"] for pt in val_curve])
    test_costs = np.array(
        [compute_business_cost(y_test, (test_probs_xgb >= t).astype(int)) for t in taus]
    )

    fig, ax = plt.subplots(figsize=(6.8, 3.8), dpi=300)
    ax.plot(taus, val_costs, label="Validation Set Cost ($)", color="#1D4ED8", linewidth=2.0)
    ax.plot(taus, test_costs, label="Held-Out Test Set Cost ($)", color="#047857", linewidth=2.0, linestyle="--")
    ax.axvline(
        chosen_threshold,
        color="#DC2626",
        linestyle=":",
        linewidth=1.8,
        label=f"Selected Val-Optimal Threshold (τ = {chosen_threshold:.3f})",
    )
    ax.set_xlabel("Decision Probability Threshold (τ)", fontsize=9.5, fontweight="bold")
    ax.set_ylabel("Expected Business Cost (USD)", fontsize=9.5, fontweight="bold")
    ax.set_ylim(0, 14000)
    ax.set_title(
        f"Business-Cost Threshold Tuning (C_FN = USD {COST_FN_USD:.0f}, C_FP = USD {COST_FP_USD:.0f})",
        fontsize=10.5,
        fontweight="bold",
    )
    ax.legend(loc="upper right", fontsize=8.3, frameon=True)
    ax.grid(True, linestyle=":", alpha=0.45)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def _plot_confusion_and_importance(
    cm: dict[str, int],
    model: Any,
    out_path: Path,
) -> None:
    """Side-by-side Test Confusion Matrix and Top-12 XGBoost Feature Importances."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.8), dpi=300, gridspec_kw={"width_ratios": [1, 1.35]})

    mat = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    im = ax1.imshow(np.log1p(mat), cmap="Blues")
    labels = [
        [f"TN\n{cm['tn']:,}", f"FP\n{cm['fp']:,}\n(${cm['fp'] * COST_FP_USD:,.0f})"],
        [f"FN\n{cm['fn']:,}\n(${cm['fn'] * COST_FN_USD:,.0f})", f"TP\n{cm['tp']:,}"],
    ]
    for i in range(2):
        for j in range(2):
            val = mat[i, j]
            text_color = "white" if np.log1p(val) > np.log1p(mat.max()) * 0.55 else "#0F172A"
            ax1.text(j, i, labels[i][j], ha="center", va="center", color=text_color, fontsize=9, fontweight="bold")

    ax1.set_xticks([0, 1])
    ax1.set_yticks([0, 1])
    ax1.set_xticklabels(["Pred Legit (0)", "Pred Fraud (1)"], fontsize=8.5, fontweight="bold")
    ax1.set_yticklabels(["Actual Legit (0)", "Actual Fraud (1)"], fontsize=8.5, fontweight="bold")
    ax1.set_title("Test Confusion Matrix (XGBoost)", fontsize=10, fontweight="bold")

    # Feature importances (gain)
    importances = model.feature_importances_
    order = np.argsort(importances)[-12:]
    top_feats = [MODEL_FEATURES[i] for i in order]
    top_vals = importances[order]
    ax2.barh(top_feats, top_vals, color="#2563EB", alpha=0.88)
    ax2.set_xlabel("XGBoost Normalized Feature Importance (Gain)", fontsize=9, fontweight="bold")
    ax2.set_title("Top-12 Predictive Features (Zero-Skew Schema)", fontsize=10, fontweight="bold")
    ax2.grid(axis="x", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_evaluation(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run final evaluation on the untouched temporal test set and export charts."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    with (artifacts_dir / "model_metadata.json").open("r", encoding="utf-8") as f:
        metadata = json.load(f)
    with (artifacts_dir / "val_threshold_curve.json").open("r", encoding="utf-8") as f:
        val_curve = json.load(f)["val_threshold_curve"]

    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    xgb_model = joblib.load(artifacts_dir / "model.joblib")
    logreg_model = joblib.load(artifacts_dir / "baseline_logreg.joblib")
    heuristic_model = joblib.load(artifacts_dir / "baseline_heuristic.joblib")

    df, raw_rows, duplicates_removed = load_and_clean_data(data_path)
    train_df, val_df, test_df, audit = temporal_train_val_test_split(
        df, raw_rows=raw_rows, duplicates_removed=duplicates_removed
    )

    X_test_raw = test_df[RAW_FEATURES]
    y_test = test_df[TARGET_COL].to_numpy(dtype=int)
    X_test = preprocessor.transform(X_test_raw)

    # No-model baseline (predict 0 for all transactions -> every fraud is a FN)
    no_model_cost = compute_business_cost(y_test, np.zeros_like(y_test))

    probs_heur = heuristic_model.predict_proba(X_test_raw)
    probs_lr = logreg_model.predict_proba(X_test)[:, 1]
    probs_xgb = xgb_model.predict_proba(X_test)[:, 1]

    thresholds = metadata["thresholds"]
    results = [
        evaluate_model_predictions(
            "Rule-Based Heuristic Baseline",
            y_test,
            probs_heur,
            thresholds["heuristic_cost_optimal"],
            no_model_cost,
        ),
        evaluate_model_predictions(
            "Class-Weighted Logistic Regression",
            y_test,
            probs_lr,
            thresholds["logreg_cost_optimal"],
            no_model_cost,
        ),
        evaluate_model_predictions(
            "Cost-Sensitive XGBoost",
            y_test,
            probs_xgb,
            thresholds["xgboost_cost_optimal"],
            no_model_cost,
        ),
    ]

    for r in results:
        logger.info(
            "TEST | %-35s | PR-AUC=%.4f | ROC-AUC=%.4f | F1-Macro=%.4f | Fraud-F1=%.4f | Cost=$%.2f (Savings=%.1f%%)",
            r["model"],
            r["pr_auc"],
            r["roc_auc"],
            r["f1_macro"],
            r["f1_fraud"],
            r["business_cost_usd"],
            r["cost_savings_vs_nomodel_pct"],
        )

    # Generate publication-quality figures
    _plot_temporal_split(
        df,
        audit.train_time_range[1],
        audit.val_time_range[1],
        figures_dir / "fig1_temporal_split.png",
    )
    _plot_pr_curves(
        y_test,
        {
            "Cost-Sensitive XGBoost": probs_xgb,
            "Class-Weighted Logistic Regression": probs_lr,
            "Rule-Based Heuristic Baseline": probs_heur,
        },
        figures_dir / "fig2_pr_curves.png",
    )
    _plot_cost_threshold(
        val_curve,
        y_test,
        probs_xgb,
        thresholds["xgboost_cost_optimal"],
        figures_dir / "fig3_cost_threshold.png",
    )
    _plot_confusion_and_importance(
        results[2]["confusion_matrix"],
        xgb_model,
        figures_dir / "fig4_confusion_and_importance.png",
    )

    eval_payload = {
        "test_rows": int(len(y_test)),
        "test_frauds": int(np.sum(y_test)),
        "test_fraud_rate": round(float(np.mean(y_test)), 6),
        "no_model_business_cost_usd": round(no_model_cost, 2),
        "models": results,
    }
    save_json(eval_payload, artifacts_dir / "evaluation_results.json")
    logger.info("Saved evaluation results and 4 figures to %s", figures_dir)
    return eval_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate trained models on temporal test set.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    run_evaluation(data_path=args.data, artifacts_dir=args.artifacts, figures_dir=args.figures)


if __name__ == "__main__":
    main()
