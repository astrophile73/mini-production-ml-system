"""Operational feature & prediction drift monitoring using PSI and KS tests.

Compares incoming production data (e.g., held-out temporal test partition or simulated
drifted traffic) against strictly train-derived reference statistics saved in
`artifacts/reference_stats.json`.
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
from scipy.stats import ks_2samp

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    KS_ALPHA,
    MODEL_FEATURES,
    PSI_CRITICAL_THRESHOLD,
    PSI_WARNING_THRESHOLD,
    RAW_FEATURES,
)
from src.data_pipeline import (
    FraudFeatureEngineer,
    load_and_clean_data,
    save_json,
    temporal_train_val_test_split,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("monitoring")


def calculate_psi(
    expected_props: list[float],
    bin_edges: list[float | None],
    actual_values: np.ndarray,
    eps: float = 1e-6,
) -> float:
    """Compute Population Stability Index (PSI) between reference and actual arrays."""
    edges = [
        -np.inf if (i == 0 and e is None) else (np.inf if e is None else float(e))
        for i, e in enumerate(bin_edges)
    ]
    counts, _ = np.histogram(actual_values, bins=edges)
    actual_props = counts / max(len(actual_values), 1)
    exp = np.clip(np.asarray(expected_props, dtype=float), eps, None)
    act = np.clip(actual_props, eps, None)
    return float(np.sum((act - exp) * np.log(act / exp)))


def evaluate_drift(
    current_df: pd.DataFrame,
    ref_stats: dict[str, Any],
    preprocessor: Any,
    model: Any,
    label: str = "production_window",
) -> dict[str, Any]:
    """Compute per-feature PSI, two-sample KS p-values, and score PSI."""
    fe = FraudFeatureEngineer()
    X_eng = fe.transform(current_df[RAW_FEATURES])

    feature_reports: list[dict[str, Any]] = []
    warn_features: list[str] = []
    crit_features: list[str] = []

    for col in MODEL_FEATURES:
        f_ref = ref_stats["features"][col]
        actual = X_eng[col].dropna().to_numpy(dtype=float)
        psi_val = calculate_psi(
            f_ref["psi_expected_props"], f_ref["psi_bin_edges"], actual
        )
        ks_stat, ks_pval = ks_2samp(
            np.asarray(f_ref["ks_reference_sample"], dtype=float), actual
        )
        status = "OK"
        if psi_val >= PSI_CRITICAL_THRESHOLD:
            status = "CRITICAL"
            crit_features.append(col)
        elif psi_val >= PSI_WARNING_THRESHOLD:
            status = "WARNING"
            warn_features.append(col)

        feature_reports.append(
            {
                "feature": col,
                "psi": round(psi_val, 5),
                "ks_stat": round(float(ks_stat), 5),
                "ks_pvalue": round(float(ks_pval), 6),
                "ks_drifted": bool(ks_pval < KS_ALPHA and ks_stat > 0.05),
                "status": status,
            }
        )

    # Prediction score drift (PSI on predicted probabilities)
    X_proc = preprocessor.transform(current_df[RAW_FEATURES])
    probs = model.predict_proba(X_proc)[:, 1]
    score_ref = ref_stats["score_distribution"]
    score_psi = calculate_psi(
        score_ref["psi_expected_props"], score_ref["psi_bin_edges"], probs
    )

    feature_reports.sort(key=lambda r: r["psi"], reverse=True)
    overall_status = (
        "CRITICAL_RETRAIN"
        if crit_features or score_psi >= PSI_CRITICAL_THRESHOLD
        else ("WARNING_INVESTIGATE" if warn_features or score_psi >= PSI_WARNING_THRESHOLD else "HEALTHY")
    )

    return {
        "window_label": label,
        "n_records": int(len(current_df)),
        "overall_status": overall_status,
        "score_psi": round(score_psi, 5),
        "mean_predicted_prob": round(float(np.mean(probs)), 6),
        "critical_feature_count": len(crit_features),
        "warning_feature_count": len(warn_features),
        "top_drifted_features": feature_reports[:10],
        "all_features": feature_reports,
    }


def _plot_drift_comparison(
    natural_report: dict[str, Any],
    shifted_report: dict[str, Any],
    out_path: Path,
) -> None:
    """Plot top-10 feature PSI comparing Natural Test Window vs. Simulated Drift."""
    nat_map = {r["feature"]: r["psi"] for r in natural_report["all_features"]}
    shf_map = {r["feature"]: r["psi"] for r in shifted_report["all_features"]}

    top_feats = [r["feature"] for r in shifted_report["top_drifted_features"][:10]]
    nat_vals = [nat_map[f] for f in top_feats]
    shf_vals = [shf_map[f] for f in top_feats]

    x = np.arange(len(top_feats))
    width = 0.38

    fig, ax = plt.subplots(figsize=(8.6, 3.7), dpi=300)
    ax.bar(x - width / 2, nat_vals, width, label="Natural Temporal Test Window", color="#2563EB", alpha=0.88)
    ax.bar(x + width / 2, shf_vals, width, label="Simulated Covariate Drift Scenario", color="#DC2626", alpha=0.85)
    ax.axhline(PSI_WARNING_THRESHOLD, color="#D97706", linestyle="--", linewidth=1.3, label=f"Warning Threshold (PSI={PSI_WARNING_THRESHOLD})")
    ax.axhline(PSI_CRITICAL_THRESHOLD, color="#991B1B", linestyle=":", linewidth=1.5, label=f"Critical Retrain Trigger (PSI={PSI_CRITICAL_THRESHOLD})")

    ax.set_xticks(x)
    ax.set_xticklabels(top_feats, rotation=30, ha="right", fontsize=8.5, fontweight="bold")
    ax.set_ylabel("Population Stability Index (PSI)", fontsize=9, fontweight="bold")
    ax.set_title("Operational Feature Drift Monitoring: Natural Test vs. Simulated Shift", fontsize=10.5, fontweight="bold")
    ax.legend(fontsize=8, frameon=True, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_monitoring_report(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
) -> dict[str, Any]:
    """Run drift checks on both the natural temporal test split and a simulated shift."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    with (artifacts_dir / "reference_stats.json").open("r", encoding="utf-8") as f:
        ref_stats = json.load(f)
    preprocessor = joblib.load(artifacts_dir / "preprocessor.joblib")
    model = joblib.load(artifacts_dir / "model.joblib")

    df, raw_rows, dups = load_and_clean_data(data_path)
    _, _, test_df, _ = temporal_train_val_test_split(df, raw_rows=raw_rows, duplicates_removed=dups)

    # 1. Natural temporal test window
    natural = evaluate_drift(test_df, ref_stats, preprocessor, model, label="temporal_test_window")

    # 2. Simulated covariate shift (e.g., holiday spending surge + PCA distribution drift)
    drifted_df = test_df.copy()
    drifted_df["Amount"] = drifted_df["Amount"] * 2.4 + 35.0
    drifted_df["V14"] = drifted_df["V14"] - 0.85
    drifted_df["V17"] = drifted_df["V17"] - 0.65
    drifted_df["V4"] = drifted_df["V4"] + 0.70
    shifted = evaluate_drift(drifted_df, ref_stats, preprocessor, model, label="simulated_covariate_drift")

    _plot_drift_comparison(natural, shifted, figures_dir / "fig6_drift_monitoring.png")

    logger.info(
        "Natural Test Drift | status=%s | score_psi=%.4f | crit=%d | warn=%d",
        natural["overall_status"],
        natural["score_psi"],
        natural["critical_feature_count"],
        natural["warning_feature_count"],
    )
    logger.info(
        "Simulated Shift Drift | status=%s | score_psi=%.4f | crit=%d | warn=%d",
        shifted["overall_status"],
        shifted["score_psi"],
        shifted["critical_feature_count"],
        shifted["warning_feature_count"],
    )

    summary = {
        "thresholds": {
            "psi_warning": PSI_WARNING_THRESHOLD,
            "psi_critical": PSI_CRITICAL_THRESHOLD,
            "ks_alpha": KS_ALPHA,
        },
        "natural_temporal_test": natural,
        "simulated_covariate_drift": shifted,
    }
    save_json(summary, artifacts_dir / "drift_report.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PSI/KS drift monitoring report.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    run_monitoring_report(data_path=args.data, artifacts_dir=args.artifacts, figures_dir=args.figures)


if __name__ == "__main__":
    main()
