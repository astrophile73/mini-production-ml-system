"""Central configuration for the Mini Production Fraud Detection ML System."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
REPORTS_DIR = PROJECT_ROOT / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

DEFAULT_DATA_PATH = DATA_DIR / "creditcard.csv"

# Raw input schema (ULB Credit Card Fraud dataset)
PCA_FEATURES = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = ["Time", *PCA_FEATURES, "Amount"]
TARGET_COL = "Class"

# Stateless engineered features derived strictly per-record (zero train-serve skew)
ENGINEERED_FEATURES = [
    "log1p_amount",
    "is_zero_amount",
    "hour_sin",
    "hour_cos",
    "v_l2_norm",
    "v_max_abs",
]
MODEL_FEATURES = [*PCA_FEATURES, "Amount", *ENGINEERED_FEATURES]

# Strict chronological split proportions (70% train / 15% val / 15% test)
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15

# Explicit business cost matrix (USD per transaction)
# False Negative: missed fraudulent transaction (avg fraud loss ~$122 + ~$28 chargeback/ops cost)
# False Positive: legitimate transaction blocked/challenged (customer friction + SMS/analyst triage)
COST_FN_USD = 150.0
COST_FP_USD = 10.0

# Random seed for deterministic reproducibility
RANDOM_SEED = 42

# Model version identifier
MODEL_VERSION = "1.0.0"

# Operational SLO & Monitoring Thresholds
LATENCY_P95_SLO_MS = 25.0
LATENCY_P99_SLO_MS = 50.0
PSI_WARNING_THRESHOLD = 0.10
PSI_CRITICAL_THRESHOLD = 0.25
KS_ALPHA = 0.01
