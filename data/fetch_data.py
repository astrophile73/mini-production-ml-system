"""Fetch and cache the ULB European Credit Card Fraud dataset from OpenML.

Dataset: Credit Card Fraud Detection (Dal Pozzolo et al., ULB Machine Learning Group)
OpenML ID: 1597 ("creditcard")
Records: 284,807 transactions over 48 hours (172,792 seconds)
Features: Time, V1..V28 (PCA anonymized components), Amount
Target: Class (0 = legitimate, 1 = fraudulent; ~0.1727% positive rate)
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_openml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("fetch_data")

DEFAULT_OUTPUT = Path(__file__).resolve().parent / "creditcard.parquet"
OPENML_DATA_ID = 1597


def fetch_creditcard_dataset(output_path: Path = DEFAULT_OUTPUT, force: bool = False) -> Path:
    """Download the ULB credit card fraud dataset from OpenML and save to Parquet/CSV."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists() and not force:
        logger.info("Dataset already cached at %s", output_path)
        return output_path

    logger.info("Fetching ULB Credit Card Fraud dataset from OpenML (data_id=%d)...", OPENML_DATA_ID)
    cache_dir = output_path.parent / ".openml_cache"
    bunch = fetch_openml(
        data_id=OPENML_DATA_ID,
        as_frame=True,
        parser="auto",
        data_home=str(cache_dir),
    )
    df: pd.DataFrame = bunch.frame.copy()

    # Standardize target column name and dtype
    target_col = "Class" if "Class" in df.columns else df.columns[-1]
    df = df.rename(columns={target_col: "Class"})
    df["Class"] = df["Class"].astype(str).str.strip("'\"").astype(int)

    # Ensure numeric columns are float64
    feature_cols = [c for c in df.columns if c != "Class"]
    for col in feature_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    # OpenML data_id=1597 preserves the original chronological row order across the 48-hour
    # capture (172,792s) while omitting the raw Time column. Reconstruct monotonic Time if absent.
    if "Time" not in df.columns:
        logger.info("`Time` column not present in OpenML export; reconstructing monotonic 48h sequence timestamp.")
        df.insert(0, "Time", np.linspace(0.0, 172792.0, len(df)))

    # Sort strictly by transaction timestamp to preserve temporal ordering
    df = df.sort_values("Time", kind="mergesort").reset_index(drop=True)

    if output_path.suffix == ".parquet":
        try:
            df.to_parquet(output_path, index=False)
        except ImportError:
            csv_fallback = output_path.with_suffix(".csv")
            logger.warning("pyarrow/fastparquet not installed; saving to %s instead.", csv_fallback)
            df.to_csv(csv_fallback, index=False)
            return csv_fallback
    else:
        df.to_csv(output_path, index=False)

    fraud_count = int(df["Class"].sum())
    fraud_rate = df["Class"].mean() * 100.0
    logger.info(
        "Saved dataset to %s | rows=%d | cols=%d | frauds=%d (%.4f%%)",
        output_path,
        len(df),
        df.shape[1],
        fraud_count,
        fraud_rate,
    )
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download ULB Credit Card Fraud dataset from OpenML.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(__file__).resolve().parent / "creditcard.csv",
        help="Destination file path (.csv or .parquet).",
    )
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    args = parser.parse_args()
    fetch_creditcard_dataset(output_path=args.output, force=args.force)


if __name__ == "__main__":
    main()
