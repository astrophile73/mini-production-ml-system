"""Empirical latency and throughput profiler for the Fraud Detection REST API.

Measures:
1. Single-request HTTP latency percentiles (p50, p95, p99, mean, max) over N=300
   warm sequential requests against the FastAPI ASGI app.
2. Micro-batch throughput (records/sec) across batch sizes (1, 10, 50, 100, 500).
3. Multi-threaded concurrent load test (workers=8, total=200 requests) for p95/p99
   tail latency under concurrency.
4. Generates a 300-DPI latency distribution & throughput scaling plot for the report.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import logging
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from fastapi.testclient import TestClient

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from serving.app import create_app
from src.config import (
    ARTIFACTS_DIR,
    DEFAULT_DATA_PATH,
    FIGURES_DIR,
    LATENCY_P95_SLO_MS,
    LATENCY_P99_SLO_MS,
    RAW_FEATURES,
)
from src.data_pipeline import load_and_clean_data, save_json, temporal_train_val_test_split

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger("benchmark")


def _row_to_payload(row: pd.Series, tx_id: str) -> dict[str, Any]:
    payload = {col: float(row[col]) for col in RAW_FEATURES}
    payload["transaction_id"] = tx_id
    return payload


def _percentiles(latencies_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(latencies_ms, dtype=float)
    return {
        "n": int(len(arr)),
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "p99_ms": round(float(np.percentile(arr, 99)), 3),
        "max_ms": round(float(np.max(arr)), 3),
        "rps": round(float(len(arr) / max(np.sum(arr) / 1000.0, 1e-6)), 2),
    }


def _plot_benchmark(
    seq_latencies: list[float],
    batch_results: list[dict[str, Any]],
    out_path: Path,
) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6), dpi=300)

    # Panel 1: Single-request latency histogram with p50/p95/p99 markers
    arr = np.asarray(seq_latencies)
    p50, p95, p99 = np.percentile(arr, [50, 95, 99])
    ax1.hist(arr, bins=30, color="#3B82F6", alpha=0.78, edgecolor="white")
    ax1.axvline(p50, color="#047857", linestyle="--", linewidth=1.6, label=f"p50 = {p50:.2f} ms")
    ax1.axvline(p95, color="#D97706", linestyle="--", linewidth=1.6, label=f"p95 = {p95:.2f} ms")
    ax1.axvline(p99, color="#DC2626", linestyle="-", linewidth=1.6, label=f"p99 = {p99:.2f} ms")
    ax1.set_xlabel("End-to-End Request Latency (ms)", fontsize=9, fontweight="bold")
    ax1.set_ylabel("Request Count", fontsize=9, fontweight="bold")
    ax1.set_title("Single-Transaction API Latency (N=300)", fontsize=10, fontweight="bold")
    ax1.legend(fontsize=8, frameon=True)
    ax1.grid(axis="y", linestyle=":", alpha=0.45)

    # Panel 2: Batch throughput scaling
    sizes = [str(b["batch_size"]) for b in batch_results]
    throughputs = [b["throughput_records_per_sec"] for b in batch_results]
    bars = ax2.bar(sizes, throughputs, color="#1D4ED8", alpha=0.85, width=0.55)
    for bar, val in zip(bars, throughputs):
        ax2.text(
            bar.get_x() + bar.get_width() / 2.0,
            val * 1.02,
            f"{val:,.0f}",
            ha="center",
            va="bottom",
            fontsize=8,
            fontweight="bold",
        )
    ax2.set_xlabel("Micro-Batch Size (Transactions / Request)", fontsize=9, fontweight="bold")
    ax2.set_ylabel("Throughput (Records / Second)", fontsize=9, fontweight="bold")
    ax2.set_title("Vectorized Micro-Batch Throughput Scaling", fontsize=10, fontweight="bold")
    ax2.set_ylim(0, max(throughputs) * 1.18)
    ax2.grid(axis="y", linestyle=":", alpha=0.45)

    fig.tight_layout()
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def run_benchmark(
    data_path: Path = DEFAULT_DATA_PATH,
    artifacts_dir: Path = ARTIFACTS_DIR,
    figures_dir: Path = FIGURES_DIR,
    n_sequential: int = 300,
    n_concurrent: int = 200,
    workers: int = 8,
) -> dict[str, Any]:
    """Execute empirical latency & throughput profiling against the FastAPI app."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    df, raw_rows, dups = load_and_clean_data(data_path)
    _, _, test_df, _ = temporal_train_val_test_split(df, raw_rows=raw_rows, duplicates_removed=dups)

    sample_rows = test_df.iloc[: max(n_sequential, 500)].reset_index(drop=True)
    payloads = [_row_to_payload(sample_rows.iloc[i], f"bench-{i}") for i in range(len(sample_rows))]

    app = create_app(artifacts_dir=artifacts_dir)
    with TestClient(app) as client:
        # Warmup (20 requests to initialize caches/JIT paths)
        for i in range(20):
            resp = client.post("/predict", json=payloads[i])
            assert resp.status_code == 200

        # 1. Sequential single-request latency benchmark
        seq_latencies: list[float] = []
        for i in range(n_sequential):
            t0 = time.perf_counter()
            resp = client.post("/predict", json=payloads[i % len(payloads)])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            assert resp.status_code == 200
            seq_latencies.append(elapsed_ms)

        seq_stats = _percentiles(seq_latencies)
        logger.info(
            "Sequential /predict (N=%d) | p50=%.2f ms | p95=%.2f ms | p99=%.2f ms | RPS=%.1f",
            n_sequential,
            seq_stats["p50_ms"],
            seq_stats["p95_ms"],
            seq_stats["p99_ms"],
            seq_stats["rps"],
        )

        # 2. Micro-batch throughput scaling
        batch_results: list[dict[str, Any]] = []
        for bsize in (1, 10, 50, 100, 500):
            batch_payload = {"transactions": payloads[:bsize]}
            reps = 15 if bsize <= 100 else 8
            times_ms: list[float] = []
            for _ in range(reps):
                t0 = time.perf_counter()
                resp = client.post("/predict/batch", json=batch_payload)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                assert resp.status_code == 200
                times_ms.append(elapsed_ms)
            mean_ms = float(np.mean(times_ms))
            p95_ms = float(np.percentile(times_ms, 95))
            throughput = (bsize / mean_ms) * 1000.0
            batch_results.append(
                {
                    "batch_size": bsize,
                    "repetitions": reps,
                    "mean_latency_ms": round(mean_ms, 3),
                    "p95_latency_ms": round(p95_ms, 3),
                    "throughput_records_per_sec": round(throughput, 1),
                }
            )
            logger.info(
                "Batch size=%3d | mean=%.2f ms | p95=%.2f ms | throughput=%.1f rec/s",
                bsize,
                mean_ms,
                p95_ms,
                throughput,
            )

        # 3. Concurrent load test (async ASGI transport simulating parallel API clients)
        import asyncio
        import httpx

        async def _run_concurrent() -> tuple[list[float], float]:
            sem = asyncio.Semaphore(workers)
            transport = httpx.ASGITransport(app=app)

            async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as aclient:
                async def _one(idx: int) -> float:
                    async with sem:
                        t0 = time.perf_counter()
                        r = await aclient.post("/predict", json=payloads[idx % len(payloads)])
                        elapsed = (time.perf_counter() - t0) * 1000.0
                        assert r.status_code == 200
                        return elapsed

                t_start = time.perf_counter()
                lats = await asyncio.gather(*(_one(i) for i in range(n_concurrent)))
                return list(lats), time.perf_counter() - t_start

        conc_latencies, wall_sec = asyncio.run(_run_concurrent())
        conc_stats = _percentiles(conc_latencies)
        conc_stats["workers"] = workers
        conc_stats["wall_throughput_rps"] = round(n_concurrent / max(wall_sec, 1e-6), 2)
        logger.info(
            "Concurrent /predict (concurrency=%d, N=%d) | p50=%.2f ms | p95=%.2f ms | p99=%.2f ms | wall RPS=%.1f",
            workers,
            n_concurrent,
            conc_stats["p50_ms"],
            conc_stats["p95_ms"],
            conc_stats["p99_ms"],
            conc_stats["wall_throughput_rps"],
        )

    _plot_benchmark(seq_latencies, batch_results, figures_dir / "fig5_latency_throughput.png")

    report = {
        "slo_targets_ms": {"p95_slo_ms": LATENCY_P95_SLO_MS, "p99_slo_ms": LATENCY_P99_SLO_MS},
        "slo_passed": bool(
            seq_stats["p95_ms"] <= LATENCY_P95_SLO_MS and seq_stats["p99_ms"] <= LATENCY_P99_SLO_MS
        ),
        "sequential_single_predict": seq_stats,
        "concurrent_single_predict": conc_stats,
        "micro_batch_scaling": batch_results,
    }
    save_json(report, artifacts_dir / "benchmark_results.json")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile latency and throughput of Fraud API.")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts", type=Path, default=ARTIFACTS_DIR)
    parser.add_argument("--figures", type=Path, default=FIGURES_DIR)
    args = parser.parse_args()
    run_benchmark(data_path=args.data, artifacts_dir=args.artifacts, figures_dir=args.figures)


if __name__ == "__main__":
    main()
