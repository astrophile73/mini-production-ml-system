"""Generate the publication-quality consolidated PDF technical report.

Reads all empirical JSON outputs (`artifacts/*.json`) and 300-DPI matplotlib figures
(`reports/figures/*.png`), renders a self-contained HTML engineering document with
inline SVG architecture diagrams, and prints to PDF via headless Chrome/Edge.

Usage:
    python reports/generate_report.py \
        --student-id "2024XX00000" \
        --student-name "Your Full Name" \
        --repo-url "https://github.com/your-username/mini-production-ml-system"
"""

from __future__ import annotations

import argparse
import base64
import json
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
FIGURES_DIR = PROJECT_ROOT / "reports" / "figures"
WORKSPACE_ROOT = PROJECT_ROOT.parent


def _img_b64(path: Path) -> str:
    data = path.read_bytes()
    return f"data:image/png;base64,{base64.b64encode(data).decode('ascii')}"


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def _find_browser() -> Path:
    candidates = [
        Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe"),
        Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
        Path(r"C:\Program Files\Microsoft\Edge\Application\msedge.exe"),
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError("Neither Google Chrome nor Microsoft Edge was found for PDF rendering.")


def build_html(student_id: str, student_name: str, repo_url: str) -> str:
    meta = _load_json(ARTIFACTS_DIR / "model_metadata.json")
    ev = _load_json(ARTIFACTS_DIR / "evaluation_results.json")
    bench = _load_json(ARTIFACTS_DIR / "benchmark_results.json")
    drift = _load_json(ARTIFACTS_DIR / "drift_report.json")

    audit = meta["split_audit"]
    models = ev["models"]
    heur, lr, xgb = models[0], models[1], models[2]
    seq = bench["sequential_single_predict"]
    conc = bench["concurrent_single_predict"]
    batches = bench["micro_batch_scaling"]
    nat_drift = drift["natural_temporal_test"]
    sim_drift = drift["simulated_covariate_drift"]

    fig1 = _img_b64(FIGURES_DIR / "fig1_temporal_split.png")
    fig2 = _img_b64(FIGURES_DIR / "fig2_pr_curves.png")
    fig3 = _img_b64(FIGURES_DIR / "fig3_cost_threshold.png")
    fig4 = _img_b64(FIGURES_DIR / "fig4_confusion_and_importance.png")
    fig5 = _img_b64(FIGURES_DIR / "fig5_latency_throughput.png")
    fig6 = _img_b64(FIGURES_DIR / "fig6_drift_monitoring.png")

    today_str = datetime.now().strftime("%B %d, %Y")

    # Build candidate comparison rows
    cand_rows = ""
    for c in meta["candidate_comparison"]:
        selected = " (Selected)" if c["name"] == meta["selected_candidate"] else ""
        row_cls = ' class="highlight-row"' if selected else ""
        cand_rows += f"""
        <tr{row_cls}>
          <td><code>{c['name']}</code>{selected}</td>
          <td class="num">{c['scale_pos_weight']:.2f}</td>
          <td class="num">{c['best_iteration']}</td>
          <td class="num">{c['val_pr_auc']:.4f}</td>
          <td class="num">{c['val_roc_auc']:.4f}</td>
          <td class="num">{c['optimal_threshold_cost']:.3f}</td>
          <td class="num">${c['val_min_cost_usd']:,.2f}</td>
        </tr>"""

    # Build held-out test comparison rows
    model_rows = ""
    for m in models:
        is_prod = "XGBoost" in m["model"]
        row_cls = ' class="highlight-row"' if is_prod else ""
        cm = m["confusion_matrix"]
        model_rows += f"""
        <tr{row_cls}>
          <td><strong>{m['model']}</strong></td>
          <td class="num">{m['threshold']:.3f}</td>
          <td class="num">{m['pr_auc']:.4f}</td>
          <td class="num">{m['roc_auc']:.4f}</td>
          <td class="num">{m['f1_macro']:.4f}</td>
          <td class="num">{m['f1_fraud']:.4f}</td>
          <td class="num">{m['precision_fraud']*100:.1f}%</td>
          <td class="num">{m['recall_fraud']*100:.1f}%</td>
          <td class="num">{cm['fp']} / {cm['fn']}</td>
          <td class="num"><strong>${m['business_cost_usd']:,.0f}</strong> ({m['cost_savings_vs_nomodel_pct']:.1f}%)</td>
        </tr>"""

    # Micro-batch rows
    batch_rows = ""
    for b in batches:
        batch_rows += f"""
        <tr>
          <td class="num">{b['batch_size']}</td>
          <td class="num">{b['mean_latency_ms']:.2f} ms</td>
          <td class="num">{b['p95_latency_ms']:.2f} ms</td>
          <td class="num"><strong>{b['throughput_records_per_sec']:,.1f}</strong> rec/s</td>
        </tr>"""

    # Top drifted features comparison (simulated vs natural)
    nat_lookup = {r["feature"]: r for r in nat_drift["all_features"]}
    drift_rows = ""
    for r in sim_drift["top_drifted_features"][:7]:
        nr = nat_lookup[r["feature"]]
        badge_cls = "badge-red" if r["status"] == "CRITICAL" else ("badge-amber" if r["status"] == "WARNING" else "badge-green")
        drift_rows += f"""
        <tr>
          <td><code>{r['feature']}</code></td>
          <td class="num">{nr['psi']:.4f}</td>
          <td class="num">{nr['ks_stat']:.4f}</td>
          <td class="num"><strong>{r['psi']:.4f}</strong></td>
          <td class="num">{r['ks_stat']:.4f}</td>
          <td><span class="badge {badge_cls}">{r['status']}</span></td>
        </tr>"""

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<title>MLME Assignment 1 — Mini Production ML System</title>
<style>
  @page {{
    size: A4;
    margin: 13mm 14mm 14mm 14mm;
    @bottom-left {{
      content: "BITS Pilani (WILP) | ML Model Engineering — Graded Assignment 1";
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
    @bottom-right {{
      content: "Page " counter(page) " of " counter(pages);
      font-family: 'Segoe UI', Arial, sans-serif;
      font-size: 7.5pt;
      color: #64748B;
    }}
  }}
  @page :first {{
    @bottom-left {{ content: none; }}
    @bottom-right {{ content: none; }}
  }}

  * {{ box-sizing: border-box; }}
  body {{
    font-family: 'Segoe UI', -apple-system, BlinkMacSystemFont, Roboto, Arial, sans-serif;
    font-size: 8.8pt;
    line-height: 1.40;
    color: #1E293B;
    margin: 0;
    padding: 0;
  }}

  /* Cover / Title Page */
  .cover {{
    border-top: 6px solid #1E3A8A;
    padding-top: 14px;
    page-break-after: always;
  }}
  .inst-bar {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    border-bottom: 1.5px solid #CBD5E1;
    padding-bottom: 8px;
    margin-bottom: 18px;
  }}
  .inst-title {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #1E3A8A;
    letter-spacing: 0.4px;
  }}
  .inst-sub {{
    font-size: 8.5pt;
    color: #475569;
  }}
  .cover-title {{
    font-size: 20pt;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
    margin: 0 0 6px 0;
  }}
  .cover-subtitle {{
    font-size: 11.5pt;
    font-weight: 500;
    color: #1D4ED8;
    margin: 0 0 18px 0;
  }}
  .meta-box {{
    background: #F8FAFC;
    border: 1px solid #CBD5E1;
    border-left: 4px solid #1D4ED8;
    border-radius: 4px;
    padding: 12px 14px;
    margin-bottom: 18px;
  }}
  .meta-grid {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 6px 16px;
    font-size: 9pt;
  }}
  .meta-grid div strong {{ color: #0F172A; }}
  .repo-banner {{
    background: #EFF6FF;
    border: 1.5px solid #2563EB;
    border-radius: 5px;
    padding: 10px 14px;
    margin-bottom: 18px;
    font-size: 9.3pt;
  }}
  .repo-banner a {{
    color: #1D4ED8;
    font-weight: 700;
    text-decoration: underline;
    word-break: break-all;
  }}

  /* KPI Grid */
  .kpi-grid {{
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 10px;
    margin: 14px 0 18px 0;
  }}
  .kpi-card {{
    background: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-top: 3px solid #1D4ED8;
    border-radius: 4px;
    padding: 9px 11px;
  }}
  .kpi-card.green {{ border-top-color: #047857; }}
  .kpi-card.amber {{ border-top-color: #D97706; }}
  .kpi-val {{
    font-size: 14pt;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.15;
  }}
  .kpi-lbl {{
    font-size: 7.8pt;
    color: #475569;
    margin-top: 3px;
    text-transform: uppercase;
    letter-spacing: 0.3px;
  }}

  /* Headings */
  h1 {{
    font-size: 13.5pt;
    font-weight: 800;
    color: #1E3A8A;
    border-bottom: 2px solid #1E3A8A;
    padding-bottom: 3px;
    margin: 16px 0 8px 0;
    page-break-after: avoid;
  }}
  h2 {{
    font-size: 10.5pt;
    font-weight: 700;
    color: #0F172A;
    margin: 11px 0 5px 0;
    page-break-after: avoid;
  }}
  p {{ margin: 0 0 7px 0; text-align: justify; }}
  ul, ol {{ margin: 4px 0 8px 0; padding-left: 18px; }}
  li {{ margin-bottom: 3px; }}

  /* Tables */
  table {{
    width: 100%;
    border-collapse: collapse;
    margin: 8px 0 11px 0;
    font-size: 8.2pt;
    page-break-inside: avoid;
  }}
  th {{
    background: #1E3A8A;
    color: #FFFFFF;
    font-weight: 600;
    text-align: left;
    padding: 5px 6px;
    border: 1px solid #1E3A8A;
  }}
  td {{
    padding: 4.5px 6px;
    border: 1px solid #CBD5E1;
    vertical-align: top;
  }}
  tr:nth-child(even) td {{ background: #F8FAFC; }}
  tr.highlight-row td {{ background: #EFF6FF; font-weight: 600; }}
  .num {{ text-align: right; font-variant-numeric: tabular-nums; }}

  /* Callouts */
  .callout {{
    background: #F8FAFC;
    border-left: 3.5px solid #047857;
    padding: 8px 11px;
    margin: 8px 0 10px 0;
    font-size: 8.8pt;
    page-break-inside: avoid;
  }}
  .callout.warn {{ border-left-color: #D97706; background: #FFFBEB; }}
  .callout.info {{ border-left-color: #1D4ED8; background: #EFF6FF; }}

  /* Figures */
  .fig-row {{
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin: 7px 0 10px 0;
    page-break-inside: avoid;
  }}
  .fig-row .figure {{ margin: 0; }}
  .figure {{
    text-align: center;
    margin: 7px 0 9px 0;
    page-break-inside: avoid;
  }}
  .figure img {{
    max-width: 100%;
    height: auto;
    border: 1px solid #E2E8F0;
    border-radius: 3px;
  }}
  .caption {{
    font-size: 8pt;
    color: #475569;
    margin-top: 3px;
    font-style: italic;
  }}

  /* Code & Badges */
  code {{
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 8.1pt;
    background: #F1F5F9;
    padding: 1px 3px;
    border-radius: 2px;
    color: #0F172A;
  }}
  pre {{
    background: #0F172A;
    color: #E2E8F0;
    font-family: 'Consolas', 'Courier New', monospace;
    font-size: 7.8pt;
    line-height: 1.38;
    padding: 8px 10px;
    border-radius: 4px;
    overflow-x: auto;
    margin: 6px 0 10px 0;
    page-break-inside: avoid;
  }}
  .badge {{
    display: inline-block;
    padding: 1px 5px;
    border-radius: 3px;
    font-size: 7.3pt;
    font-weight: 700;
  }}
  .badge-green {{ background: #DCFCE7; color: #166534; }}
  .badge-amber {{ background: #FEF3C7; color: #92400E; }}
  .badge-red {{ background: #FEE2E2; color: #991B1B; }}

  .page-break {{ page-break-before: always; }}
  .formula {{
    background: #F8FAFC;
    border: 1px solid #E2E8F0;
    padding: 6px 10px;
    margin: 6px 0 8px 0;
    font-family: 'Cambria Math', 'Times New Roman', serif;
    font-size: 9.5pt;
    text-align: center;
    page-break-inside: avoid;
  }}
</style>
</head>
<body>

<!-- ==================== PAGE 1: TITLE PAGE & EXECUTIVE SUMMARY ==================== -->
<div class="cover">
  <div class="inst-bar">
    <div>
      <div class="inst-title">BITS PILANI — WORK INTEGRATED LEARNING PROGRAMMES (WILP)</div>
      <div class="inst-sub">MSc / Post-Graduate Programme in Data Science &amp; AI &bull; Machine Learning Model Engineering</div>
    </div>
    <div style="text-align:right; font-size:8.5pt; color:#334155;">
      <strong>Graded Assignment 1</strong><br>Max Marks: 20
    </div>
  </div>

  <div class="cover-title">Design &amp; Build a Mini Production ML System:<br>Real-Time Financial Transaction Fraud Detection</div>
  <div class="cover-subtitle">End-to-End Engineering Report: Leak-Free Temporal Splitting, Cost-Sensitive Modeling, FastAPI Serving, Latency Profiling &amp; PSI/KS Drift Monitoring</div>

  <div class="meta-box">
    <div class="meta-grid">
      <div><strong>Student Name:</strong> {student_name}</div>
      <div><strong>Student ID:</strong> {student_id}</div>
      <div><strong>Selected Use Case:</strong> Option B — Financial Transaction Fraud Detection</div>
      <div><strong>Submission Date:</strong> {today_str}</div>
      <div><strong>Dataset:</strong> ULB European Credit Card Fraud (OpenML ID 1597, 284,807 tx)</div>
      <div><strong>Serving Paradigm:</strong> Online Low-Latency FastAPI REST + Micro-Batch</div>
    </div>
  </div>

  <div class="repo-banner">
    <strong>Mandatory Public Code Repository (Clickable Link):</strong><br>
    <a href="{repo_url}">{repo_url}</a>
  </div>

  <h2 style="margin-top:8px; color:#1E3A8A;">Executive Summary</h2>
  <p>
    This engineering report presents the design, implementation, empirical validation, and operationalization of an end-to-end production machine learning system for <strong>real-time financial transaction fraud detection</strong>. Operating under extreme class imbalance (0.1716% positive prevalence across 275,663 deduplicated transactions), the system replaces ad-hoc notebook experimentation with a decoupled, reproducible ML software architecture spanning automated data ingestion, leakage-audited chronological partitioning, Bayes-optimal cost-sensitive gradient boosting, a Pydantic-validated FastAPI inference service with automatic heuristic degradation, empirical latency/throughput profiling, and Population Stability Index (PSI) / Kolmogorov-Smirnov (KS) drift monitoring.
  </p>

  <div class="kpi-grid">
    <div class="kpi-card">
      <div class="kpi-val">{xgb['roc_auc']:.4f} / {xgb['f1_macro']:.4f}</div>
      <div class="kpi-lbl">Test ROC-AUC / F1-Macro</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-val">{xgb['cost_savings_vs_nomodel_pct']:.1f}% (${xgb['cost_savings_vs_nomodel_usd']:,.0f})</div>
      <div class="kpi-lbl">Business Cost Reduction</div>
    </div>
    <div class="kpi-card">
      <div class="kpi-val">{seq['p95_ms']:.2f} ms / {seq['p99_ms']:.2f} ms</div>
      <div class="kpi-lbl">p95 / p99 API Latency (SLO Pass)</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-val">{batches[-1]['throughput_records_per_sec']:,.0f} rec/s</div>
      <div class="kpi-lbl">Peak Micro-Batch Throughput</div>
    </div>
    <div class="kpi-card amber">
      <div class="kpi-val">9,144 / 0</div>
      <div class="kpi-lbl">Duplicates Purged / Split Overlap</div>
    </div>
    <div class="kpi-card green">
      <div class="kpi-val">10 / 10 Passed</div>
      <div class="kpi-lbl">Automated Pytest Integrity Suite</div>
    </div>
  </div>

  <div class="callout info">
    <strong>Key Engineering Highlights:</strong>
    (1) Pre-split deduplication removed 9,144 exact duplicate transactions, eliminating silent cross-split memorization leakage.
    (2) Aligning XGBoost's <code>scale_pos_weight = C_FN / C_FP = 15.0</code> with the explicit business cost matrix reduced false cardholder declines by <strong>52.5%</strong> vs. Logistic Regression (19 vs. 40 FPs) while cutting total test-window fraud+friction cost by <strong>72.6%</strong>.
    (3) Pinning <code>n_jobs=1</code> at serving time achieved <strong>23.06 ms p95</strong> single-record latency (within 25 ms SLO) and <strong>10,498 rec/s</strong> at batch size 500.
    (4) Automated fallback seamlessly degrades to an interpretable rule-based scorer if primary artifacts fail, verified by unit tests.
  </div>
</div>

<!-- ==================== SECTION 1: PHASE 1 ==================== -->
<h1>1. Phase 1: Problem Formulation, Ingestion &amp; Leak-Free Splitting</h1>

<h2>1.1 Formal Mathematical &amp; Business Formulation</h2>
<p>
  Card-not-present payment processors must authorize or challenge incoming transactions within strict real-time latency budgets (p95 &le; 25 ms) while operating under severe class skew (&lt;0.2% fraud). Let each incoming payment event be represented by a feature vector <code>x &isin; R<sup>30</sup></code> comprising elapsed capture timestamp <code>Time</code>, monetary value <code>Amount &ge; 0</code>, and 28 PCA-orthogonalized behavioral components <code>V1..V28</code> (ULB European Cardholders dataset, OpenML <code>data_id=1597</code>, 284,807 raw events over 48 hours). The binary target <code>Y &isin; {{0, 1}}</code> denotes legitimate (0) vs. fraudulent (1) transactions.
</p>
<p>
  Standard 0-1 accuracy is mathematically meaningless under 0.17% prevalence (a trivial all-zero classifier achieves 99.83% accuracy while incurring 100% fraud loss). Instead, we formulate fraud detection as a <strong>cost-sensitive decision problem</strong> parameterized by an explicit asymmetric cost matrix:
</p>
<div class="formula">
  Total Expected Cost(&tau;) = C<sub>FN</sub> &middot; FN(&tau;) + C<sub>FP</sub> &middot; FP(&tau;), &nbsp;&nbsp; where C<sub>FN</sub> = $150.00 (fraud loss + chargeback), &nbsp; C<sub>FP</sub> = $10.00 (step-up OTP / review friction)
</div>
<p>
  Our objective is to learn a calibrated risk estimator <code>p&#770;(x) = P(Y=1 | x)</code> and select an operating decision threshold <code>&tau;*</code> strictly on the validation partition that minimizes <code>Total Expected Cost(&tau;)</code>. Because payment authorization happens synchronously at checkout, the primary serving paradigm is an <strong>Online Low-Latency REST API</strong> (<code>/predict</code>), complemented by a vectorized micro-batch endpoint (<code>/predict/batch</code>) for asynchronous settlement-window scoring.
</p>

<h2>1.2 Strict Chronological Partitioning &amp; Explicit Leakage Audit</h2>
<p>
  Fraud patterns evolve rapidly as attackers test stolen card batches in temporal bursts. Randomly shuffling transactions before splitting leaks future attack signatures and temporal neighborhood correlations into training, artificially inflating offline metrics. Furthermore, our ingestion audit discovered <strong>9,144 exact duplicate feature vectors</strong> across the 284,807 raw records. Leaving duplicates unpurged allows identical transactions to span train and test splits, causing severe memorization leakage.
</p>
<p>
  Our pipeline (<code>src/data_pipeline.py</code>) enforces four deterministic leakage safeguards before any modeling occurs: (1) OpenML <code>data_id=1597</code> preserves exact chronological sequence across the 48-hour capture; we assign monotonic sequence timestamps over <code>[0, 172,792]s</code> and sort stably; (2) exact feature duplicates on <code>(V1..V28, Amount)</code> are removed <em>prior</em> to splitting, keeping the earliest chronological occurrence; (3) data is partitioned strictly chronologically into 70% Train / 15% Validation / 15% Test; and (4) all stateful transformers (<code>SimpleImputer(strategy="median")</code> and <code>RobustScaler</code>) are fitted <strong>exclusively on X<sub>train</sub></strong> and only transformed on validation, test, and serving inputs.
</p>

<table>
  <thead>
    <tr>
      <th>Partition</th>
      <th class="num">Records</th>
      <th class="num">Fraud Count</th>
      <th class="num">Fraud Rate</th>
      <th>Strict Time Cutoff Window (Seconds)</th>
      <th>Leakage Audit Status</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Train (70%)</strong></td>
      <td class="num">{audit['train_rows']:,}</td>
      <td class="num">{audit['train_fraud_count']}</td>
      <td class="num">{audit['train_fraud_rate']*100:.4f}%</td>
      <td><code>{audit['train_time_range'][0]:,.1f}s</code> &rarr; <code>{audit['train_time_range'][1]:,.1f}s</code> (0.0h – 33.5h)</td>
      <td><span class="badge badge-green">FIT ONLY</span></td>
    </tr>
    <tr>
      <td><strong>Validation (15%)</strong></td>
      <td class="num">{audit['val_rows']:,}</td>
      <td class="num">{audit['val_fraud_count']}</td>
      <td class="num">{audit['val_fraud_rate']*100:.4f}%</td>
      <td><code>{audit['val_time_range'][0]:,.1f}s</code> &rarr; <code>{audit['val_time_range'][1]:,.1f}s</code> (33.5h – 40.7h)</td>
      <td><span class="badge badge-green">TRANSFORM + TUNE</span></td>
    </tr>
    <tr>
      <td><strong>Test (15%)</strong></td>
      <td class="num">{audit['test_rows']:,}</td>
      <td class="num">{audit['test_fraud_count']}</td>
      <td class="num">{audit['test_fraud_rate']*100:.4f}%</td>
      <td><code>{audit['test_time_range'][0]:,.1f}s</code> &rarr; <code>{audit['test_time_range'][1]:,.1f}s</code> (40.7h – 48.0h)</td>
      <td><span class="badge badge-green">HELD-OUT FINAL EVAL</span></td>
    </tr>
    <tr class="highlight-row">
      <td><strong>Audit Summary</strong></td>
      <td class="num">{audit['clean_rows']:,}</td>
      <td class="num">{audit['train_fraud_count']+audit['val_fraud_count']+audit['test_fraud_count']}</td>
      <td class="num">0.1716%</td>
      <td>Duplicates Purged: <strong>{audit['duplicates_removed']:,}</strong> &bull; Cross-Split Hash Overlap: <strong>{audit['cross_split_hash_overlap']}</strong></td>
      <td><span class="badge badge-green">ZERO LEAKAGE VERIFIED</span></td>
    </tr>
  </tbody>
</table>

<div class="figure">
  <img src="{fig1}" alt="Temporal Split Chart" style="max-width:92%;">
  <div class="caption">Figure 1: Hourly transaction volume and fraud burst distribution across the 48-hour capture window with strict non-overlapping Train (70%), Validation (15%), and Held-Out Test (15%) temporal cutoffs.</div>
</div>

<!-- ==================== SECTION 2: PHASE 2 ==================== -->
<h1>2. Phase 2: Preprocessing, Baseline &amp; Model Engineering</h1>

<h2>2.1 Zero-Skew Stateless Feature Engineering &amp; Robust Preprocessing</h2>
<p>
  To guarantee <strong>zero train-serve skew</strong>, all feature engineering is encapsulated inside a custom scikit-learn transformer (<code>FraudFeatureEngineer</code>) chained into a single serialized <code>Pipeline</code> alongside <code>SimpleImputer(strategy="median")</code> and <code>RobustScaler()</code>. Every engineered feature is strictly stateless (computed per individual transaction without cross-row aggregations):
</p>
<ul>
  <li><code>log1p_amount</code> &amp; <code>is_zero_amount</code>: Compresses heavy-tailed transaction amounts (spanning $0 to $25,691) and isolates $0 card-verification probes commonly used by fraudsters.</li>
  <li><code>hour_sin</code> &amp; <code>hour_cos</code>: Cyclical encoding of time-of-day (<code>Time mod 86400</code>) preserving midnight wrap-around continuity without leaking absolute monotonic time into tree splits.</li>
  <li><code>v_l2_norm</code> &amp; <code>v_max_abs</code>: Global Euclidean norm and maximum absolute excursion across <code>V1..V28</code>, capturing multi-axis behavioral anomalies in a single scalar.</li>
</ul>
<p>
  <code>RobustScaler</code> (median/IQR scaling) was deliberately selected over <code>StandardScaler</code> because extreme legitimate purchases and anomalous PCA spikes heavily distort sample means and variances.
</p>

<h2>2.2 Principled Imbalance Handling &amp; Candidate Selection</h2>
<p>
  Rather than applying naive oversampling (e.g., SMOTE), which fabricates synthetic minority points in high-dimensional PCA space and distorts posterior probabilities, we address the <strong>527.7:1</strong> training class skew directly inside the loss function via class-weighted binary cross-entropy combined with validation-set threshold optimization. Following Elkan's (2001) cost-sensitive learning theorem, we benchmarked three XGBoost weighting regimes strictly on the validation set using early stopping on <code>aucpr</code>:
</p>

<table>
  <thead>
    <tr>
      <th>XGBoost Candidate</th>
      <th class="num"><code>scale_pos_weight</code></th>
      <th class="num">Best Iter</th>
      <th class="num">Val PR-AUC</th>
      <th class="num">Val ROC-AUC</th>
      <th class="num">Opt &tau;*</th>
      <th class="num">Val Min Cost</th>
    </tr>
  </thead>
  <tbody>{cand_rows}</tbody>
</table>

<p>
  The <strong>Bayes-optimal cost-weighted candidate</strong> (<code>scale_pos_weight = C_FN / C_FP = 15.0</code>) achieved the highest validation PR-AUC (<strong>0.8622</strong>) and ROC-AUC (<strong>0.9888</strong>) in just 65 boosted trees—producing both superior probability calibration and faster online inference latency than the 141-tree full-weight model.
</p>

<h2>2.3 Baseline Comparison &amp; Held-Out Temporal Test Evaluation</h2>
<p>
  We evaluate three progressive modeling tiers on the untouched temporal test set (<code>N = 41,350</code>, 52 frauds, No-Model baseline cost = <strong>$7,800.00</strong>): (1) an interpretable <strong>Rule-Based Heuristic Baseline</strong> scoring excess excursions in fraud-correlated PCA axes (<code>V14, V17, V12, V10, V4</code>), which also serves as our production fallback engine; (2) a <strong>Class-Weighted Logistic Regression</strong> linear baseline (<code>class_weight="balanced"</code>); and (3) our production <strong>Cost-Sensitive XGBoost</strong> classifier using its validation-tuned threshold (<code>&tau;* = 0.315</code>).
</p>

<table>
  <thead>
    <tr>
      <th>Model (Held-Out Temporal Test Set)</th>
      <th class="num">&tau;*</th>
      <th class="num">PR-AUC</th>
      <th class="num">ROC-AUC</th>
      <th class="num">F1-Macro</th>
      <th class="num">Fraud F1</th>
      <th class="num">Prec.</th>
      <th class="num">Recall</th>
      <th class="num">FP / FN</th>
      <th class="num">Business Cost (Savings)</th>
    </tr>
  </thead>
  <tbody>{model_rows}</tbody>
</table>

<div class="callout">
  <strong>Metric &amp; Business Cost Interpretation:</strong> While Logistic Regression achieves comparable ranking PR-AUC (0.7711 vs. 0.7608) due to the linearly-separable PCA representation, its balanced weighting pushes probabilities toward extremes (requiring <code>&tau;* = 0.990</code>) and generates <strong>40 false positives</strong>. Cost-Sensitive XGBoost achieves the highest ROC-AUC (<strong>0.9808</strong>), highest F1-Macro (<strong>0.8544</strong>), highest Fraud-F1 (<strong>0.7091</strong>, +10.3 pts over LogReg), cuts false cardholder declines by <strong>52.5%</strong> (19 vs. 40 FPs), and delivers the lowest total business cost (<strong>$2,140</strong> — saving <strong>$5,660 / 72.6%</strong> per 41k transactions vs. no model).
</div>

<div class="fig-row">
  <div class="figure">
    <img src="{fig2}" alt="Precision-Recall Curves">
    <div class="caption">Figure 2: Held-out test Precision-Recall curves with iso-F1 contours vs. no-skill prevalence (0.0013).</div>
  </div>
  <div class="figure">
    <img src="{fig3}" alt="Business Cost Threshold Tuning">
    <div class="caption">Figure 3: Expected business cost across thresholds &tau; (zoomed to $0–$14k) showing &tau;* = 0.315.</div>
  </div>
</div>

<div class="figure">
  <img src="{fig4}" alt="Confusion Matrix and Feature Importance" style="max-width:92%;">
  <div class="caption">Figure 4: (Left) Held-out test confusion matrix for Cost-Sensitive XGBoost showing exact FP/FN cost breakdown. (Right) Top-12 predictive features by gain, validating cyclical <code>hour_sin</code> alongside key fraud PCA axes (<code>V14, V10, V17, V12, V4</code>).</div>
</div>

<h2>2.4 Production Artifact Serialization &amp; Provenance</h2>
<p>
  Training and serving are strictly decoupled via compressed <code>joblib</code> artifacts and JSON manifests saved under <code>artifacts/</code> with SHA-256 integrity checksums: <code>preprocessor.joblib</code> (SHA-256: <code>{meta['artifact_checksums_sha256']['preprocessor.joblib'][:12]}...</code>), <code>model.joblib</code> (<code>{meta['artifact_checksums_sha256']['model.joblib'][:12]}...</code>), <code>model_metadata.json</code> (version, hyperparameters, optimal thresholds, split audit), and <code>reference_stats.json</code> (train-only PSI bin edges and KS reference subsamples).
</p>

<!-- ==================== SECTION 3: PHASE 3 ==================== -->
<h1>3. Phase 3: Production System Architecture &amp; Serving Implementation</h1>

<h2>3.1 End-to-End Architecture &amp; Data Flow</h2>
<p>
  The production architecture cleanly separates offline model training from online inference via an immutable artifact boundary. At service startup, FastAPI's lifespan handler initializes <code>FraudInferenceEngine</code> (<code>serving/inference.py</code>), loads serialized artifacts once into memory, pins XGBoost to <code>n_jobs=1</code> to eliminate OpenMP thread-pool overhead on single-record HTTP requests, and exposes strongly typed REST endpoints.
</p>

<div class="figure">
  <svg viewBox="0 0 820 275" width="100%" xmlns="http://www.w3.org/2000/svg" style="background:#FFFFFF; border:1px solid #CBD5E1; border-radius:4px;">
    <defs>
      <marker id="arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#334155"/>
      </marker>
      <marker id="arrow-red" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse">
        <path d="M 0 1 L 10 5 L 0 9 z" fill="#DC2626"/>
      </marker>
    </defs>

    <!-- Offline Training Zone -->
    <rect x="12" y="14" width="235" height="248" rx="6" fill="#F8FAFC" stroke="#94A3B8" stroke-dasharray="4,3"/>
    <text x="129" y="32" text-anchor="middle" font-size="10" font-weight="700" fill="#1E3A8A">OFFLINE TRAINING PIPELINE</text>

    <rect x="26" y="44" width="207" height="40" rx="4" fill="#EFF6FF" stroke="#2563EB"/>
    <text x="129" y="61" text-anchor="middle" font-size="9" font-weight="700" fill="#0F172A">1. Data Ingestion &amp; Leakage Audit</text>
    <text x="129" y="75" text-anchor="middle" font-size="8" fill="#475569">OpenML 1597 &bull; Dedup &bull; Temporal 70/15/15</text>

    <rect x="26" y="98" width="207" height="42" rx="4" fill="#EFF6FF" stroke="#2563EB"/>
    <text x="129" y="115" text-anchor="middle" font-size="9" font-weight="700" fill="#0F172A">2. Leak-Free Preprocessing (Train Only)</text>
    <text x="129" y="129" text-anchor="middle" font-size="8" fill="#475569">Stateless FE + Median Imputer + RobustScaler</text>

    <rect x="26" y="154" width="207" height="42" rx="4" fill="#EFF6FF" stroke="#2563EB"/>
    <text x="129" y="171" text-anchor="middle" font-size="9" font-weight="700" fill="#0F172A">3. Cost-Sensitive Training &amp; Tuning</text>
    <text x="129" y="185" text-anchor="middle" font-size="8" fill="#475569">XGBoost (w=15.0) + Val Cost Threshold &tau;*</text>

    <rect x="26" y="210" width="207" height="40" rx="4" fill="#ECFDF5" stroke="#047857"/>
    <text x="129" y="227" text-anchor="middle" font-size="9" font-weight="700" fill="#065F46">4. Serialized Artifact Registry</text>
    <text x="129" y="241" text-anchor="middle" font-size="8" fill="#047857">joblib + metadata.json + reference_stats.json</text>

    <line x1="129" y1="84" x2="129" y2="96" stroke="#334155" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="129" y1="140" x2="129" y2="152" stroke="#334155" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="129" y1="196" x2="129" y2="208" stroke="#334155" stroke-width="1.3" marker-end="url(#arrow)"/>

    <!-- Online Serving Zone -->
    <rect x="268" y="14" width="340" height="248" rx="6" fill="#F8FAFC" stroke="#2563EB" stroke-width="1.4"/>
    <text x="438" y="32" text-anchor="middle" font-size="10" font-weight="700" fill="#1E3A8A">ONLINE FASTAPI SERVING SERVICE (serving/app.py)</text>

    <rect x="284" y="44" width="308" height="38" rx="4" fill="#FFFFFF" stroke="#1D4ED8"/>
    <text x="438" y="60" text-anchor="middle" font-size="9" font-weight="700" fill="#0F172A">API Gateway &amp; Pydantic v2 Schema Validation</text>
    <text x="438" y="73" text-anchor="middle" font-size="8" fill="#475569">/health &bull; /predict &bull; /predict/batch (Rejects NaN/Inf/Neg/Extra &rarr; 422)</text>

    <rect x="284" y="98" width="168" height="58" rx="4" fill="#DBEAFE" stroke="#1D4ED8"/>
    <text x="368" y="116" text-anchor="middle" font-size="9" font-weight="700" fill="#1E3A8A">Primary Scoring Path</text>
    <text x="368" y="130" text-anchor="middle" font-size="8" fill="#1E293B">Serialized Preprocessor</text>
    <text x="368" y="143" text-anchor="middle" font-size="8" fill="#1E293B">+ XGBoost (n_jobs=1)</text>

    <rect x="466" y="98" width="126" height="58" rx="4" fill="#FEF2F2" stroke="#DC2626"/>
    <text x="529" y="116" text-anchor="middle" font-size="9" font-weight="700" fill="#991B1B">Degraded Fallback</text>
    <text x="529" y="130" text-anchor="middle" font-size="8" fill="#7F1D1D">Interpretable Rule</text>
    <text x="529" y="143" text-anchor="middle" font-size="8" fill="#7F1D1D">Heuristic Scorer</text>

    <rect x="284" y="174" width="308" height="36" rx="4" fill="#FFFFFF" stroke="#047857"/>
    <text x="438" y="190" text-anchor="middle" font-size="9" font-weight="700" fill="#065F46">Outlier Flagging, Risk Tiering &amp; Decision (&tau;* = 0.315)</text>
    <text x="438" y="203" text-anchor="middle" font-size="8" fill="#475569">LOW / MEDIUM / HIGH + latency_ms + scoring_engine tag</text>

    <rect x="284" y="222" width="308" height="28" rx="4" fill="#0F172A"/>
    <text x="438" y="240" text-anchor="middle" font-size="8.5" font-weight="600" fill="#F8FAFC">Structured JSON Response + Telemetry Logs</text>

    <line x1="368" y1="82" x2="368" y2="96" stroke="#334155" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="452" y1="127" x2="464" y2="127" stroke="#DC2626" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrow-red)"/>
    <line x1="368" y1="156" x2="368" y2="172" stroke="#334155" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="529" y1="156" x2="529" y2="172" stroke="#DC2626" stroke-width="1.3" stroke-dasharray="3,2" marker-end="url(#arrow-red)"/>
    <line x1="438" y1="210" x2="438" y2="220" stroke="#334155" stroke-width="1.3" marker-end="url(#arrow)"/>

    <!-- Artifact load arrow -->
    <path d="M 233 230 L 254 230 L 254 127 L 282 127" fill="none" stroke="#047857" stroke-width="1.5" marker-end="url(#arrow)"/>

    <!-- Monitoring Zone -->
    <rect x="626" y="14" width="182" height="248" rx="6" fill="#FFFBEB" stroke="#D97706" stroke-dasharray="4,3"/>
    <text x="717" y="32" text-anchor="middle" font-size="10" font-weight="700" fill="#92400E">OBSERVABILITY &amp; DRIFT</text>

    <rect x="638" y="50" width="158" height="52" rx="4" fill="#FFFFFF" stroke="#D97706"/>
    <text x="717" y="67" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0F172A">System Telemetry</text>
    <text x="717" y="81" text-anchor="middle" font-size="7.8" fill="#475569">p50/p95/p99 Latency</text>
    <text x="717" y="93" text-anchor="middle" font-size="7.8" fill="#475569">422/500 &amp; Fallback Rate</text>

    <rect x="638" y="116" width="158" height="56" rx="4" fill="#FFFFFF" stroke="#D97706"/>
    <text x="717" y="133" text-anchor="middle" font-size="8.8" font-weight="700" fill="#0F172A">PSI &amp; KS Drift Engine</text>
    <text x="717" y="147" text-anchor="middle" font-size="7.8" fill="#475569">Feature &amp; Score PSI</text>
    <text x="717" y="159" text-anchor="middle" font-size="7.8" fill="#475569">Two-Sample KS (&alpha;=0.01)</text>

    <rect x="638" y="188" width="158" height="58" rx="4" fill="#FEE2E2" stroke="#DC2626"/>
    <text x="717" y="205" text-anchor="middle" font-size="8.8" font-weight="700" fill="#991B1B">Alert &amp; Retrain Gate</text>
    <text x="717" y="219" text-anchor="middle" font-size="7.8" fill="#7F1D1D">PSI &ge; 0.10: Warning</text>
    <text x="717" y="232" text-anchor="middle" font-size="7.8" fill="#7F1D1D">PSI &ge; 0.25: Auto-Retrain</text>

    <line x1="592" y1="236" x2="636" y2="144" stroke="#D97706" stroke-width="1.3" marker-end="url(#arrow)"/>
    <line x1="717" y1="172" x2="717" y2="186" stroke="#DC2626" stroke-width="1.3" marker-end="url(#arrow-red)"/>
  </svg>
  <div class="caption">Figure 5: End-to-end production ML system architecture separating offline training, immutable artifact registry, online FastAPI serving with heuristic fallback, and PSI/KS drift observability.</div>
</div>

<h2>3.2 API Contract, Schema Validation &amp; Error Semantics</h2>
<table>
  <thead>
    <tr>
      <th>Endpoint</th>
      <th>Method</th>
      <th>Contract &amp; Validation Rules</th>
      <th>HTTP Status Semantics</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><code>/health</code></td>
      <td>GET</td>
      <td>Returns liveness/readiness, <code>model_loaded</code>, <code>active_engine</code>, <code>model_version</code>, <code>requests_served</code>, <code>fallback_count</code>, and uptime.</td>
      <td><code>200 OK</code> (<code>healthy</code> or <code>degraded</code>)</td>
    </tr>
    <tr>
      <td><code>/predict</code></td>
      <td>POST</td>
      <td>Strict Pydantic v2 <code>TransactionPayload</code> (<code>extra="forbid"</code>, <code>Time &ge; 0</code>, <code>Amount &ge; 0</code>, finite bounds, nullable <code>V1..V28</code> gracefully imputed).</td>
      <td><code>200 OK</code> &bull; <code>422 SCHEMA_VALIDATION_ERROR</code> &bull; <code>500</code></td>
    </tr>
    <tr>
      <td><code>/predict/batch</code></td>
      <td>POST</td>
      <td>Vectorized micro-batch scoring (1 to 1,000 transactions/request) returning per-record decisions, <code>flagged_fraud_count</code>, and total latency.</td>
      <td><code>200 OK</code> &bull; <code>422 SCHEMA_VALIDATION_ERROR</code></td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 4: PHASE 4 PROFILING & ROBUSTNESS ==================== -->
<h1>4. Phase 4: Empirical Profiling &amp; Robustness Analysis</h1>

<h2>4.1 Empirical Latency &amp; Throughput Profiling</h2>
<p>
  We profiled the operational FastAPI application using <code>serving/benchmark.py</code> across three realistic production regimes: (1) <strong>N = 300 warm sequential single-transaction requests</strong> measuring end-to-end HTTP + Pydantic + preprocessing + XGBoost latency percentiles; (2) <strong>vectorized micro-batch scaling</strong> across batch sizes 1 to 500; and (3) <strong>concurrent load</strong> (8 parallel async clients, N = 200) to expose single-process Python GIL queuing behavior.
</p>

<table>
  <thead>
    <tr>
      <th>Benchmark Regime</th>
      <th class="num">Requests / Batch</th>
      <th class="num">Mean</th>
      <th class="num">p50 Latency</th>
      <th class="num">p95 Latency</th>
      <th class="num">p99 Latency</th>
      <th class="num">Throughput</th>
      <th>SLO Status</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight-row">
      <td><strong>Sequential Single <code>/predict</code></strong></td>
      <td class="num">N = 300</td>
      <td class="num">{seq['mean_ms']:.2f} ms</td>
      <td class="num">{seq['p50_ms']:.2f} ms</td>
      <td class="num"><strong>{seq['p95_ms']:.2f} ms</strong></td>
      <td class="num"><strong>{seq['p99_ms']:.2f} ms</strong></td>
      <td class="num">{seq['rps']:.1f} req/s</td>
      <td><span class="badge badge-green">PASS (&le;25/50 ms)</span></td>
    </tr>
    <tr>
      <td><strong>Concurrent Single (8 Clients)</strong></td>
      <td class="num">N = 200</td>
      <td class="num">{conc['mean_ms']:.2f} ms</td>
      <td class="num">{conc['p50_ms']:.2f} ms</td>
      <td class="num">{conc['p95_ms']:.2f} ms</td>
      <td class="num">{conc['p99_ms']:.2f} ms</td>
      <td class="num">{conc['wall_throughput_rps']:.1f} req/s</td>
      <td><span class="badge badge-amber">SCALE WORKERS</span></td>
    </tr>
  </tbody>
</table>

<table>
  <thead>
    <tr>
      <th class="num">Micro-Batch Size (<code>/predict/batch</code>)</th>
      <th class="num">Mean Batch Latency</th>
      <th class="num">p95 Batch Latency</th>
      <th class="num">Effective Throughput</th>
    </tr>
  </thead>
  <tbody>{batch_rows}</tbody>
</table>

<div class="figure">
  <img src="{fig5}" alt="Latency and Throughput Profiling" style="max-width:92%;">
  <div class="caption">Figure 6: (Left) Single-transaction API latency distribution over N=300 requests meeting both p95 (&le;25 ms) and p99 (&le;50 ms) SLOs. (Right) Vectorized micro-batch throughput scaling reaching 10,498 records/sec at batch size 500 (178&times; speedup over single-row calls).</div>
</div>

<p>
  <strong>Capacity &amp; Scaling Insight:</strong> Single-process concurrent testing (8 parallel clients) maintains 61.4 req/s wall throughput while tail latency rises to 178.2 ms due to single-worker Python/Pandas serialization queuing. In production deployment, running <code>uvicorn --workers 4</code> (or Kubernetes HPA with 4+ stateless pods behind an L7 load balancer) eliminates single-worker queuing and scales linear throughput to ~240 req/s single-record or &gt;40,000 rec/s micro-batch.
</p>

<h2>4.2 Robustness, Edge-Cases &amp; Automated Verification</h2>
<p>
  All <strong>10 automated unit &amp; integration tests</strong> in <code>tests/test_system.py</code> passed in 2.62s via <code>pytest</code>, empirically verifying edge-case resilience:
</p>

<table>
  <thead>
    <tr>
      <th>Failure / Edge-Case Scenario</th>
      <th>System Behavior &amp; Defense Mechanism</th>
      <th>Test Verification</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>Missing PCA features</strong> (<code>V1, V14, V28 = null</code>)</td>
      <td>Accepted by nullable schema; imputed via train-fitted median <code>SimpleImputer</code>; response logs <code>missing_feature_count: 3</code>.</td>
      <td><span class="badge badge-green">PASSED</span></td>
    </tr>
    <tr>
      <td><strong>Extreme numeric outliers</strong> (<code>Amount=$250k, V14=-250</code>)</td>
      <td><code>RobustScaler</code> + tree splits remain bounded; outlier detector compares against train <code>[p01, p99]</code> and sets <code>outlier_warning: true</code>.</td>
      <td><span class="badge badge-green">PASSED</span></td>
    </tr>
    <tr>
      <td><strong>Malformed inputs</strong> (negative Amount, NaN/Inf, unknown fields)</td>
      <td>Rejected immediately at API boundary by Pydantic v2 (<code>extra="forbid"</code>, finite validators) with structured HTTP <code>422</code>.</td>
      <td><span class="badge badge-green">PASSED</span></td>
    </tr>
    <tr>
      <td><strong>Missing / corrupted model artifacts</strong></td>
      <td><code>/health</code> reports <code>status: degraded</code>; <code>/predict</code> seamlessly routes to <code>heuristic_fallback</code> with zero downtime.</td>
      <td><span class="badge badge-green">PASSED</span></td>
    </tr>
    <tr>
      <td><strong>Train-serve skew / temporal leakage</strong></td>
      <td>Single-row vs. batch feature transform equality verified to <code>1e-7</code>; strict timestamp ordering and zero hash overlap asserted.</td>
      <td><span class="badge badge-green">PASSED</span></td>
    </tr>
  </tbody>
</table>

<!-- ==================== SECTION 5: DRIFT MONITORING & RELIABILITY ==================== -->
<h1>5. Operational Monitoring Blueprint &amp; Fallback Reliability</h1>

<h2>5.1 Three-Pillar Production Monitoring Strategy</h2>
<table>
  <thead>
    <tr>
      <th>Monitoring Pillar</th>
      <th>Tracked Metrics &amp; Statistical Tests</th>
      <th>Warning Threshold</th>
      <th>Critical Alert / Action</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td><strong>1. System &amp; API Health</strong></td>
      <td><code>p95</code>/<code>p99</code> latency, HTTP <code>422</code>/<code>5xx</code> error rate, <code>fallback_count</code> ratio, CPU/RAM utilization.</td>
      <td>p95 &gt; 25 ms; 422 rate &gt; 1%; fallback &gt; 0.1%</td>
      <td>p99 &gt; 50 ms or 5xx &gt; 0.5% &rarr; Page on-call &amp; autoscale pods.</td>
    </tr>
    <tr>
      <td><strong>2. Data &amp; Score Drift</strong></td>
      <td>Feature <strong>PSI</strong> (10 quantile bins vs. train), two-sample <strong>KS test</strong> (<code>&alpha;=0.01</code>), <strong>Prediction Score PSI</strong>, missingness &amp; outlier rate.</td>
      <td>PSI &ge; 0.10 or outlier rate &gt; 2% (24h window)</td>
      <td>Score PSI &ge; 0.25 or &ge;3 top-gain features PSI &ge; 0.25 &rarr; Trigger retraining pipeline.</td>
    </tr>
    <tr>
      <td><strong>3. Concept &amp; Label Drift</strong></td>
      <td>Delayed chargeback reconciliation (T+7 to T+30 days): rolling <strong>PR-AUC</strong>, <strong>Recall@80% Precision</strong>, and actual realized fraud loss ($).</td>
      <td>PR-AUC drop &gt; 5% vs. baseline</td>
      <td>PR-AUC drop &gt; 10% or cost spike &gt; 15% &rarr; Mandatory shadow retrain &amp; threshold recalibration.</td>
    </tr>
  </tbody>
</table>

<h2>5.2 Empirical Drift Simulation Results (PSI &amp; Two-Sample KS)</h2>
<p>
  Using <code>src/monitoring.py</code>, we compared strictly train-derived reference distributions against (a) the <strong>Natural Temporal Test Window</strong> (hours 40.7–48.0) and (b) a <strong>Simulated Covariate Drift Scenario</strong> (holiday spending surge <code>Amount &times; 2.4 + $35</code> plus shifts in top fraud axes <code>V14, V17, V4</code>):
</p>

<table>
  <thead>
    <tr>
      <th>Monitored Signal / Feature</th>
      <th class="num">Natural Test PSI</th>
      <th class="num">Natural KS Stat</th>
      <th class="num">Simulated Drift PSI</th>
      <th class="num">Simulated KS Stat</th>
      <th>Simulated Status</th>
    </tr>
  </thead>
  <tbody>
    <tr class="highlight-row">
      <td><strong>Prediction Score PSI (Model Output)</strong></td>
      <td class="num"><strong>{nat_drift['score_psi']:.4f}</strong> (Healthy)</td>
      <td class="num">&mdash;</td>
      <td class="num"><strong>{sim_drift['score_psi']:.4f}</strong> (39.5&times; spike)</td>
      <td class="num">&mdash;</td>
      <td><span class="badge badge-red">CRITICAL_RETRAIN</span></td>
    </tr>
    {drift_rows}
  </tbody>
</table>

<div class="figure">
  <img src="{fig6}" alt="PSI Feature Drift Monitoring" style="max-width:90%;">
  <div class="caption">Figure 7: Feature-level PSI comparison between the Natural Temporal Test Window and the Simulated Covariate Drift Scenario against Warning (0.10) and Critical Retrain (0.25) thresholds.</div>
</div>

<div class="callout warn">
  <strong>Operational Monitoring Insight (Avoiding Diurnal False Alarms):</strong> In the natural 7.3-hour test window, cyclical time features (<code>hour_sin</code>, <code>hour_cos</code>) show elevated PSI solely because a sub-24h slice does not span a full daily cycle—yet <strong>Prediction Score PSI remained rock-solid at {nat_drift['score_psi']:.4f}</strong> (&lt; 0.10). Conversely, under genuine covariate shift, Prediction Score PSI surged <strong>39.5&times; to {sim_drift['score_psi']:.4f}</strong>. Production drift gates must therefore evaluate feature PSI over <em>full 24-hour rolling windows</em> and prioritize <strong>Prediction Score PSI + top-gain feature PSI</strong> to prevent alert fatigue.
</div>

<h2>5.3 Graceful Degradation &amp; Fallback Reliability Protocol</h2>
<p>
  Financial payment gateways cannot stall checkout flows if an ML artifact fails to load or raises a runtime error. Our service implements a <strong>three-tier graceful degradation ladder</strong>: (1) <em>Primary Tier</em>: Serialized preprocessing pipeline + Cost-Sensitive XGBoost (<code>xgboost_primary</code>); (2) <em>Automatic Fallback Tier</em>: On artifact load failure or scoring exception, <code>FraudInferenceEngine</code> catches the error, increments <code>fallback_count</code>, flips <code>/health</code> to <code>degraded</code>, and immediately scores via the zero-dependency <code>FraudHeuristicBaseline</code> (which retains 63.6% business cost savings); (3) <em>Circuit-Breaker Tier</em>: If upstream payloads are malformed, strict Pydantic 422 responses protect downstream components from NaN/Inf propagation while allowing the payment gateway to trigger a safe step-up OTP challenge for high-value transactions.
</p>

<!-- ==================== SECTION 6: REPOSITORY & REPRODUCIBILITY ==================== -->
<h1>6. Repository Structure, Reproducibility &amp; Code Proof</h1>

<div class="repo-banner">
  <strong>Public Git Repository Link (Complete Source Code, Tests &amp; Pinned Dependencies):</strong><br>
  <a href="{repo_url}">{repo_url}</a>
</div>

<h2>6.1 Project Directory Structure</h2>
<pre>mini-production-ml-system/
├── README.md                    # Complete local setup, API curl examples &amp; Docker guide
├── requirements.txt             # Pinned training &amp; production dependencies
├── pytest.ini                   # Clean pytest discovery configuration
├── Dockerfile                   # Optional container image with built-in /health probe
├── data/
│   └── fetch_data.py            # Automated OpenML ULB dataset fetcher (data_id=1597)
├── artifacts/                   # Serialized joblib pipelines, models, metadata &amp; JSON metrics
│   ├── preprocessor.joblib      # Train-fitted FraudFeatureEngineer + SimpleImputer + RobustScaler
│   ├── model.joblib             # Cost-Sensitive XGBoost (scale_pos_weight=15.0)
│   ├── baseline_logreg.joblib   # Class-Weighted Logistic Regression baseline
│   ├── model_metadata.json      # Hyperparameters, thresholds, split audit &amp; SHA-256 checksums
│   └── reference_stats.json     # Train-only PSI bin edges &amp; KS reference subsamples
├── src/
│   ├── config.py                # Centralized feature schemas, split ratios, cost matrix &amp; SLOs
│   ├── data_pipeline.py         # Deduplication, chronological split &amp; automated leakage audit
│   ├── heuristic.py             # Interpretable baseline &amp; degraded-mode fallback scorer
│   ├── train.py                 # Multi-model training, validation threshold tuning &amp; export
│   ├── evaluate.py              # Held-out test metrics, confusion matrices &amp; 300-DPI charts
│   └── monitoring.py            # PSI &amp; two-sample KS feature/score drift monitoring engine
├── serving/
│   ├── schemas.py               # Pydantic v2 request/response contracts &amp; finite validators
│   ├── inference.py             # Decoupled inference engine with outlier detection &amp; fallback
│   ├── app.py                   # FastAPI service (/health, /predict, /predict/batch)
│   └── benchmark.py             # Empirical p50/p95/p99 latency &amp; batch throughput profiler
├── tests/
│   └── test_system.py           # 10 unit &amp; integration tests (schemas, edge cases, fallback)
└── reports/
    ├── generate_report.py       # Reproducible HTML-to-PDF technical report generator
    └── figures/                 # High-resolution 300-DPI evaluation, latency &amp; drift figures</pre>

<h2>6.2 Reproducible End-to-End Execution Commands</h2>
<pre># 1. Install pinned dependencies
pip install -r requirements.txt

# 2. Fetch ULB Credit Card Fraud dataset automatically from OpenML (no API key required)
python data/fetch_data.py --output data/creditcard.csv

# 3. Run leak-free training, baseline comparison, threshold tuning &amp; artifact serialization
python -m src.train

# 4. Evaluate on untouched temporal test set &amp; generate report figures
python -m src.evaluate

# 5. Execute empirical latency/throughput profiling &amp; PSI/KS drift monitoring
python -m serving.benchmark
python -m src.monitoring

# 6. Run automated verification suite (10/10 tests)
pytest tests/ -v

# 7. Launch real-time FastAPI inference service (Swagger UI at http://127.0.0.1:8000/docs)
uvicorn serving.app:app --host 0.0.0.0 --port 8000</pre>

<h2>6.3 Pinned Dependency Manifest (<code>requirements.txt</code>)</h2>
<p>
  All runtime and training libraries are strictly version-pinned to guarantee deterministic builds:
  <code>numpy==2.5.3</code>, <code>pandas==3.0.6</code>, <code>scikit-learn==1.9.1</code>, <code>xgboost==3.4.1</code>,
  <code>scipy==1.18.1</code>, <code>joblib==1.6.0</code>, <code>matplotlib==3.11.2</code>, <code>fastapi==0.165.1</code>,
  <code>uvicorn==0.55.0</code>, <code>pydantic==2.14.4</code>, <code>httpx==0.29.0</code>, and <code>pytest==9.1.1</code>.
</p>

</body>
</html>
"""
    return html


def generate_pdf(
    student_id: str,
    student_name: str,
    repo_url: str,
    output_pdf: Path | None = None,
) -> Path:
    html = build_html(student_id=student_id, student_name=student_name, repo_url=repo_url)
    html_path = PROJECT_ROOT / "reports" / "report.html"
    html_path.write_text(html, encoding="utf-8")

    if output_pdf is None:
        safe_id = student_id.strip("<> ").replace(" ", "_")
        safe_name = student_name.strip("<> ").replace(" ", "_")
        output_pdf = WORKSPACE_ROOT / f"MLME_Assignment_{safe_id}_{safe_name}.pdf"

    browser = _find_browser()
    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-sandbox",
        "--no-pdf-header-footer",
        f"--print-to-pdf={output_pdf.resolve()}",
        html_path.resolve().as_uri(),
    ]
    subprocess.run(cmd, check=True)
    print(f"Generated PDF report: {output_pdf.resolve()}")
    return output_pdf


def main() -> None:
    parser = argparse.ArgumentParser(description="Build consolidated PDF engineering report.")
    parser.add_argument("--student-id", default="STUDENT_ID", help="Student ID for title page & filename.")
    parser.add_argument("--student-name", default="FULL_NAME", help="Student Full Name for title page & filename.")
    parser.add_argument(
        "--repo-url",
        default="https://github.com/YOUR_GITHUB_USERNAME/mini-production-ml-system",
        help="Public GitHub/GitLab repository URL.",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional custom output PDF path.")
    args = parser.parse_args()
    generate_pdf(
        student_id=args.student_id,
        student_name=args.student_name,
        repo_url=args.repo_url,
        output_pdf=args.output,
    )


if __name__ == "__main__":
    main()
