# Mini Production ML System: Real-Time Financial Transaction Fraud Detection

**BITS Pilani (WILP) — MSc / Post-Graduate ML Model Engineering (Graded Assignment 1)**

**Name: Raj Kondekar**

**BITS Student ID: 2025EM1200274**

An end-to-end, production-grade machine learning system for real-time financial transaction fraud detection under extreme class imbalance (0.17% fraud). Built to eliminate train-serve skew, prevent temporal data leakage, optimize directly for business cost, serve sub-25ms REST predictions with strict Pydantic v2 validation and graceful heuristic fallback, and continuously monitor feature & prediction drift (PSI / KS).

---

## Repository Structure

```text
mini-production-ml-system/
├── README.md                    # Quickstart, architecture, curl & test commands
├── requirements.txt             # Pinned training & serving dependencies
├── Dockerfile                   # Optional containerization for the FastAPI service
├── data/
│   └── fetch_data.py            # Automated OpenML ULB dataset fetcher (data_id=1597)
├── artifacts/                   # Serialized joblib models, preprocessor, metadata & reports
│   ├── preprocessor.joblib
│   ├── model.joblib
│   ├── baseline_logreg.joblib
│   ├── baseline_heuristic.joblib
│   ├── model_metadata.json
│   ├── reference_stats.json
│   ├── evaluation_results.json
│   ├── benchmark_results.json
│   └── drift_report.json
├── src/
│   ├── config.py                # Feature schemas, split ratios, cost matrix, SLOs
│   ├── data_pipeline.py         # Deduplication, strict temporal split & leakage audit
│   ├── heuristic.py             # Interpretable baseline & degraded-mode fallback scorer
│   ├── train.py                 # Baselines, cost-sensitive XGBoost, threshold tuning
│   ├── evaluate.py              # Held-out test evaluation & 300-DPI report charts
│   └── monitoring.py            # PSI & two-sample KS drift monitoring engine
├── serving/
│   ├── schemas.py               # Pydantic v2 request/response & finite-bound contracts
│   ├── inference.py             # Decoupled inference engine with automatic fallback
│   ├── app.py                   # FastAPI service (/health, /predict, /predict/batch)
│   └── benchmark.py             # Empirical p50/p95/p99 latency & throughput profiler
├── tests/
│   └── test_system.py           # Unit & integration tests (schemas, edge cases, fallback)
└── reports/
    ├── generate_report.py       # Reproducible HTML -> PDF technical report builder
    └── figures/                 # Generated 300-DPI evaluation, latency & drift plots
```

---

## Quickstart & Reproduction

### 1. Environment Setup
```bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Linux / macOS:
# source .venv/bin/activate

pip install -r requirements.txt
```

### 2. Fetch Dataset (Automated, No API Key Required)
```bash
python data/fetch_data.py --output data/creditcard.csv
```

### 3. Train Models & Serialize Production Artifacts
```bash
python -m src.train
```

### 4. Evaluate on Held-Out Temporal Test Set & Generate Charts
```bash
python -m src.evaluate
```

### 5. Run Empirical Latency/Throughput Benchmarks & Drift Monitoring
```bash
python -m serving.benchmark
python -m src.monitoring
```

### 6. Run Automated Test Suite
```bash
pytest tests/ -v
```

---

## Running the Real-Time FastAPI Service

Start the REST API locally:
```bash
uvicorn serving.app:app --host 0.0.0.0 --port 8000
```

Interactive OpenAPI/Swagger documentation is available at `http://localhost:8000/docs`.

### Health Check
```bash
curl -s http://localhost:8000/health
```

### Single Transaction Prediction
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx-demo-001",
    "Time": 145000.0,
    "Amount": 210.50,
    "V1": -2.31, "V2": 1.95, "V3": -1.61, "V4": 3.99, "V5": -0.52,
    "V6": -1.43, "V7": -2.54, "V8": 1.39, "V9": -2.77, "V10": -2.77,
    "V11": 3.20, "V12": -2.90, "V13": -0.59, "V14": -4.29, "V15": 0.39,
    "V16": -1.14, "V17": -2.83, "V18": -0.02, "V19": 0.42, "V20": 0.13,
    "V21": 0.52, "V22": -0.04, "V23": -0.47, "V24": 0.32, "V25": 0.04,
    "V26": 0.18, "V27": 0.26, "V28": -0.14
  }'
```

### Malformed Payload Rejection (HTTP 422)
```bash
curl -s -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"Time": 100.0, "Amount": -50.0}'
```

### Docker Execution (Optional)
```bash
docker build -t fraud-detection-api:1.0.0 .
docker run -p 8000:8000 fraud-detection-api:1.0.0
```
