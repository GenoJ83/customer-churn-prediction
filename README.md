# Customer Churn Prediction & Survival Analysis

[![CI](https://github.com/GenoJ83/customer-churn-prediction/actions/workflows/ci.yml/badge.svg)](https://github.com/GenoJ83/customer-churn-prediction/actions)
[![Release](https://img.shields.io/badge/release-v1.1.0-brightgreen)](https://github.com/GenoJ83/customer-churn-prediction/releases/tag/v1.1.0)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%20|%203.11%20|%203.12-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

An end-to-end **SaaS customer churn & retention intelligence** pipeline combining **stratified L2 logistic churn scoring**, **nonparametric Kaplan-Meier survival curves**, **Customer Lifetime Value (CLV) retention campaign ROI simulation**, and a **JSON-serializable account scoring CLI**.

---

## Table of Contents

- [Architecture & Workflow](#architecture--workflow)
- [Key Capabilities](#key-capabilities)
- [Installation](#installation)
- [CLI Usage & Reference](#cli-usage--reference)
- [Captured Benchmark & Survival Results](#captured-benchmark--survival-results)
- [Project Structure](#project-structure)
- [Testing & CI Quality Gates](#testing--ci-quality-gates)
- [Contributing & Security](#contributing--security)

---

## Architecture & Workflow

```mermaid
flowchart LR
    Cohort["SaaS Cohort (Tenure, MRR, Tickets, Usage Decline, Contract, Autopay)"] --> Split["Stratified 75/25 Train/Test Split"]
    Split --> Base["Baseline: Short-Tenure Risk Heuristic"]
    Split --> Model["Regularized L2 Logistic Model (L-BFGS-B)"]
    Cohort --> KM["Kaplan-Meier Retention Survival Curve"]
    Model --> Metrics["ROC-AUC, PR-AUC, Brier Score & Top-10% Lift"]
    Model --> ROI["Top-20% Retention Campaign CLV ROI"]
    Model --> JSON["JSON Model Artifact"]
    JSON --> CLI["churn-predict score CLI"]
```

---

## Key Capabilities

- **Stratified Evaluation & Calibration**: Preserves exact churn prevalence across train/test splits and reports **ROC-AUC**, **PR-AUC**, **Brier Score**, **F1**, and **Top-Decile Lift** against a tenure heuristic baseline.
- **Kaplan-Meier Survival Analysis**: Computes nonparametric cohort retention probabilities at 6, 12, 24, and 36 months.
- **Business-Focused CLV ROI Simulation**: Translates predicted churn probabilities into expected saved ARR vs. retention incentive spend for the highest-risk quintile.
- **Portable JSON Scoring CLI (`churn-predict`)**: Persist fitted weights/scalers to JSON and score customer batches (`examples/sample_customers.json`) into `HIGH` / `MEDIUM` / `LOW` risk tiers with at-risk ARR.

---

## Installation

```bash
git clone https://github.com/GenoJ83/customer-churn-prediction.git
cd customer-churn-prediction

python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

---

## CLI Usage & Reference

```bash
# Run stratified benchmark, survival curve & CLV ROI analysis
python -m src.cli.churn_cli evaluate --customers 4000 --save-model models/churn_logreg_v1.json

# Score sample customer accounts
python -m src.cli.churn_cli score --input examples/sample_customers.json --model models/churn_logreg_v1.json

# Machine-readable JSON scoring output
python -m src.cli.churn_cli score --input examples/sample_customers.json --model models/churn_logreg_v1.json --json
```

| Subcommand | Flag | Default | Description |
|---|---|---|---|
| `evaluate` | `--customers` | `4000` | Simulated SaaS cohort size |
| `evaluate` | `--seed` | `42` | Deterministic RNG seed |
| `evaluate` | `--save-model` | `None` | Path to persist JSON model artifact |
| `evaluate` | `--json` | `False` | Emit JSON metrics payload |
| `score` | `--input`, `-i` | *(required)* | Input JSON array of customer account features |
| `score` | `--model`, `-m` | `models/churn_logreg_v1.json` | Saved JSON model path |
| `score` | `--json` | `False` | Emit JSON risk tiers and at-risk ARR |

---

## Captured Benchmark & Survival Results

### Captured Output (`n=4,000`, `churn_rate=33.2%`, `v1.1.0`)

```text
Customer Churn Benchmark (n=4000, churn_rate=33.2%)
  Tenure Heuristic Baseline : ROC-AUC=0.6934  PR-AUC=0.4935  Top10%-Lift=1.65x
  Regularized Logistic Model: ROC-AUC=0.8241  PR-AUC=0.7201  Top10%-Lift=2.62x  Brier=0.1557
  Kaplan-Meier Survival     : {'month_6': 0.9493, 'month_12': 0.8841, 'month_24': 0.7875, 'month_36': 0.6947}
  Top-20% Retention ROI     : +796.6% ($62,759.62 saved vs $7,000.00 cost)
```

| Model | ROC-AUC | PR-AUC | Top-10% Lift | Brier Score |
|---|---:|---:|---:|---:|
| Tenure Heuristic Baseline | 0.6934 | 0.4935 | 1.65x | — |
| **Regularized L2 Logistic Model** | **0.8241** | **0.7201** | **2.62x** | **0.1557** |

---

## Project Structure

```text
customer-churn-prediction/
├── .github/workflows/ci.yml          # Python 3.10–3.12 matrix (Ruff, Mypy, Pytest + Coverage)
├── examples/sample_customers.json    # Low, medium, and high-risk customer fixtures
├── src/
│   ├── cli/churn_cli.py              # `churn-predict` CLI (`evaluate`, `score`)
│   ├── pipeline/churn_benchmark.py   # Stratified benchmark, Kaplan-Meier survival & CLV ROI
│   ├── domain_extensions/            # Survival curves, CLV, uplift ranker & cohort matrix
│   └── api/app.py                    # FastAPI serving entrypoint
├── tests/test_e2e_churn_pipeline.py  # Baseline lift, monotone survival, round-trip & CLI tests
└── pyproject.toml
```

---

## Testing & CI Quality Gates

```bash
ruff check src/pipeline/churn_benchmark.py src/cli/churn_cli.py tests/test_e2e_churn_pipeline.py
mypy src/pipeline/churn_benchmark.py src/cli/churn_cli.py
PYTHONPATH=. pytest --cov=src/pipeline --cov-report=term-missing tests/
```

---

## Contributing & Security

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Report security vulnerabilities per [SECURITY.md](SECURITY.md).
- Licensed under the [MIT License](LICENSE).
