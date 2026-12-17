"""End-to-end churn benchmark, survival curve, model round-trip, and CLI tests."""
from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from src.pipeline.churn_benchmark import (
    RegularizedChurnModel,
    generate_churn_cohort,
    run_churn_benchmark,
)


def test_churn_model_beats_tenure_baseline_and_survival_is_monotone():
    rep = run_churn_benchmark(n_customers=3000, seed=42)
    assert rep["regularized_logistic"]["roc_auc"] > rep["tenure_baseline"]["roc_auc"] + 0.15
    assert rep["regularized_logistic"]["pr_auc"] > rep["tenure_baseline"]["pr_auc"] + 0.15
    km = rep["kaplan_meier_survival"]
    assert km["month_6"] >= km["month_12"] >= km["month_24"] >= km["month_36"] > 0.0
    assert rep["retention_campaign_top20"]["expected_roi_pct"] > 0.0


def test_churn_model_json_roundtrip_and_cli(tmp_path):
    mpath = tmp_path / "churn.json"
    ev = subprocess.run(
        [sys.executable, "-m", "src.cli.churn_cli", "evaluate", "--customers", "2000", "--save-model", str(mpath), "--json"],
        capture_output=True, text=True, check=True,
    )
    assert json.loads(ev.stdout)["regularized_logistic"]["roc_auc"] > 0.80

    m1 = RegularizedChurnModel.load_json(mpath)
    X, _ = generate_churn_cohort(25, seed=9)
    assert np.allclose(m1.predict_proba(X), RegularizedChurnModel.load_json(mpath).predict_proba(X))

    sc = subprocess.run(
        [sys.executable, "-m", "src.cli.churn_cli", "score", "--input", "examples/sample_customers.json", "--model", str(mpath), "--json"],
        capture_output=True, text=True, check=True,
    )
    by_id = {r["customer_id"]: r for r in json.loads(sc.stdout)["accounts"]}
    assert by_id["ACCT-103"]["risk_tier"] == "HIGH"
    assert by_id["ACCT-101"]["risk_tier"] == "LOW"
