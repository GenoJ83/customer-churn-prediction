"""CLI entrypoint (`churn-predict`) for churn benchmarking, survival curves, and customer scoring."""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np

from src.pipeline.churn_benchmark import FEATURE_COLS, RegularizedChurnModel, run_churn_benchmark


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="churn-predict", description="Customer Churn Prediction & Survival CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_eval = sub.add_parser("evaluate", help="Run stratified churn benchmark and survival analysis")
    p_eval.add_argument("--customers", type=int, default=4000)
    p_eval.add_argument("--seed", type=int, default=42)
    p_eval.add_argument("--save-model", type=str, default=None)
    p_eval.add_argument("--json", action="store_true")

    p_score = sub.add_parser("score", help="Score customer accounts from JSON")
    p_score.add_argument("--input", "-i", required=True)
    p_score.add_argument("--model", "-m", default="models/churn_logreg_v1.json")
    p_score.add_argument("--json", action="store_true")

    args = parser.parse_args(argv)

    if args.command == "evaluate":
        rep = run_churn_benchmark(n_customers=args.customers, seed=args.seed, save_model_path=args.save_model)
        if args.json:
            print(json.dumps(rep, indent=2))
        else:
            tb = rep["tenure_baseline"]
            ml = rep["regularized_logistic"]
            roi = rep["retention_campaign_top20"]
            print(f"Customer Churn Benchmark (n={rep['cohort_size']}, churn_rate={rep['churn_rate']:.1%})")
            print(f"  Tenure Heuristic Baseline : ROC-AUC={tb['roc_auc']:.4f}  PR-AUC={tb['pr_auc']:.4f}  Top10%-Lift={tb['top_decile_lift']:.2f}x")
            print(f"  Regularized Logistic Model: ROC-AUC={ml['roc_auc']:.4f}  PR-AUC={ml['pr_auc']:.4f}  Top10%-Lift={ml['top_decile_lift']:.2f}x  Brier={ml['brier_score']:.4f}")
            print(f"  Kaplan-Meier Survival     : {rep['kaplan_meier_survival']}")
            print(f"  Top-20% Retention ROI     : +{roi['expected_roi_pct']:.1f}% (${roi['expected_saved_arr_usd']:,.2f} saved vs ${roi['campaign_cost_usd']:,.2f} cost)")
        return 0

    mpath = pathlib.Path(args.model)
    if not mpath.exists():
        run_churn_benchmark(n_customers=2500, seed=42, save_model_path=str(mpath))
    model = RegularizedChurnModel.load_json(mpath)
    records = json.loads(pathlib.Path(args.input).read_text(encoding="utf-8"))
    X = np.array([[float(r[c]) for c in FEATURE_COLS] for r in records], dtype=np.float64)
    probs = model.predict_proba(X)
    rows = []
    for idx, (rec, p) in enumerate(zip(records, probs)):
        pf = float(p)
        tier = "HIGH" if pf >= 0.6 else ("MEDIUM" if pf >= 0.35 else "LOW")
        rows.append({
            "customer_id": rec.get("customer_id", f"CUST-{idx}"),
            "churn_probability": round(pf, 4),
            "risk_tier": tier,
            "at_risk_arr_usd": round(pf * float(rec["monthly_charges"]) * 12.0, 2),
        })
    if args.json:
        print(json.dumps({"accounts": rows}, indent=2))
    else:
        for r in rows:
            print(f"  {r['customer_id']:10s} prob={r['churn_probability']:.4f} [{r['risk_tier']:6s}] at_risk_arr=${r['at_risk_arr_usd']:,.2f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
