"""Leakage-free churn benchmark, Kaplan-Meier retention curve, CLV retention ROI, and JSON model I/O."""
from __future__ import annotations

import json
import pathlib
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import optimize

FEATURE_COLS = (
    "tenure_months",
    "monthly_charges",
    "support_tickets_90d",
    "usage_decline_pct",
    "contract_annual",
    "autopay_enabled",
)


@dataclass(frozen=True)
class ChurnSplit:
    X_train: np.ndarray
    y_train: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray


def generate_churn_cohort(n_customers: int = 4000, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic SaaS customer cohort with realistic churn drivers."""
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 61, size=n_customers).astype(np.float64)
    monthly = np.round(rng.uniform(25.0, 220.0, size=n_customers), 2)
    tickets = rng.poisson(1.8, size=n_customers).astype(np.float64)
    decline = np.round(rng.normal(12.0, 18.0, size=n_customers), 2)
    annual = (rng.random(n_customers) < 0.42).astype(np.float64)
    autopay = (rng.random(n_customers) < 0.58).astype(np.float64)

    X = np.column_stack([tenure, monthly, tickets, decline, annual, autopay])
    logit = (
        -0.9
        - 0.045 * tenure
        + 0.008 * monthly
        + 0.48 * tickets
        + 0.032 * decline
        - 1.35 * annual
        - 0.65 * autopay
        + rng.normal(0.0, 0.35, size=n_customers)
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -25.0, 25.0)))
    y = (rng.random(n_customers) < prob).astype(np.int64)
    return X, y


def stratified_split(X: np.ndarray, y: np.ndarray, test_frac: float = 0.25, seed: int = 42) -> ChurnSplit:
    """Stratified train/test split preserving exact class balance with zero overlap."""
    rng = np.random.default_rng(seed)
    train_idx: list[int] = []
    test_idx: list[int] = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        cut = int(len(idx) * (1.0 - test_frac))
        train_idx.extend(idx[:cut].tolist())
        test_idx.extend(idx[cut:].tolist())
    return ChurnSplit(
        X_train=X[train_idx],
        y_train=y[train_idx],
        X_test=X[test_idx],
        y_test=y[test_idx],
    )


def compute_classification_metrics(y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    order = np.argsort(-probs, kind="mergesort")
    ys = y_true[order]
    n_pos = max(1, int(ys.sum()))
    n_neg = max(1, len(ys) - n_pos)
    tp = np.cumsum(ys)
    fp = np.cumsum(1 - ys)
    tpr = tp / n_pos
    fpr = fp / n_neg
    prec = tp / np.maximum(tp + fp, 1)
    _trap = getattr(np, "trapezoid", None) or getattr(np, "trapz")
    roc_auc = float(_trap(tpr, fpr))
    pr_auc = float(np.sum(np.diff(np.concatenate([[0.0], tpr])) * prec))

    brier = float(np.mean((probs - y_true) ** 2))
    preds = (probs >= threshold).astype(np.int64)
    tp_t = int(np.sum((preds == 1) & (y_true == 1)))
    fp_t = int(np.sum((preds == 1) & (y_true == 0)))
    fn_t = int(np.sum((preds == 0) & (y_true == 1)))
    f1 = (2.0 * tp_t) / max(1, 2 * tp_t + fp_t + fn_t)
    # Top-decile lift
    top_k = max(1, len(ys) // 10)
    lift_10 = float(ys[:top_k].mean() / max(1e-9, ys.mean()))
    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "brier_score": round(brier, 4),
        "f1": round(f1, 4),
        "top_decile_lift": round(lift_10, 2),
    }


def kaplan_meier_retention(tenures: np.ndarray, churned: np.ndarray, checkpoints: tuple[int, ...] = (6, 12, 24, 36)) -> dict[str, float]:
    """Computes nonparametric Kaplan-Meier survival probability at standard tenure checkpoints."""
    surv = 1.0
    out: dict[str, float] = {}
    unique_t = np.sort(np.unique(tenures))
    idx = 0
    for cp in checkpoints:
        while idx < len(unique_t) and unique_t[idx] <= cp:
            t = unique_t[idx]
            at_risk = int(np.sum(tenures >= t))
            events = int(np.sum((tenures == t) & (churned == 1)))
            if at_risk > 0:
                surv *= 1.0 - (events / at_risk)
            idx += 1
        out[f"month_{cp}"] = round(float(surv), 4)
    return out


class RegularizedChurnModel:
    """Standardized L2 logistic churn model with JSON serialization and CLV risk scoring."""

    def __init__(self, l2_reg: float = 1.5) -> None:
        self.l2_reg = l2_reg
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.weights: np.ndarray | None = None
        self.bias: float = 0.0

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> RegularizedChurnModel:
        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        self.scale = np.where(std > 1e-12, std, 1.0)
        Xs = (X - self.mean) / self.scale
        n = len(y)

        def obj(params: np.ndarray) -> tuple[float, np.ndarray]:
            w, b = params[:-1], params[-1]
            p = self._sigmoid(Xs @ w + b)
            eps = 1e-12
            loss = -float(np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
            loss += 0.5 * self.l2_reg * float(np.sum(w * w)) / n
            diff = (p - y) / n
            grad_w = Xs.T @ diff + (self.l2_reg / n) * w
            grad_b = float(np.sum(diff))
            return loss, np.concatenate([grad_w, [grad_b]])

        res = optimize.minimize(obj, np.zeros(Xs.shape[1] + 1), jac=True, method="L-BFGS-B")
        self.weights = res.x[:-1]
        self.bias = float(res.x[-1])
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        if self.mean is None or self.scale is None or self.weights is None:
            raise RuntimeError("Model not fitted")
        Xs = (X - self.mean) / self.scale
        return self._sigmoid(Xs @ self.weights + self.bias)

    def save_json(self, path: str | pathlib.Path) -> pathlib.Path:
        if self.mean is None or self.scale is None or self.weights is None:
            raise RuntimeError("Model not fitted")
        out = pathlib.Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(
            json.dumps(
                {
                    "version": "1.1.0",
                    "feature_cols": list(FEATURE_COLS),
                    "l2_reg": self.l2_reg,
                    "mean": self.mean.tolist(),
                    "scale": self.scale.tolist(),
                    "weights": self.weights.tolist(),
                    "bias": self.bias,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_json(cls, path: str | pathlib.Path) -> RegularizedChurnModel:
        d = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
        m = cls(l2_reg=float(d["l2_reg"]))
        m.mean = np.array(d["mean"], dtype=np.float64)
        m.scale = np.array(d["scale"], dtype=np.float64)
        m.weights = np.array(d["weights"], dtype=np.float64)
        m.bias = float(d["bias"])
        return m


def run_churn_benchmark(n_customers: int = 4000, seed: int = 42, save_model_path: str | None = None) -> dict[str, Any]:
    X, y = generate_churn_cohort(n_customers=n_customers, seed=seed)
    sp = stratified_split(X, y, test_frac=0.25, seed=seed)

    # Baseline: Short-tenure heuristic risk score
    tenure_scores = 1.0 - (sp.X_test[:, 0] / 61.0)
    base_metrics = compute_classification_metrics(sp.y_test, tenure_scores, threshold=0.75)

    # Main Model: Standardized L2 Logistic Regression
    model = RegularizedChurnModel(l2_reg=1.5).fit(sp.X_train, sp.y_train)
    probs = model.predict_proba(sp.X_test)
    model_metrics = compute_classification_metrics(sp.y_test, probs, threshold=0.5)

    # Expected retention campaign ROI on top 20% highest-risk customers (assuming 25% save rate & $35 offer cost)
    top_n = max(1, len(probs) // 5)
    top_idx = np.argsort(-probs)[:top_n]
    saved_clv = float(np.sum(probs[top_idx] * 0.25 * (sp.X_test[top_idx, 1] * 12.0)))
    campaign_cost = float(top_n * 35.0)
    net_roi_pct = ((saved_clv - campaign_cost) / max(campaign_cost, 1.0)) * 100.0

    km = kaplan_meier_retention(X[:, 0], y)
    if save_model_path:
        model.save_json(save_model_path)

    return {
        "cohort_size": n_customers,
        "churn_rate": round(float(y.mean()), 4),
        "tenure_baseline": base_metrics,
        "regularized_logistic": model_metrics,
        "kaplan_meier_survival": km,
        "retention_campaign_top20": {
            "targeted_customers": top_n,
            "expected_saved_arr_usd": round(saved_clv, 2),
            "campaign_cost_usd": round(campaign_cost, 2),
            "expected_roi_pct": round(net_roi_pct, 1),
        },
    }
