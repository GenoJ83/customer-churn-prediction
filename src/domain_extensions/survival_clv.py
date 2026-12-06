from typing import Dict, List, Sequence, Tuple


class KaplanMeierEstimator:
    """Non-parametric Kaplan-Meier survival function estimator supporting right-censoring."""

    def fit(self, durations: Sequence[int], events: Sequence[int]) -> List[Tuple[int, float]]:
        if len(durations) != len(events) or not durations:
            raise ValueError("durations and events must be non-empty and equal length")
        unique_times = sorted(set(durations))
        n_at_risk = len(durations)
        survival = 1.0
        curve: List[Tuple[int, float]] = []
        for t in unique_times:
            d_t = sum(1 for dur, ev in zip(durations, events) if dur == t and ev == 1)
            c_t = sum(1 for dur, ev in zip(durations, events) if dur == t and ev == 0)
            if n_at_risk > 0:
                survival *= 1.0 - (d_t / n_at_risk)
            curve.append((t, round(survival, 6)))
            n_at_risk -= d_t + c_t
        return curve


class CLVCalculator:
    """Computes discounted expected Customer Lifetime Value from churn probability."""

    @staticmethod
    def expected_clv(monthly_margin: float, monthly_churn_prob: float, discount_rate: float = 0.01, horizon: int = 24) -> float:
        retention = max(0.0, min(1.0, 1.0 - monthly_churn_prob))
        total = 0.0
        for m in range(1, horizon + 1):
            total += monthly_margin * (retention ** m) / ((1.0 + discount_rate) ** m)
        return round(total, 2)
