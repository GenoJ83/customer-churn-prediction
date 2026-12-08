def assign_risk_tier(churn_prob: float) -> str:
    if churn_prob >= 0.70:
        return "CRITICAL"
    if churn_prob >= 0.40:
        return "ELEVATED"
    if churn_prob >= 0.15:
        return "MODERATE"
    return "LOW"
