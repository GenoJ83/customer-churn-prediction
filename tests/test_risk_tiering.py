from src.domain_extensions.risk_tiering import assign_risk_tier


def test_risk_tiers():
    assert assign_risk_tier(0.85) == "CRITICAL"
    assert assign_risk_tier(0.45) == "ELEVATED"
    assert assign_risk_tier(0.20) == "MODERATE"
    assert assign_risk_tier(0.05) == "LOW"
