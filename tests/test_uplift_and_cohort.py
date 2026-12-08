from src.domain_extensions.cohort_matrix import build_cohort_retention
from src.domain_extensions.uplift_ranker import RetentionTarget, UpliftRetentionRanker


def test_uplift_ranker_respects_budget():
    targets = [
        RetentionTarget("c1", 0.30, 500.0, 20.0),
        RetentionTarget("c2", 0.02, 100.0, 20.0),  # negative ROI
        RetentionTarget("c3", 0.25, 400.0, 25.0),
    ]
    selected = UpliftRetentionRanker.select_targets(targets, budget=30.0)
    assert [t.customer_id for t in selected] == ["c1"]


def test_cohort_retention_matrix():
    mat = build_cohort_retention([("2026-01", 0, True), ("2026-01", 0, True), ("2026-01", 1, True), ("2026-01", 1, False)])
    assert mat["2026-01"][0] == 1.0
    assert mat["2026-01"][1] == 0.5
