from src.domain_extensions.survival_clv import CLVCalculator, KaplanMeierEstimator


def test_kaplan_meier_curve():
    km = KaplanMeierEstimator()
    curve = km.fit([1, 2, 2, 3, 4], [1, 1, 0, 1, 0])
    assert curve[0] == (1, 0.8)
    assert curve[1][1] < curve[0][1]
    assert curve[-1][1] > 0.0


def test_clv_decreases_with_higher_churn():
    low_churn = CLVCalculator.expected_clv(50.0, 0.03)
    high_churn = CLVCalculator.expected_clv(50.0, 0.25)
    assert low_churn > high_churn > 0.0
