from dataclasses import dataclass
from typing import List, Sequence


@dataclass
class RetentionTarget:
    customer_id: str
    uplift_prob: float
    expected_clv: float
    offer_cost: float

    @property
    def expected_net_value(self) -> float:
        return round(self.uplift_prob * self.expected_clv - self.offer_cost, 2)


class UpliftRetentionRanker:
    """Ranks customers by expected net retention ROI within campaign budget."""

    @staticmethod
    def select_targets(targets: Sequence[RetentionTarget], budget: float) -> List[RetentionTarget]:
        profitable = [t for t in targets if t.expected_net_value > 0]
        ranked = sorted(profitable, key=lambda t: t.expected_net_value / max(t.offer_cost, 1e-6), reverse=True)
        chosen: List[RetentionTarget] = []
        spent = 0.0
        for t in ranked:
            if spent + t.offer_cost <= budget:
                chosen.append(t)
                spent += t.offer_cost
        return chosen
