from collections import defaultdict
from typing import Dict, Sequence, Tuple


def build_cohort_retention(records: Sequence[Tuple[str, int, bool]]) -> Dict[str, Dict[int, float]]:
    """Builds cohort -> period -> active retention rate from (cohort, period, is_active) tuples."""
    counts: Dict[str, Dict[int, Tuple[int, int]]] = defaultdict(lambda: defaultdict(lambda: (0, 0)))
    for cohort, period, active in records:
        tot, act = counts[cohort][period]
        counts[cohort][period] = (tot + 1, act + int(bool(active)))
    return {
        c: {p: round(act / tot, 4) for p, (tot, act) in sorted(periods.items())}
        for c, periods in sorted(counts.items())
    }
