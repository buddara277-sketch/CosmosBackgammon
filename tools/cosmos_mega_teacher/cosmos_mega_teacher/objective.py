"""Framework-independent pairwise-ranking objective helpers."""
from __future__ import annotations

import math
from collections.abc import Iterable


def softplus(value: float) -> float:
    """Numerically stable scalar softplus."""
    if not math.isfinite(value):
        raise ValueError("softplus input must be finite")
    return max(value, 0.0) + math.log1p(math.exp(-abs(value)))


def pairwise_logistic_loss(preferred_score: float, other_score: float) -> float:
    """Loss is softplus(-(preferred - other)); lower is better."""
    if not math.isfinite(preferred_score) or not math.isfinite(other_score):
        raise ValueError("candidate scores must be finite")
    return softplus(other_score - preferred_score)


def mean_pairwise_logistic_loss(pairs: Iterable[tuple[float, float]]) -> float:
    values = tuple(pairwise_logistic_loss(preferred, other) for preferred, other in pairs)
    if not values:
        raise ValueError("at least one score pair is required")
    return math.fsum(values) / len(values)
