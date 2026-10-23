"""Statistics for cluster-level review decisions."""

from __future__ import annotations

import math


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion k/n."""
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, centre - half), min(1.0, centre + half)


def purity_decision(n_agree: int, n_reviewed: int, accept_lower: float = 0.85, reject_upper: float = 0.6) -> str:
    """accept: lower CI bound >= accept_lower; split: upper bound < reject_upper; else: review more."""
    lo, hi = wilson_interval(n_agree, n_reviewed)
    if lo >= accept_lower:
        return "accept"
    if hi < reject_upper:
        return "split"
    return "more"


def n_for_lower_bound(p_true: float, target_lower: float, z: float = 1.96, n_max: int = 500) -> int | None:
    """Smallest n such that an all-agreeing-at-rate-p sample would clear ``target_lower`` (planning aid)."""
    for n in range(1, n_max + 1):
        if wilson_interval(round(p_true * n), n, z)[0] >= target_lower:
            return n
    return None
