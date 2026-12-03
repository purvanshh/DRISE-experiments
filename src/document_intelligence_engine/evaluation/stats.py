"""Statistical tests for experiment comparisons."""

from __future__ import annotations

import math


def mcnemar_test(correct_a: list[bool], correct_b: list[bool]) -> dict[str, float | int]:
    """Exact (binomial) McNemar test on per-document correctness."""

    if len(correct_a) != len(correct_b):
        raise ValueError("McNemar inputs must be aligned and equal in length.")

    a_only = sum(1 for left, right in zip(correct_a, correct_b, strict=False) if left and not right)
    b_only = sum(1 for left, right in zip(correct_a, correct_b, strict=False) if not left and right)
    discordant = a_only + b_only
    if discordant == 0:
        # Systems agree on every document: no evidence of a difference.
        # (statsmodels returns statistic=inf, p=0 here, i.e. "significant".)
        return {"a_only": 0, "b_only": 0, "statistic": 0.0, "p_value": 1.0}

    # Exact McNemar: two-sided binomial test on the discordant pairs. Appropriate
    # for the small discordant counts typical of ablations (< 25 pairs).
    statistic = float(min(a_only, b_only))
    tail = sum(math.comb(discordant, k) for k in range(int(statistic) + 1)) / 2**discordant
    p_value = min(1.0, 2.0 * tail)

    return {
        "a_only": a_only,
        "b_only": b_only,
        "statistic": round(statistic, 6),
        "p_value": round(float(p_value), 6),
    }
