"""Ranking metrics over evidence IDs and small-sample uncertainty.

A ranking is a list with one entry per retrieved chunk: the evidence ID it contains, a list of IDs when it
contains several, or anything else (no relevant evidence). An evidence item counts once, at the first rank that
contains it. Cases without positive judgments return None and stay out of retrieval denominators (they are scored
by refusal metrics instead); empty retrieval scores 0.
"""

from __future__ import annotations

import math


def _labels(entry) -> list[str]:
    if entry is None:
        return []
    if isinstance(entry, (list, tuple, set, frozenset)):
        return [str(item) for item in entry]
    return [str(entry)]


def ranking_metrics(retrieved: list, relevance: dict[str, int], k: int) -> dict[str, float] | None:
    if k < 1:
        raise ValueError("k must be positive")
    positives = {evidence: grade for evidence, grade in relevance.items() if grade > 0}
    if not positives:
        return None
    seen: set[str] = set()
    dcg = 0.0
    first_rank = None
    for rank, entry in enumerate(list(retrieved)[:k], start=1):
        new = [label for label in dict.fromkeys(_labels(entry)) if label in positives and label not in seen]
        if new and first_rank is None:
            first_rank = rank
        for label in new:
            dcg += (2 ** positives[label] - 1) / math.log2(rank + 1)
        seen.update(new)
    ideal_grades = sorted(positives.values(), reverse=True)[:k]
    ideal = sum((2**grade - 1) / math.log2(index + 2) for index, grade in enumerate(ideal_grades))
    return {
        "recall": len(seen) / len(positives),
        "hit": 1.0 if seen else 0.0,
        "mrr": 1.0 / first_rank if first_rank else 0.0,
        "ndcg": dcg / ideal if ideal else 0.0,
        "full_coverage": 1.0 if len(seen) == len(positives) else 0.0,
    }


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float | None, float | None]:
    """95% Wilson score interval for a proportion; (None, None) without observations."""
    if total <= 0:
        return None, None
    proportion = successes / total
    denominator = 1 + z * z / total
    centre = (proportion + z * z / (2 * total)) / denominator
    margin = z * math.sqrt(proportion * (1 - proportion) / total + z * z / (4 * total * total)) / denominator
    return max(0.0, centre - margin), min(1.0, centre + margin)


def proportion(successes: int, total: int) -> dict:
    low, high = wilson_interval(successes, total)
    return {
        "numerator": successes,
        "denominator": total,
        "rate": successes / total if total else None,
        "ci95": [low, high],
    }


def mean_metric(values: list[float]) -> dict:
    """Macro mean of per-case values (each in [0, 1]); numerator is the summed value."""
    total = len(values)
    return {"numerator": round(sum(values), 6), "denominator": total, "rate": sum(values) / total if total else None}


def percentile(values: list[float], quantile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    low, high = math.floor(position), math.ceil(position)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def sign_test(better: list[float], worse: list[float]) -> dict:
    """Paired two-sided sign test on per-case values (ties dropped): is `better` really better than `worse`?"""
    wins = sum(a > b for a, b in zip(better, worse, strict=True))
    losses = sum(a < b for a, b in zip(better, worse, strict=True))
    n = wins + losses
    if n == 0:
        return {"wins": 0, "losses": 0, "p_value": 1.0}
    tail = sum(math.comb(n, i) for i in range(min(wins, losses) + 1)) / 2**n
    return {"wins": wins, "losses": losses, "p_value": min(1.0, 2 * tail)}
