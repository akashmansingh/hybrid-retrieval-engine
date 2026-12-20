"""Retrieval metrics and statistics. Pure functions: no I/O, no global state."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np


def _relevant(gains: Mapping[str, float]) -> set[str]:
    return {doc for doc, gain in gains.items() if gain > 0}


def recall_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int) -> float:
    """Fraction of relevant documents found in the top k. 0.0 if the query has no relevant documents."""
    relevant = _relevant(gains)
    if not relevant:
        return 0.0
    return len(relevant & set(ranked[:k])) / len(relevant)


def reciprocal_rank(ranked: Sequence[str], gains: Mapping[str, float], k: int = 10) -> float:
    relevant = _relevant(gains)
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(ranked: Sequence[str], gains: Mapping[str, float], k: int = 10) -> float:
    """nDCG with linear gain: gain / log2(rank + 1). Duplicate doc IDs count at first occurrence only."""
    seen: set[str] = set()
    dcg = 0.0
    for rank, doc in enumerate(ranked[:k], start=1):
        if doc in seen:
            continue
        seen.add(doc)
        dcg += gains.get(doc, 0.0) / math.log2(rank + 1)
    ideal = sorted((g for g in gains.values() if g > 0), reverse=True)[:k]
    idcg = sum(g / math.log2(rank + 1) for rank, g in enumerate(ideal, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def percentile(values: Sequence[float], q: float) -> float:
    """q in [0, 100], linear interpolation between order statistics."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    return float(np.percentile(np.asarray(values, dtype=float), q))


def bootstrap_ci(
    values: Sequence[float], n_boot: int = 1000, alpha: float = 0.05, seed: int = 0
) -> tuple[float, float, float]:
    """(mean, lower, upper) percentile bootstrap confidence interval over queries."""
    if not len(values):
        raise ValueError("bootstrap of an empty sequence")
    if isinstance(n_boot, bool) or n_boot < 1:
        raise ValueError("n_boot must be >= 1")
    if not (0.0 < alpha < 1.0):
        raise ValueError("alpha must be strictly between 0 and 1")
    arr = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(arr.mean()), float(lo), float(hi)


def paired_comparison(
    a: Sequence[float], b: Sequence[float], n_boot: int = 1000, n_perm: int = 10_000, seed: int = 0
) -> dict[str, float]:
    """Compare two systems scored on the same queries (b minus a).

    Returns the mean difference, a bootstrap 95% CI for it, and a two-sided p-value from a paired
    sign-flip permutation test (under the null, each query's difference is equally likely to be + or -).
    """
    if len(a) != len(b) or not len(a):
        raise ValueError("need two equal-length, non-empty score lists")
    diff = np.asarray(b, dtype=float) - np.asarray(a, dtype=float)
    mean_diff, lo, hi = bootstrap_ci(diff, n_boot=n_boot, seed=seed)

    rng = np.random.default_rng(seed + 1)
    signs = rng.choice([-1.0, 1.0], size=(n_perm, len(diff)))
    null_means = (signs * diff).mean(axis=1)
    observed = abs(mean_diff)
    # +1 correction: the observed arrangement is itself one of the possible permutations.
    p_value = (np.sum(np.abs(null_means) >= observed - 1e-12) + 1) / (n_perm + 1)
    return {"mean_diff": mean_diff, "ci_low": lo, "ci_high": hi, "p_value": float(p_value)}
