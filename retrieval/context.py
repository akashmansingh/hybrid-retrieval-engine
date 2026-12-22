"""Context selection: drop near-duplicate chunks, then keep the top k."""

from __future__ import annotations

from collections.abc import Sequence

from retrieval.models import Chunk


def _jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def select_context(
    scored: Sequence[tuple[Chunk, float]], k: int, dup_threshold: float = 0.95
) -> list[tuple[Chunk, float]]:
    """Keep order, skip a chunk whose term set is at least `dup_threshold` similar to one already kept."""
    if k <= 0:
        return []
    kept: list[tuple[Chunk, float]] = []
    for chunk, score in scored:
        if any(_jaccard(chunk.terms, other.terms) >= dup_threshold for other, _ in kept):
            continue
        kept.append((chunk, score))
        if len(kept) == k:
            break
    return kept
