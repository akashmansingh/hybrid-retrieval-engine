"""BM25 over chunks that are already pre-filtered.

Corpus statistics (document frequency, average length) are computed from the chunks passed in, which are
only the ones the caller may read. Scores therefore never depend on documents the caller cannot see.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

from retrieval.models import Chunk


def bm25_search(
    query_tokens: Sequence[str],
    chunks: Sequence[Chunk],
    k: int,
    k1: float = 1.5,
    b: float = 0.75,
) -> list[tuple[Chunk, float]]:
    terms = sorted(set(query_tokens))
    if not chunks or not terms or k <= 0:
        return []
    n = len(chunks)
    avgdl = sum(c.length for c in chunks) / n or 1.0
    idf = {}
    for term in terms:
        df = sum(1 for c in chunks if term in c.tf)
        idf[term] = math.log(1.0 + (n - df + 0.5) / (df + 0.5))

    scored: list[tuple[Chunk, float]] = []
    for c in chunks:
        score = 0.0
        norm = k1 * (1.0 - b + b * c.length / avgdl)
        for term in terms:
            f = c.tf.get(term, 0)
            if f:
                score += idf[term] * f * (k1 + 1.0) / (f + norm)
        if score > 0:
            scored.append((c, score))
    scored.sort(key=lambda cs: (-cs[1], cs[0].chunk_id))
    return scored[:k]
