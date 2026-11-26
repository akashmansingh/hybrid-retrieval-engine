"""Dense (vector) search over chunks that are already pre-filtered."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from retrieval.models import Chunk


def dense_search(query_vec: np.ndarray, chunks: Sequence[Chunk], k: int) -> list[tuple[Chunk, float]]:
    """Top-k by cosine similarity (vectors are unit length). Zero or negative similarity is dropped."""
    if not chunks or k <= 0:
        return []
    sims = np.stack([c.vector for c in chunks]) @ query_vec
    order = np.argsort(-sims, kind="stable")[:k]
    return [(chunks[i], float(sims[i])) for i in order if sims[i] > 0]
