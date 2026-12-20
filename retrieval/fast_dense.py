"""Contiguous float32 BLAS-vectorized dense search with ACL pre-filtering.

Replaces per-chunk cosine loops with a single L2-normalized float32 matrix multiply
over pre-filtered chunk indices and O(N) `np.argpartition` top-K selection.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True, slots=True)
class DenseHit:
    chunk_idx: int
    score: float


def normalize_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    """L2-normalize rows of a 2D float32 embedding matrix safely (no div-by-zero)."""
    arr = np.ascontiguousarray(matrix, dtype=np.float32)
    if arr.size == 0:
        return arr
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, np.float32(1.0))
    return np.ascontiguousarray(arr / norms, dtype=np.float32)


def normalize_vector(vec: NDArray[np.float32]) -> NDArray[np.float32]:
    """L2-normalize a 1D float32 query vector."""
    arr = np.asarray(vec, dtype=np.float32).ravel()
    norm = float(np.linalg.norm(arr))
    if norm > 1e-12:
        return arr / np.float32(norm)
    return arr


class FastPreFilteredDenseIndex:
    """Contiguous L2-normalized embedding matrix supporting strict pre-filtered top-K."""

    def __init__(self) -> None:
        self._matrix: NDArray[np.float32] = np.empty((0, 0), dtype=np.float32)

    @property
    def num_chunks(self) -> int:
        return int(self._matrix.shape[0])

    def build(self, embeddings: NDArray[np.float32]) -> None:
        if embeddings.size == 0:
            self._matrix = np.empty((0, 0), dtype=np.float32)
            return
        if embeddings.ndim != 2:
            raise ValueError(f"embeddings must be 2D, got shape {embeddings.shape}")
        self._matrix = normalize_rows(embeddings)

    def search_prefiltered(
        self,
        query_vec: NDArray[np.float32],
        allowed_mask: NDArray[np.bool_],
        *,
        k: int = 50,
    ) -> list[DenseHit]:
        """Compute exact cosine similarity ONLY over chunks where `allowed_mask` is True."""
        n = self.num_chunks
        if n == 0 or k <= 0:
            return []
        if allowed_mask.shape != (n,) or allowed_mask.dtype != np.bool_:
            raise ValueError(f"allowed_mask must have shape ({n},) and dtype bool")

        allowed_indices = np.flatnonzero(allowed_mask)
        if allowed_indices.size == 0:
            return []

        q = normalize_vector(query_vec)
        if q.shape[0] != self._matrix.shape[1]:
            raise ValueError(f"query_vec dim {q.shape[0]} != matrix dim {self._matrix.shape[1]}")
        if allowed_indices.size == n:
            # Fast path when caller can read all chunks in tenant (avoids fancy-index copy)
            sims = self._matrix @ q
            idx_pool = np.arange(n, dtype=np.int32)
        else:
            sims = self._matrix[allowed_indices] @ q
            idx_pool = allowed_indices.astype(np.int32, copy=False)

        positive = np.flatnonzero(sims > 0.0)
        if positive.size == 0:
            return []
        sims = sims[positive]
        idx_pool = idx_pool[positive]

        m = int(sims.size)
        if m > k:
            top_local = np.argpartition(sims, -k)[-k:]
            top_idx = idx_pool[top_local]
            top_scores = sims[top_local]
        else:
            top_idx = idx_pool
            top_scores = sims

        order = np.argsort(-top_scores, kind="stable")
        return [
            DenseHit(chunk_idx=int(top_idx[i]), score=float(top_scores[i]))
            for i in order
        ]
