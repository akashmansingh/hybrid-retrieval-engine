"""High-speed vectorized inverted-index BM25 with strict ACL pre-filtering.

Why this cuts hybrid latency dramatically:
- Replaces O(N_docs * N_terms) Python-loop scoring with compact posting lists
  (`term -> (chunk_indices_int32, tf_float32)`) and NumPy vectorized scatter-add.
- Preserves the non-negotiable security invariant: IDF and average document length
  (`avgdl`) are computed STRICTLY over the caller's readable chunk mask (pre-filter,
  never post-filter), so unauthorized documents never influence BM25 statistics.
"""

from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass
from typing import Sequence

import numpy as np
from numpy.typing import NDArray

from retrieval.text import content_tokens, tokenize as _shared_tokenize


def tokenize(text: str, *, max_terms: int | None = None) -> list[str]:
    """Deterministic lowercase alphanumeric tokenizer reusing `retrieval.text`."""
    tokens = _shared_tokenize(text)
    if max_terms is not None and len(tokens) > max_terms:
        return tokens[:max_terms]
    return tokens


@dataclass(frozen=True, slots=True)
class BM25Hit:
    chunk_idx: int
    score: float


class FastPreFilteredBM25:
    """Per-tenant inverted-index BM25 store optimized for sub-5ms pre-filtered queries."""

    def __init__(self, *, k1: float = 1.5, b: float = 0.75) -> None:
        self.k1 = k1
        self.b = b
        self._doc_lengths: NDArray[np.float32] = np.empty(0, dtype=np.float32)
        self._postings: dict[str, tuple[NDArray[np.int32], NDArray[np.float32]]] = {}
        self._num_chunks: int = 0

    @property
    def num_chunks(self) -> int:
        return self._num_chunks

    def build(self, chunk_texts: Sequence[str]) -> None:
        """Build contiguous NumPy posting arrays from a tenant's chunk texts."""
        n = len(chunk_texts)
        self._num_chunks = n
        if n == 0:
            self._doc_lengths = np.empty(0, dtype=np.float32)
            self._postings = {}
            return

        lengths = np.empty(n, dtype=np.float32)
        raw_indices: dict[str, list[int]] = {}
        raw_tfs: dict[str, list[float]] = {}

        for idx, text in enumerate(chunk_texts):
            toks = tokenize(text)
            lengths[idx] = float(len(toks))
            if not toks:
                continue
            counts = Counter(toks)
            for term, tf in counts.items():
                if term not in raw_indices:
                    raw_indices[term] = [idx]
                    raw_tfs[term] = [float(tf)]
                else:
                    raw_indices[term].append(idx)
                    raw_tfs[term].append(float(tf))

        self._doc_lengths = lengths
        self._postings = {
            term: (
                np.asarray(idxs, dtype=np.int32),
                np.asarray(raw_tfs[term], dtype=np.float32),
            )
            for term, idxs in raw_indices.items()
        }

    def score_prefiltered(
        self,
        query: str,
        allowed_mask: NDArray[np.bool_],
        *,
        k: int = 50,
        max_query_terms: int = 32,
    ) -> list[BM25Hit]:
        """Score query terms strictly over `allowed_mask == True` chunks.

        BM25 IDF and `avgdl` are computed ONLY over authorized chunks, guaranteeing
        zero side-channel leakage from locked documents in the same tenant.
        """
        if self._num_chunks == 0 or k <= 0:
            return []
        if allowed_mask.shape != (self._num_chunks,) or allowed_mask.dtype != np.bool_:
            raise ValueError(f"allowed_mask must have shape ({self._num_chunks},) and dtype bool")

        n_allowed = int(np.count_nonzero(allowed_mask))
        if n_allowed == 0:
            return []

        q_terms = list(dict.fromkeys(content_tokens(query)))[:max_query_terms]
        if not q_terms:
            return []

        allowed_lengths = self._doc_lengths[allowed_mask]
        avgdl = float(allowed_lengths.mean())
        if avgdl <= 0.0:
            avgdl = 1.0

        scores = np.zeros(self._num_chunks, dtype=np.float32)
        touched_any = False
        k1 = self.k1
        b = self.b
        one_minus_b = 1.0 - b
        b_over_avgdl = b / avgdl

        for term in q_terms:
            posting = self._postings.get(term)
            if posting is None:
                continue
            p_idx, p_tf = posting
            # Pre-filter posting list to authorized chunks ONLY before computing df/IDF.
            valid = allowed_mask[p_idx]
            if not np.any(valid):
                continue
            v_idx = p_idx[valid]
            v_tf = p_tf[valid]

            df = int(v_idx.size)
            idf = math.log(1.0 + (n_allowed - df + 0.5) / (df + 0.5))
            dl = self._doc_lengths[v_idx]
            denom = v_tf + k1 * (one_minus_b + b_over_avgdl * dl)
            scores[v_idx] += np.float32(idf) * ((v_tf * (k1 + 1.0)) / denom)
            touched_any = True

        if not touched_any:
            return []

        positive_idx = np.flatnonzero(scores > 0.0)
        if positive_idx.size == 0:
            return []

        pos_scores = scores[positive_idx]
        if positive_idx.size > k:
            top_local = np.argpartition(pos_scores, -k)[-k:]
            top_idx = positive_idx[top_local]
            top_scores = pos_scores[top_local]
        else:
            top_idx = positive_idx
            top_scores = pos_scores

        order = np.argsort(-top_scores, kind="stable")
        return [
            BM25Hit(chunk_idx=int(top_idx[i]), score=float(top_scores[i]))
            for i in order
        ]
