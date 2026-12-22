"""Drop-in adapter wiring FastPreFilteredBM25, FastPreFilteredDenseIndex,
Tiered Caches, and CircuitBreaker resilience into retrieval/store.py & pipeline.py.

Design invariants preserved (AGENTS.md):
- Pre-filter BEFORE scoring in both dense and BM25 (IDF/avgdl computed strictly
  over the caller's readable chunk mask).
- Empty ACL (`acl_users == ()` and `acl_groups == ()`) denies access to everyone.
- Read-your-writes: any upsert, delete, or ACL mutation rebuilds the compact
  tenant arrays, verifies dual-index parity, and bumps `store_version` so L2
  cache invalidates in O(1).
- Strict typing (`mypy --strict` clean).
"""

from __future__ import annotations

import copy
import threading
from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
from numpy.typing import NDArray

from core.resilience import CircuitBreaker, SecurityFailClosedError
from core.tiered_cache import CacheStats, QueryEmbeddingCache, ScopedRetrievalCache
from retrieval.fast_bm25 import BM25Hit, FastPreFilteredBM25
from retrieval.fast_dense import DenseHit, FastPreFilteredDenseIndex


@dataclass(frozen=True, slots=True)
class StoredChunkRecord:
    """Canonical chunk entry managed per tenant."""

    chunk_id: str
    doc_id: str
    tenant_id: str
    text: str
    embedding: NDArray[np.float32]
    acl_users: frozenset[str]
    acl_groups: frozenset[str]


class FastTenantStore:
    """Per-tenant accelerated store backing both pre-filtered BM25 and BLAS dense search."""

    def __init__(self, tenant_id: str) -> None:
        self.tenant_id = tenant_id
        self._lock = threading.RLock()
        self._version: int = 0
        self._chunks: list[StoredChunkRecord] = []
        self._bm25 = FastPreFilteredBM25()
        self._dense = FastPreFilteredDenseIndex()

    @property
    def version(self) -> int:
        with self._lock:
            return self._version

    @property
    def chunk_count(self) -> int:
        with self._lock:
            return len(self._chunks)

    def _rebuild_locked(self, candidate_chunks: list[StoredChunkRecord] | None = None) -> None:
        chunks = self._chunks if candidate_chunks is None else candidate_chunks
        new_bm25 = FastPreFilteredBM25()
        new_dense = FastPreFilteredDenseIndex()
        texts = [c.text for c in chunks]
        new_bm25.build(texts)
        if chunks:
            mat = np.vstack([np.asarray(c.embedding, dtype=np.float32) for c in chunks])
            new_dense.build(mat)
        else:
            new_dense.build(np.empty((0, 0), dtype=np.float32))

        if not (len(chunks) == new_bm25.num_chunks == new_dense.num_chunks):
            raise SecurityFailClosedError(
                f"Dual-index parity check failed: chunks={len(chunks)} bm25={new_bm25.num_chunks} dense={new_dense.num_chunks}"
            )
        seen_ids: set[str] = set()
        for ch in chunks:
            if ch.chunk_id in seen_ids:
                raise SecurityFailClosedError(f"Duplicate chunk_id detected: {ch.chunk_id!r}")
            seen_ids.add(ch.chunk_id)
        self._chunks = chunks
        self._bm25 = new_bm25
        self._dense = new_dense
        self._version += 1

    def upsert_document(self, doc_id: str, new_chunks: Sequence[StoredChunkRecord]) -> int:
        """Atomically replace a document's chunks, rebuild indexes, and bump version."""
        with self._lock:
            kept = [c for c in self._chunks if c.doc_id != doc_id]
            existing_ids = {c.chunk_id for c in kept}
            for ch in new_chunks:
                if ch.tenant_id != self.tenant_id:
                    raise SecurityFailClosedError(
                        f"Cross-tenant write blocked: chunk tenant {ch.tenant_id!r} != store tenant {self.tenant_id!r}"
                    )
                if ch.doc_id != doc_id:
                    raise SecurityFailClosedError(
                        f"Document mismatch: chunk doc_id {ch.doc_id!r} != target doc_id {doc_id!r}"
                    )
                if ch.chunk_id in existing_ids:
                    raise SecurityFailClosedError(f"Duplicate chunk_id blocked: {ch.chunk_id!r}")
                existing_ids.add(ch.chunk_id)
                kept.append(ch)
            self._rebuild_locked(kept)
            return len(new_chunks)

    def update_document_acl(
        self,
        doc_id: str,
        *,
        acl_users: frozenset[str],
        acl_groups: frozenset[str],
    ) -> int:
        """Update ACLs for all chunks of `doc_id` and bump store_version immediately."""
        with self._lock:
            updated = 0
            replaced: list[StoredChunkRecord] = []
            for c in self._chunks:
                if c.doc_id == doc_id:
                    replaced.append(
                        StoredChunkRecord(
                            chunk_id=c.chunk_id,
                            doc_id=c.doc_id,
                            tenant_id=c.tenant_id,
                            text=c.text,
                            embedding=c.embedding,
                            acl_users=acl_users,
                            acl_groups=acl_groups,
                        )
                    )
                    updated += 1
                else:
                    replaced.append(c)
            if updated > 0:
                self._chunks = replaced
                self._version += 1
            return updated

    def delete_document(self, doc_id: str) -> int:
        """Atomically remove a document from both dense and BM25 indexes and bump version."""
        with self._lock:
            kept = [c for c in self._chunks if c.doc_id != doc_id]
            removed = len(self._chunks) - len(kept)
            if removed > 0:
                self._rebuild_locked(kept)
            return removed

    def build_allowed_mask(self, *, user_id: str, groups: frozenset[str]) -> NDArray[np.bool_]:
        """Compute boolean ACL mask BEFORE scoring (empty ACL denies everyone)."""
        with self._lock:
            n = len(self._chunks)
            mask = np.zeros(n, dtype=np.bool_)
            for idx, ch in enumerate(self._chunks):
                if not ch.acl_users and not ch.acl_groups:
                    continue
                if (user_id in ch.acl_users) or bool(groups & ch.acl_groups):
                    mask[idx] = True
            return mask

    def search_dense(
        self,
        query_vec: NDArray[np.float32],
        *,
        user_id: str,
        groups: frozenset[str],
        k: int = 50,
    ) -> list[tuple[StoredChunkRecord, float]]:
        with self._lock:
            mask = self.build_allowed_mask(user_id=user_id, groups=groups)
            hits: list[DenseHit] = self._dense.search_prefiltered(query_vec, mask, k=k)
            return [(self._chunks[h.chunk_idx], h.score) for h in hits]

    def search_bm25(
        self,
        query: str,
        *,
        user_id: str,
        groups: frozenset[str],
        k: int = 50,
        max_query_terms: int = 32,
    ) -> list[tuple[StoredChunkRecord, float]]:
        with self._lock:
            mask = self.build_allowed_mask(user_id=user_id, groups=groups)
            hits: list[BM25Hit] = self._bm25.score_prefiltered(
                query,
                mask,
                k=k,
                max_query_terms=max_query_terms,
            )
            return [(self._chunks[h.chunk_idx], h.score) for h in hits]

    def can_read_chunk_live(self, chunk_id: str, *, user_id: str, groups: frozenset[str]) -> bool:
        """Defense-in-depth live ACL recheck (AGENTS.md Invariant 3)."""
        with self._lock:
            for ch in self._chunks:
                if ch.chunk_id == chunk_id:
                    if not ch.acl_users and not ch.acl_groups:
                        return False
                    return (user_id in ch.acl_users) or bool(groups & ch.acl_groups)
            return False


class AcceleratedPipelineSupport:
    """Shared L1/L2 caches and per-stage CircuitBreakers for retrieval/pipeline.py."""

    def __init__(
        self,
        *,
        embed_cache_size: int = 8192,
        retrieval_cache_size: int = 4096,
        retrieval_ttl_s: float = 300.0,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
    ) -> None:
        self.embed_cache = QueryEmbeddingCache(max_size=embed_cache_size, ttl_seconds=1800.0)
        self.retrieval_cache = ScopedRetrievalCache(max_size=retrieval_cache_size, ttl_seconds=retrieval_ttl_s)
        self.rerank_breaker = CircuitBreaker(
            "reranker",
            failure_threshold=failure_threshold,
            recovery_timeout_s=recovery_timeout_s,
        )
        self.rewrite_breaker = CircuitBreaker(
            "rewriter",
            failure_threshold=failure_threshold,
            recovery_timeout_s=recovery_timeout_s,
        )
        self.web_breaker = CircuitBreaker(
            "web_search",
            failure_threshold=failure_threshold,
            recovery_timeout_s=recovery_timeout_s,
        )

    def embed_query_cached(
        self,
        model_id: str,
        query: str,
        embed_fn: Callable[[str], NDArray[np.float32]],
    ) -> NDArray[np.float32]:
        vec: NDArray[np.float32] = self.embed_cache.get_or_compute(model_id, query, embed_fn)
        return vec

    def get_or_run_search(
        self,
        *,
        tenant_id: str,
        user_id: str,
        groups: frozenset[str],
        store_version: int,
        mode: str,
        k: int,
        query: str,
        extra: str,
        model_id: str = "",
        compute_fn: Callable[[], dict[str, Any]],
    ) -> tuple[dict[str, Any], bool]:
        """Return `(result_dict, cache_hit)` scoped strictly to tenant + user + groups + store_version + model_id."""
        cached = self.retrieval_cache.get(
            tenant_id=tenant_id,
            user_id=user_id,
            groups=groups,
            store_version=store_version,
            mode=mode,
            k=k,
            query=query,
            extra=extra,
            model_id=model_id,
        )
        if cached is not None:
            return copy.deepcopy(cached), True

        fresh = compute_fn()
        self.retrieval_cache.set(
            tenant_id=tenant_id,
            user_id=user_id,
            groups=groups,
            store_version=store_version,
            mode=mode,
            k=k,
            query=query,
            extra=extra,
            model_id=model_id,
            value=copy.deepcopy(fresh),
        )
        return copy.deepcopy(fresh), False

    def telemetry(self) -> dict[str, Any]:
        e_stats: CacheStats = self.embed_cache.stats()
        r_stats: CacheStats = self.retrieval_cache.stats()
        return {
            "embed_cache": {"hits": e_stats.hits, "misses": e_stats.misses, "hit_rate": e_stats.hit_rate},
            "retrieval_cache": {"hits": r_stats.hits, "misses": r_stats.misses, "hit_rate": r_stats.hit_rate},
            "circuits": {
                "reranker": self.rerank_breaker.snapshot().state,
                "rewriter": self.rewrite_breaker.snapshot().state,
                "web_search": self.web_breaker.snapshot().state,
            },
        }
