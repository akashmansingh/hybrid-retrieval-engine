"""Offline unit tests for vectorized retrieval, tiered cache, contextual chunking, resilience & demo guard."""

from __future__ import annotations

import asyncio
import os
import pytest
import numpy as np

from core.resilience import (
    CircuitBreaker,
    SecurityFailClosedError,
    retry_async_with_backoff,
    verify_dual_index_consistency,
)
from core.tiered_cache import QueryEmbeddingCache, ScopedRetrievalCache
from ingest.semantic_chunker import chunk_document_contextually
from retrieval.fast_bm25 import FastPreFilteredBM25
from retrieval.fast_dense import FastPreFilteredDenseIndex
from security.demo_guard import assert_safe_deployment_mode, enforce_demo_tenant_scope


def test_fast_bm25_prefilter_excludes_locked_chunks_from_stats_and_results() -> None:
    bm25 = FastPreFilteredBM25()
    bm25.build(
        [
            "public refund policy allows returns within thirty days",
            "secret executive refund override canary999 for board members",
            "shipping takes five business days domestically",
        ]
    )
    # Caller can read only chunks 0 and 2 (chunk 1 is locked)
    mask = np.array([True, False, True], dtype=np.bool_)
    hits = bm25.score_prefiltered("canary999 refund", mask, k=5)
    returned = {h.chunk_idx for h in hits}
    assert 1 not in returned
    assert 0 in returned


def test_fast_dense_prefilter_never_returns_disallowed_chunks() -> None:
    dense = FastPreFilteredDenseIndex()
    vecs = np.array(
        [
            [1.0, 0.0, 0.0],  # exact match for query, but locked
            [0.6, 0.8, 0.0],  # allowed
            [0.0, 1.0, 0.0],  # allowed
        ],
        dtype=np.float32,
    )
    dense.build(vecs)
    mask = np.array([False, True, True], dtype=np.bool_)
    hits = dense.search_prefiltered(np.array([1.0, 0.0, 0.0], dtype=np.float32), mask, k=2)
    assert [h.chunk_idx for h in hits] == [1]  # zero/negative similarity dropped, matching dense_search


def test_tiered_cache_strictly_isolates_tenants_acls_and_store_versions() -> None:
    cache = ScopedRetrievalCache(max_size=128, ttl_seconds=60.0)
    cache.set(
        tenant_id="acme",
        user_id="alice",
        groups=("staff", "finance"),
        store_version=1,
        mode="hybrid",
        k=5,
        query="  Refund   Window ",
        value=["doc-finance"],
    )
    # Normalized whitespace/case hits same scope
    assert (
        cache.get(
            tenant_id="acme",
            user_id="alice",
            groups=("finance", "staff"),
            store_version=1,
            mode="hybrid",
            k=5,
            query="refund window",
        )
        == ["doc-finance"]
    )
    # Different tenant MUST miss
    assert (
        cache.get(
            tenant_id="rival",
            user_id="alice",
            groups=("staff", "finance"),
            store_version=1,
            mode="hybrid",
            k=5,
            query="refund window",
        )
        is None
    )
    # Different ACL group set MUST miss
    assert (
        cache.get(
            tenant_id="acme",
            user_id="alice",
            groups=("staff",),
            store_version=1,
            mode="hybrid",
            k=5,
            query="refund window",
        )
        is None
    )
    # Bumped store_version (after ingest/ACL change) MUST invalidate immediately
    assert (
        cache.get(
            tenant_id="acme",
            user_id="alice",
            groups=("staff", "finance"),
            store_version=2,
            mode="hybrid",
            k=5,
            query="refund window",
        )
        is None
    )


def test_query_embedding_cache_reuses_vectors() -> None:
    calls = 0
    ec = QueryEmbeddingCache(max_size=32, ttl_seconds=60.0)

    def _compute(q: str) -> list[float]:
        nonlocal calls
        calls += 1
        return [1.0, 0.0]

    ec.get_or_compute("bge", "What is Bitcoin?", _compute)
    ec.get_or_compute("bge", "  what is   bitcoin? ", _compute)
    assert calls == 1
    assert ec.stats().hits == 1


def test_semantic_chunker_preserves_headings_and_deduplicates() -> None:
    text = (
        "# Proof of Work\n\n"
        "The proof-of-work involves scanning for a value that when hashed begins with zero bits. "
        "Nodes express acceptance by working on extending the longest chain.\n\n"
        "# Incentives\n\n"
        "The first transaction in a block starts a new coin owned by the creator of the block."
    )
    chunks = chunk_document_contextually(doc_id="bitcoin", text=text, target_chars=240, overlap_chars=40)
    assert len(chunks) >= 2
    assert chunks[0].section_title == "Proof of Work"
    assert chunks[0].contextual_text.startswith("[bitcoin | Proof of Work]")
    assert any(c.section_title == "Incentives" for c in chunks)


def test_circuit_breaker_degrades_optional_stage_but_fails_closed_on_security() -> None:
    cb = CircuitBreaker("reranker", failure_threshold=2, recovery_timeout_s=60.0)
    val1, note1 = cb.run_sync(lambda: (_ for _ in ()).throw(RuntimeError("boom")), fallback=lambda e: ["fallback"])
    val2, note2 = cb.run_sync(lambda: (_ for _ in ()).throw(RuntimeError("boom")), fallback=lambda e: ["fallback"])
    val3, note3 = cb.run_sync(lambda: ["should-not-run"], fallback=lambda e: ["fallback"])
    assert val1 == ["fallback"] and note1 is not None
    assert val2 == ["fallback"] and note2 is not None
    assert val3 == ["fallback"] and note3 == "reranker:circuit_open"

    cb2 = CircuitBreaker("acl", failure_threshold=2)
    with pytest.raises(SecurityFailClosedError):
        cb2.run_sync(lambda: (_ for _ in ()).throw(SecurityFailClosedError("acl down")), fallback=lambda e: [])


def test_retry_async_and_dual_index_verification() -> None:
    attempts = 0

    async def _flaky() -> str:
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise TimeoutError("transient")
        return "ok"

    assert asyncio.run(retry_async_with_backoff(_flaky, max_attempts=3, base_delay_s=0.001)) == "ok"
    assert attempts == 3

    ok, report = verify_dual_index_consistency(dense_chunk_ids={"a", "b"}, bm25_chunk_ids={"a", "b"})
    assert ok is True and report["dense_count"] == 2
    bad, bad_report = verify_dual_index_consistency(dense_chunk_ids={"a", "b"}, bm25_chunk_ids={"a"})
    assert bad is False and bad_report["only_in_dense"] == ["b"]


def test_demo_guard_blocks_production_plus_demo(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRE_PRODUCTION", "1")
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    with pytest.raises(RuntimeError):
        assert_safe_deployment_mode()

    monkeypatch.setenv("HRE_PRODUCTION", "0")
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    assert assert_safe_deployment_mode() is True
    assert enforce_demo_tenant_scope("default") == "default"
    with pytest.raises(PermissionError):
        enforce_demo_tenant_scope("acme")


def test_scoped_retrieval_cache_prevents_delimiter_collision_and_tracks_model_id() -> None:
    from core.tiered_cache import TTLLRUCache

    k1 = ScopedRetrievalCache.build_key(
        tenant_id="t1", user_id="bob|u=alice", groups=["a"], store_version=1, mode="hybrid", k=5, query="q"
    )
    k2 = ScopedRetrievalCache.build_key(
        tenant_id="t1", user_id="bob", groups=["a"], store_version=1, mode="hybrid", k=5, query="q"
    )
    assert k1 != k2

    g1 = ScopedRetrievalCache.build_key(
        tenant_id="t1", user_id="alice", groups=["a,b"], store_version=1, mode="hybrid", k=5, query="q"
    )
    g2 = ScopedRetrievalCache.build_key(
        tenant_id="t1", user_id="alice", groups=["a", "b"], store_version=1, mode="hybrid", k=5, query="q"
    )
    assert g1 != g2

    m1 = ScopedRetrievalCache.build_key(
        tenant_id="t1", user_id="alice", groups=["a"], store_version=1, mode="hybrid", k=5, query="q", model_id="bge-v1"
    )
    m2 = ScopedRetrievalCache.build_key(
        tenant_id="t1", user_id="alice", groups=["a"], store_version=1, mode="hybrid", k=5, query="q", model_id="bge-v2"
    )
    assert m1 != m2

    # Embedding cache delimiter collision & mutability guard.
    ec = QueryEmbeddingCache(max_size=16, ttl_seconds=60.0)
    v1 = ec.get_or_compute("m|a", "b", lambda q: np.array([1.0, 2.0], dtype=np.float32))
    v1[0] = 999.0
    v1_again = ec.get_or_compute("m|a", "b", lambda q: np.array([9.0, 9.0], dtype=np.float32))
    assert float(v1_again[0]) == 1.0
    v2 = ec.get_or_compute("m", "a|b", lambda q: np.array([3.0, 4.0], dtype=np.float32))
    assert float(v2[0]) == 3.0

    for bad_ttl in (0.0, -1.0, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            TTLLRUCache(max_size=4, ttl_seconds=bad_ttl)


def test_circuit_breaker_releases_half_open_probe_on_security_error_and_ignores_stale_epoch() -> None:
    now = 0.0
    cb = CircuitBreaker("stage", failure_threshold=1, recovery_timeout_s=10.0, clock=lambda: now)

    cb.record_failure()
    assert cb.snapshot().state == "open"

    # Advance past recovery timeout -> single half-open probe allowed.
    now = 11.0
    with pytest.raises(SecurityFailClosedError):
        cb.run_sync(
            lambda: (_ for _ in ()).throw(SecurityFailClosedError("acl fail")),
            fallback=lambda e: None,
        )
    # Must NOT be locked half-open forever!
    val, note = cb.run_sync(lambda: "recovered", fallback=lambda e: "fb")
    assert val == "recovered" and note is None
    assert cb.snapshot().state == "closed"

    # Stale epoch from prior state must not clobber a new half-open probe.
    cb.record_failure()
    stale_epoch = cb._epoch
    now = 22.0
    assert cb.allow_request() is True  # starts half-open probe
    cb.record_success(epoch=stale_epoch)
    assert cb.snapshot().state == "half_open"
    assert cb.allow_request() is False


def test_retry_rejects_zero_attempts_with_value_error() -> None:
    from core.reliability import retry

    with pytest.raises(ValueError):
        retry(lambda: 1, attempts=0)


def test_fast_store_atomicity_validation_and_fast_index_guards() -> None:
    from retrieval.fast_store_adapter import AcceleratedPipelineSupport, FastTenantStore, StoredChunkRecord

    store = FastTenantStore("t1")
    rec_a = StoredChunkRecord("a#0", "a", "t1", "hello world", np.array([1.0, 0.0], dtype=np.float32), frozenset(), frozenset({"g"}))
    store.upsert_document("a", [rec_a])

    # Wrong doc_id and duplicate chunk_id rejected without corrupting state.
    wrong_doc = StoredChunkRecord("b#0", "other", "t1", "bad", np.array([0.0, 1.0], dtype=np.float32), frozenset(), frozenset({"g"}))
    with pytest.raises(SecurityFailClosedError):
        store.upsert_document("b", [wrong_doc])
    dup_id = StoredChunkRecord("a#0", "b", "t1", "dup", np.array([0.0, 1.0], dtype=np.float32), frozenset(), frozenset({"g"}))
    with pytest.raises(SecurityFailClosedError):
        store.upsert_document("b", [dup_id])

    # Deep copy protection on AcceleratedPipelineSupport.get_or_run_search.
    sup = AcceleratedPipelineSupport()
    sup.get_or_run_search(
        tenant_id="t1", user_id="u1", groups=frozenset({"g"}), store_version=1,
        mode="hybrid", k=5, query="q", extra="", compute_fn=lambda: {"items": [1, 2]},
    )
    res, hit = sup.get_or_run_search(
        tenant_id="t1", user_id="u1", groups=frozenset({"g"}), store_version=1,
        mode="hybrid", k=5, query="q", extra="", compute_fn=lambda: {"items": []},
    )
    assert hit is True
    res["items"].append(999)
    res2, _ = sup.get_or_run_search(
        tenant_id="t1", user_id="u1", groups=frozenset({"g"}), store_version=1,
        mode="hybrid", k=5, query="q", extra="", compute_fn=lambda: {"items": []},
    )
    assert res2["items"] == [1, 2]

    # FastPreFilteredBM25 rejects non-bool mask and filters stopwords.
    bm25 = FastPreFilteredBM25()
    bm25.build(["the quick fox"])
    with pytest.raises(ValueError, match="bool"):
        bm25.score_prefiltered("fox", np.array([1], dtype=np.int32))  # type: ignore[arg-type]
    assert bm25.score_prefiltered("the zzzunknown", np.array([True], dtype=np.bool_)) == []

    # FastPreFilteredDenseIndex rejects non-2D matrix, dim mismatch, and drops score <= 0.
    dense = FastPreFilteredDenseIndex()
    with pytest.raises(ValueError):
        dense.build(np.array([1.0, 0.0], dtype=np.float32))
    dense.build(np.array([[1.0, 0.0], [-1.0, 0.0]], dtype=np.float32))
    with pytest.raises(ValueError):
        dense.search_prefiltered(np.array([1.0, 0.0, 0.0], dtype=np.float32), np.array([True, True], dtype=np.bool_))
    hits = dense.search_prefiltered(np.array([1.0, 0.0], dtype=np.float32), np.array([True, True], dtype=np.bool_))
    assert [h.chunk_idx for h in hits] == [0]


def test_circuit_breaker_does_not_release_probe_before_record_success_and_validates_init() -> None:
    with pytest.raises(ValueError):
        CircuitBreaker("bad", failure_threshold=0)
    with pytest.raises(ValueError):
        CircuitBreaker("bad", recovery_timeout_s=float("nan"))

    now = 0.0
    cb = CircuitBreaker("probe", failure_threshold=1, recovery_timeout_s=5.0, clock=lambda: now)
    cb.record_failure()
    now = 6.0

    # If _release_probe runs on success before record_success, a racing allow_request() slips through.
    second_allowed: list[bool] = []
    orig_release = cb._release_probe

    def spy_release(epoch: int) -> None:
        orig_release(epoch)
        second_allowed.append(cb.allow_request())

    cb._release_probe = spy_release  # type: ignore[method-assign]
    val, note = cb.run_sync(lambda: "ok", fallback=lambda e: "fb")
    assert val == "ok" and note is None
    assert second_allowed == []
    assert cb.snapshot().state == "closed"


def test_security_fail_closed_propagates_through_retry_and_pipeline() -> None:
    from core.cache import TTLCache
    from core.config import Settings
    from core.memory import ConversationMemory
    from core.reliability import retry
    from retrieval.answer import ExtractiveAnswerer, answer_query
    from retrieval.embed import HashingEmbedder
    from retrieval.models import Chunk, Hit
    from retrieval.pipeline import Pipeline
    from retrieval.rerank import LexicalReranker
    from retrieval.rewrite import RuleBasedRewriter
    from retrieval.store import ChunkStore
    from security.auth import Identity

    calls = 0

    def fail_closed() -> None:
        nonlocal calls
        calls += 1
        raise SecurityFailClosedError("acl down")

    with pytest.raises(SecurityFailClosedError):
        retry(fail_closed, attempts=3, base_delay_s=0.0, sleep=lambda _: None)
    assert calls == 1

    class BadReranker(LexicalReranker):
        def score(self, query: str, texts):
            raise SecurityFailClosedError("rerank acl down")

    class BadAnswerer(ExtractiveAnswerer):
        def answer(self, query: str, hits):
            raise SecurityFailClosedError("answer acl down")

    store = ChunkStore(HashingEmbedder())
    store.upsert("t1", "d1", "alpha beta gamma", acl_groups=["eng"])
    settings = Settings(jwt_secret="x" * 32)
    pipe = Pipeline(
        settings=settings,
        store=store,
        reranker=BadReranker(),
        rewriter=RuleBasedRewriter(),
        fallback_rewriter=RuleBasedRewriter(),
        answerer=BadAnswerer(),
        fallback_answerer=ExtractiveAnswerer(),
        memory=ConversationMemory(),
        search_cache=TTLCache(16, 60.0),
        rewrite_cache=TTLCache(16, 60.0),
    )
    assert not hasattr(pipe, "_embed_cache")
    assert not hasattr(pipe, "_rerank_breaker")
    assert not hasattr(pipe, "_rewrite_breaker")
    ident = Identity("t1", "alice", frozenset({"eng"}))
    with pytest.raises(SecurityFailClosedError):
        pipe.search(ident, "alpha", mode="hybrid_rerank", k=5)

    sample_hit = Hit(store.visible(ident)[0], 1.0)
    with pytest.raises(SecurityFailClosedError):
        answer_query(BadAnswerer(), ExtractiveAnswerer(), "alpha", [sample_hit])


def test_accelerated_pipeline_support_isolates_model_id() -> None:
    from retrieval.fast_store_adapter import AcceleratedPipelineSupport

    sup = AcceleratedPipelineSupport()
    r1, hit1 = sup.get_or_run_search(
        tenant_id="t1", user_id="u1", groups=frozenset({"g"}), store_version=1,
        mode="hybrid", k=5, query="q", extra="", model_id="model-a", compute_fn=lambda: {"m": "a"},
    )
    r2, hit2 = sup.get_or_run_search(
        tenant_id="t1", user_id="u1", groups=frozenset({"g"}), store_version=1,
        mode="hybrid", k=5, query="q", extra="", model_id="model-b", compute_fn=lambda: {"m": "b"},
    )
    assert hit1 is False and r1 == {"m": "a"}
    assert hit2 is False and r2 == {"m": "b"}


