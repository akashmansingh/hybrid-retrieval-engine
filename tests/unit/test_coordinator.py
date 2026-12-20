from collections.abc import Iterable, Sequence

import numpy as np
import pytest

from core.cache import TTLCache
from core.config import Settings
from core.memory import ConversationMemory
from retrieval.answer import ExtractiveAnswerer
from retrieval.coordinator import IndexCoordinator, SyncError
from retrieval.embed import HashingEmbedder
from retrieval.models import Chunk
from retrieval.pipeline import Pipeline
from retrieval.rerank import LexicalReranker
from retrieval.rewrite import RuleBasedRewriter
from security.auth import Identity


class InMemoryFakeBackend:
    """Fake Qdrant/OpenSearch backend with injectable failure toggles for coordinator tests."""

    def __init__(self, fail_on: set[str] | None = None) -> None:
        self.docs: dict[tuple[str, str], list[Chunk]] = {}
        self.fail_on: set[str] = fail_on or set()

    def upsert_chunks(self, chunks: Sequence[Chunk]) -> None:
        if "upsert" in self.fail_on:
            raise RuntimeError("backend upsert error")
        for c in chunks:
            key = (c.tenant_id, c.doc_id)
            existing = [x for x in self.docs.get(key, []) if x.chunk_id != c.chunk_id]
            existing.append(c)
            self.docs[key] = existing

    def delete_doc(self, tenant_id: str, doc_id: str) -> None:
        if "delete" in self.fail_on:
            raise RuntimeError("backend delete error")
        self.docs.pop((tenant_id, doc_id), None)

    def set_acl(self, tenant_id: str, doc_id: str, acl_users: Iterable[str], acl_groups: Iterable[str]) -> None:
        if "set_acl" in self.fail_on:
            raise RuntimeError("backend set_acl error")
        u, g = frozenset(acl_users), frozenset(acl_groups)
        key = (tenant_id, doc_id)
        if key in self.docs:
            from dataclasses import replace

            self.docs[key] = [replace(c, acl_users=u, acl_groups=g) for c in self.docs[key]]

    def search(self, identity: Identity, query, k: int) -> list[tuple[Chunk, float]]:
        out: list[tuple[Chunk, float]] = []
        for (tid, _), chunks in self.docs.items():
            if tid != identity.tenant_id:
                continue
            for c in chunks:
                if identity.user_id in c.acl_users or (identity.groups & c.acl_groups):
                    out.append((c, 1.0))
        return out[:k]


def test_coordinator_dual_write_verifies_both_and_searches() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch)

    n = coord.upsert("t1", "d1", "hybrid retrieval coordinator test", acl_groups=["eng"])
    assert n == 1
    assert coord.pending_jobs() == []
    assert coord.chunk_count("t1") == 1

    ident = Identity("t1", "alice", frozenset({"eng"}))
    dense_hits = coord.search_dense(ident, coord.embedder.embed(["hybrid"])[0], 5)
    bm25_hits = coord.search_bm25(ident, ["hybrid"], 5)
    assert len(dense_hits) == 1
    assert len(bm25_hits) == 1


def test_coordinator_does_not_mark_searchable_until_both_indexes_verified_and_retries() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend(fail_on={"upsert"})
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch)

    with pytest.raises(SyncError):
        coord.upsert("t1", "d1", "unverified doc", acl_groups=["eng"])

    assert len(coord.pending_jobs()) == 1
    ident = Identity("t1", "alice", frozenset({"eng"}))
    # Qdrant succeeded, but OpenSearch failed -> document must NOT be searchable yet!
    assert coord.search_dense(ident, coord.embedder.embed(["unverified"])[0], 5) == []

    # Heal OpenSearch and retry pending job
    opensearch.fail_on.clear()
    retried = coord.retry_pending()
    assert retried == 1
    assert coord.pending_jobs() == []
    assert len(coord.search_dense(ident, coord.embedder.embed(["unverified"])[0], 5)) == 1
    assert len(coord.search_bm25(ident, ["unverified"], 5)) == 1


def test_coordinator_fails_closed_on_permission_revocation_while_update_propagates() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch)
    coord.upsert("t1", "d1", "secret project notes", acl_groups=["eng"])

    alice = Identity("t1", "alice", frozenset({"eng"}))
    assert len(coord.search_dense(alice, coord.embedder.embed(["secret"])[0], 5)) == 1

    # Revoke alice's group while OpenSearch fails to update
    opensearch.fail_on.add("set_acl")
    with pytest.raises(SyncError):
        coord.set_acl("t1", "d1", acl_users=["bob"], acl_groups=[])

    # Must fail closed immediately even though OpenSearch still has old ACLs
    assert coord.search_bm25(alice, ["secret"], 5) == []
    assert coord.search_dense(alice, coord.embedder.embed(["secret"])[0], 5) == []

    # After retry, bob can read and alice still cannot
    opensearch.fail_on.clear()
    coord.retry_pending()
    bob = Identity("t1", "bob", frozenset())
    assert len(coord.search_bm25(bob, ["secret"], 5)) == 1
    assert coord.search_bm25(alice, ["secret"], 5) == []


def test_pipeline_runs_with_index_coordinator() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch)
    coord.upsert("t1", "d1", "vector and lexical retrieval", acl_groups=["eng"])

    settings = Settings(jwt_secret="x" * 32)
    pipeline = Pipeline(
        settings=settings,
        store=coord,  # type: ignore[arg-type]
        reranker=LexicalReranker(),
        rewriter=RuleBasedRewriter(),
        fallback_rewriter=RuleBasedRewriter(),
        answerer=ExtractiveAnswerer(),
        fallback_answerer=ExtractiveAnswerer(),
        memory=ConversationMemory(),
        search_cache=TTLCache(64, 60.0),
        rewrite_cache=TTLCache(64, 60.0),
    )

    ident = Identity("t1", "alice", frozenset({"eng"}))
    res = pipeline.search(ident, "lexical retrieval", mode="hybrid", k=5)
    assert len(res.hits) == 1
    assert res.hits[0].chunk.doc_id == "d1"


def test_coordinator_persists_state_and_pending_jobs_across_restarts(tmp_path) -> None:
    db = tmp_path / "coord.db"
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord1 = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, db_path=db)
    coord1.upsert("t1", "d1", "persistent doc", acl_users=["alice"])

    # Revoke alice while OpenSearch fails, then simulate restart
    opensearch.fail_on.add("set_acl")
    with pytest.raises(SyncError):
        coord1.set_acl("t1", "d1", acl_users=["bob"], acl_groups=[])

    coord2 = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, db_path=db)
    alice = Identity("t1", "alice", frozenset())
    assert coord2.chunk_count("t1") == 1
    assert len(coord2.pending_jobs()) == 1
    assert coord2.search_bm25(alice, ["persistent"], 5) == []

    opensearch.fail_on.clear()
    assert coord2.retry_pending() == 1
    bob = Identity("t1", "bob", frozenset())
    assert len(coord2.search_bm25(bob, ["persistent"], 5)) == 1
    assert coord2.search_bm25(alice, ["persistent"], 5) == []


def test_coordinator_drops_stale_pending_jobs_and_deletes_orphaned_chunks() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend(fail_on={"upsert"})
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, chunk_words=3, chunk_overlap=0)

    # v1 fails on OpenSearch
    with pytest.raises(SyncError):
        coord.upsert("t1", "d1", "one two three four five six", acl_users=["alice"])
    assert len(coord.pending_jobs()) == 1

    # Heal OpenSearch and re-ingest shorter v2 with tighter ACL (bob only)
    opensearch.fail_on.clear()
    coord.upsert("t1", "d1", "one two", acl_users=["bob"])
    assert coord.pending_jobs() == []  # stale v1 job superseded
    assert len(qdrant.docs[("t1", "d1")]) == 1  # orphaned chunk d1#1 removed

    # Retry should be a no-op and must NOT resurrect alice's ACL
    assert coord.retry_pending() == 0
    alice = Identity("t1", "alice", frozenset())
    bob = Identity("t1", "bob", frozenset())
    assert coord.search_dense(alice, coord.embedder.embed(["one"])[0], 5) == []
    assert len(coord.search_dense(bob, coord.embedder.embed(["one"])[0], 5)) == 1


def test_coordinator_readable_now_checks_chunk_text_hash() -> None:
    from dataclasses import replace

    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch)
    coord.upsert("t1", "d1", "original secret text", acl_users=["alice"])

    alice = Identity("t1", "alice", frozenset())
    chunk = coord.search_dense(alice, coord.embedder.embed(["original"])[0], 5)[0][0]
    assert coord.readable_now(alice, chunk)

    # Re-ingest with redacted text under same chunk_id -> stale chunk object must fail readable_now
    coord.upsert("t1", "d1", "redacted public text", acl_users=["alice"])
    assert not coord.readable_now(alice, chunk)
    stale_copy = replace(chunk, text="tampered")
    assert not coord.readable_now(alice, stale_copy)


def test_coordinator_concurrent_retry_does_not_drop_new_pending_or_clobber_v2(tmp_path) -> None:
    import threading

    entered = threading.Event()
    release = threading.Event()
    db = tmp_path / "race.db"

    class BlockingBackend(InMemoryFakeBackend):
        def __init__(self) -> None:
            super().__init__()
            self.block_next_upsert = False

        def upsert_chunks(self, chunks: Sequence[Chunk]) -> None:
            if self.block_next_upsert and any(c.doc_id == "d1" for c in chunks):
                self.block_next_upsert = False
                entered.set()
                release.wait(timeout=5.0)
            super().upsert_chunks(chunks)

    qdrant = BlockingBackend()
    opensearch = InMemoryFakeBackend(fail_on={"upsert"})
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, db_path=db)

    # d1 v1 fails on OpenSearch -> queued in _pending.
    with pytest.raises(SyncError):
        coord.upsert("t1", "d1", "v1 text", acl_users=["alice"])
    assert len(coord.pending_jobs()) == 1

    # Start retry_pending() in background thread; it enters Qdrant write for d1 v1 (which is actually already ok, so set up failing d2 too).
    opensearch.fail_on.clear()
    qdrant.fail_on.add("upsert")
    # Queue d1 v1 with vector_ok=False so retry_pending blocks inside qdrant.upsert_chunks for d1!
    with coord._lock:
        d1_job = coord.pending_jobs()[0]
        d1_job.vector_ok = False
        d1_job.lexical_ok = False
    qdrant.fail_on.clear()
    qdrant.block_next_upsert = True

    t = threading.Thread(target=coord.retry_pending)
    t.start()
    assert entered.wait(timeout=5.0)

    # Concurrently enqueue a brand-new failing doc d2 while retry_pending is running.
    opensearch.fail_on.add("upsert")
    with pytest.raises(SyncError):
        coord.upsert("t1", "d2", "d2 text", acl_users=["bob"])
    opensearch.fail_on.clear()

    release.set()
    t.join(timeout=5.0)

    # d2's pending job must NOT have been dropped by retry_pending overwriting _pending!
    pending_ids = {(j.tenant_id, j.doc_id) for j in coord.pending_jobs()}
    assert ("t1", "d2") in pending_ids

    # list_documents must NOT include unverified d2.
    assert [d["doc_id"] for d in coord.list_documents("t1")] == ["d1"]

    coord.close()


def test_coordinator_set_acl_after_failed_upsert_reemits_upsert_with_new_acl() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch)
    coord.upsert("t1", "d1", "original v1 body", acl_users=["alice"])

    # v2 upsert fails on OpenSearch (Qdrant has v2, OpenSearch still has v1)
    opensearch.fail_on.add("upsert")
    with pytest.raises(SyncError):
        coord.upsert("t1", "d1", "updated v2 body", acl_users=["alice"])

    # Fault clears; admin immediately calls set_acl for bob. Must NOT supersede upsert with bare set_acl!
    opensearch.fail_on.clear()
    coord.set_acl("t1", "d1", acl_users=["bob"], acl_groups=[])
    assert coord.pending_jobs() == []
    assert [d["doc_id"] for d in coord.list_documents("t1")] == ["d1"]

    bob = Identity("t1", "bob", frozenset())
    alice = Identity("t1", "alice", frozenset())
    assert len(coord.search_bm25(bob, ["updated"], 5)) == 1
    assert coord.search_bm25(alice, ["updated"], 5) == []


def test_coordinator_upsert_after_failed_delete_removes_orphans() -> None:
    qdrant = InMemoryFakeBackend()
    opensearch = InMemoryFakeBackend()
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, chunk_words=2, chunk_overlap=0)
    coord.upsert("t1", "d1", "one two three four five six", acl_users=["alice"])
    assert len(qdrant.docs[("t1", "d1")]) >= 2

    qdrant.fail_on.add("delete")
    with pytest.raises(SyncError):
        coord.delete("t1", "d1")
    qdrant.fail_on.clear()

    coord.upsert("t1", "d1", "tiny", acl_users=["alice"])
    assert len(qdrant.docs[("t1", "d1")]) == 1
    assert len(opensearch.docs[("t1", "d1")]) == 1
    assert coord._doc_locks == {}


def test_coordinator_persists_pending_before_execute_and_closes_backends(tmp_path) -> None:
    closed: list[str] = []

    class TrackedBackend(InMemoryFakeBackend):
        def __init__(self, name: str) -> None:
            super().__init__()
            self.name = name
            self.abort_next = False

        def upsert_chunks(self, chunks: Sequence[Chunk]) -> None:
            if self.abort_next:
                self.abort_next = False
                raise KeyboardInterrupt("simulated crash")
            super().upsert_chunks(chunks)

        def close(self) -> None:
            closed.append(self.name)

    db = tmp_path / "crash.db"
    qdrant = TrackedBackend("qdrant")
    opensearch = TrackedBackend("opensearch")
    coord = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, db_path=db)

    qdrant.abort_next = True
    with pytest.raises(KeyboardInterrupt):
        coord.upsert("t1", "d1", "crash window doc", acl_users=["alice"])
    coord.close()
    assert set(closed) == {"qdrant", "opensearch"}

    # Reloaded coordinator must recover the pending job from SQLite and heal on retry.
    coord2 = IndexCoordinator(HashingEmbedder(), qdrant, opensearch, db_path=db)
    assert len(coord2.pending_jobs()) == 1
    assert coord2.retry_pending() == 1
    alice = Identity("t1", "alice", frozenset())
    assert len(coord2.search_dense(alice, coord2.embedder.embed(["crash"])[0], 5)) == 1
    coord2.close()

