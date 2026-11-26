import pytest

from retrieval.bm25 import bm25_search
from retrieval.dense import dense_search
from retrieval.embed import HashingEmbedder
from retrieval.store import ChunkStore
from retrieval.text import tokenize
from security.auth import Identity

ALICE = Identity("t1", "alice", frozenset({"all"}))


def build(extra_forbidden: bool = False) -> ChunkStore:
    s = ChunkStore(HashingEmbedder())
    s.upsert("t1", "refund", "Refunds are accepted within thirty days of purchase.", acl_groups=["all"])
    s.upsert("t1", "ship", "Orders ship within two business days by courier.", acl_groups=["all"])
    s.upsert("t1", "vpn", "Connect to the corporate VPN before opening internal tools.", acl_groups=["all"])
    if extra_forbidden:
        s.upsert("t1", "secret", "refund refund refund refund courier courier vpn vpn", acl_groups=["exec"])
        s.upsert("t2", "other", "refund policy for another tenant", acl_groups=["all"])
    return s


def test_bm25_ranks_the_matching_chunk_first():
    chunks = build().visible(ALICE)
    top = bm25_search(tokenize("refund policy thirty days"), chunks, k=3)
    assert top[0][0].doc_id == "refund"


def test_bm25_drops_chunks_with_no_matching_term():
    chunks = build().visible(ALICE)
    assert [c.doc_id for c, _ in bm25_search(["courier"], chunks, k=10)] == ["ship"]
    assert bm25_search(["zzzunknown"], chunks, k=10) == []


def test_bm25_respects_k_and_empty_inputs():
    chunks = build().visible(ALICE)
    assert len(bm25_search(["within"], chunks, k=1)) == 1
    assert bm25_search([], chunks, k=5) == []
    assert bm25_search(["refund"], [], k=5) == []


def test_bm25_scores_are_independent_of_documents_the_caller_cannot_see():
    plain = dict((c.chunk_id, s) for c, s in bm25_search(["refund", "courier"], build().visible(ALICE), 10))
    crowded = dict((c.chunk_id, s) for c, s in bm25_search(["refund", "courier"], build(True).visible(ALICE), 10))
    assert plain == crowded, "forbidden documents changed visible scores (side channel)"


def test_dense_ranks_similar_chunk_first_and_respects_k():
    store = build()
    chunks = store.visible(ALICE)
    q = store.embedder.embed(["how many days for a refund"])[0]
    top = dense_search(q, chunks, k=2)
    assert top[0][0].doc_id == "refund"
    assert len(top) <= 2
    assert [s for _, s in top] == sorted((s for _, s in top), reverse=True)


def test_dense_empty_cases():
    store = build()
    q = store.embedder.embed(["refund"])[0]
    assert dense_search(q, [], k=5) == []
    assert dense_search(q, store.visible(ALICE), k=0) == []


@pytest.mark.parametrize("k", [1, 2, 3])
def test_dense_returns_at_most_k(k):
    store = build()
    q = store.embedder.embed(["orders ship courier refund vpn"])[0]
    assert len(dense_search(q, store.visible(ALICE), k)) <= k
