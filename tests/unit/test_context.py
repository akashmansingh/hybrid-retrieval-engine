import pytest

from retrieval.context import select_context
from retrieval.embed import HashingEmbedder
from retrieval.store import ChunkStore
from security.auth import Identity

ALICE = Identity("t1", "alice", frozenset({"all"}))


@pytest.fixture()
def chunks():
    s = ChunkStore(HashingEmbedder())
    s.upsert("t1", "d1", "Refunds are accepted within thirty days of purchase.", acl_groups=["all"])
    s.upsert("t1", "d2", "Refunds are accepted within thirty days of purchase.", acl_groups=["all"])  # exact duplicate
    s.upsert("t1", "d3", "Orders ship within two business days.", acl_groups=["all"])
    s.upsert("t1", "d4", "Visit the finance portal to file expenses.", acl_groups=["all"])
    return {c.doc_id: c for c in s.visible(ALICE)}


def test_duplicates_are_removed_keeping_the_first(chunks):
    scored = [(chunks[d], 1.0 - i / 10) for i, d in enumerate(["d1", "d2", "d3", "d4"])]
    assert [c.doc_id for c, _ in select_context(scored, k=10)] == ["d1", "d3", "d4"]


def test_k_limits_after_deduplication(chunks):
    scored = [(chunks[d], 1.0) for d in ["d1", "d2", "d3", "d4"]]
    assert [c.doc_id for c, _ in select_context(scored, k=2)] == ["d1", "d3"]


def test_order_and_scores_are_preserved(chunks):
    scored = [(chunks["d4"], 0.9), (chunks["d3"], 0.5)]
    assert select_context(scored, k=5) == scored


def test_empty_input(chunks):
    assert select_context([], k=3) == []


@pytest.mark.parametrize("k", [0, -1, -10])
def test_non_positive_k_returns_empty(chunks, k):
    scored = [(chunks["d1"], 1.0), (chunks["d3"], 0.5)]
    assert select_context(scored, k=k) == []

