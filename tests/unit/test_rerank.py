import pytest

from retrieval.embed import HashingEmbedder
from retrieval.rerank import LexicalReranker, rerank
from retrieval.store import ChunkStore
from security.auth import Identity

ALICE = Identity("t1", "alice", frozenset({"all"}))


@pytest.fixture()
def scored():
    s = ChunkStore(HashingEmbedder())
    texts = {
        "a": "The cafeteria menu rotates weekly.",
        "b": "Expense reports must be filed within thirty days of travel.",
        "c": "File an expense report using the finance portal.",
    }
    for doc, text in texts.items():
        s.upsert("t1", doc, text, acl_groups=["all"])
    # deliberately start with the worst candidate first
    chunks = {c.doc_id: c for c in s.visible(ALICE)}
    return [(chunks["a"], 0.03), (chunks["b"], 0.02), (chunks["c"], 0.01)]


class Fixed:
    name = "fixed"

    def __init__(self, scores):
        self._scores = scores

    def score(self, query, texts):
        return self._scores


def test_lexical_reranker_prefers_the_relevant_text(scored):
    out = rerank(LexicalReranker(), "how do I file an expense report", scored, pool_size=3)
    assert out[0][0].doc_id == "c"
    assert out[-1][0].doc_id == "a"


def test_rerank_only_reorders_the_pool(scored):
    out = rerank(LexicalReranker(), "expense report", scored, pool_size=2)
    assert {c.doc_id for c, _ in out} == {"a", "b"}, "candidates outside the pool must not appear"


def test_rerank_scores_are_sorted_descending_and_ties_keep_order(scored):
    out = rerank(Fixed([0.5, 0.5, 0.9]), "q", scored, pool_size=3)
    assert [c.doc_id for c, _ in out] == ["c", "a", "b"]
    assert [s for _, s in out] == [0.9, 0.5, 0.5]


@pytest.mark.parametrize("bad", [[0.1], [0.1, float("nan"), 0.2], [float("inf"), 0.0, 0.0]])
def test_malformed_reranker_output_is_rejected(scored, bad):
    with pytest.raises(ValueError):
        rerank(Fixed(bad), "q", scored, pool_size=3)
