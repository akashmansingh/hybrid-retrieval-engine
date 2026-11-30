import time

import pytest

from core.cache import TTLCache
from core.config import Settings
from core.memory import ConversationMemory
from core.reliability import RetrievalError
from retrieval.answer import NOT_FOUND, ExtractiveAnswerer
from retrieval.embed import HashingEmbedder
from retrieval.pipeline import MODES, Pipeline, build_pipeline
from retrieval.rerank import LexicalReranker
from retrieval.rewrite import RuleBasedRewriter
from retrieval.store import ChunkStore
from security.auth import Identity

SETTINGS = Settings(jwt_secret="x", stage_timeout_s=1.0)
ALICE = Identity("t1", "alice", frozenset({"all"}))


def make(settings=SETTINGS, **overrides) -> Pipeline:
    store = ChunkStore(HashingEmbedder(), settings.chunk_words, settings.chunk_overlap)
    parts = dict(
        settings=settings,
        store=store,
        reranker=LexicalReranker(),
        rewriter=RuleBasedRewriter(),
        fallback_rewriter=RuleBasedRewriter(),
        answerer=ExtractiveAnswerer(),
        fallback_answerer=ExtractiveAnswerer(),
        memory=ConversationMemory(),
        search_cache=TTLCache(64, 60),
        rewrite_cache=TTLCache(64, 60),
    )
    parts.update(overrides)
    p = Pipeline(**parts)
    p.store.upsert("t1", "refund", "Refunds are accepted within thirty days of purchase.", acl_groups=["all"])
    p.store.upsert("t1", "ship", "Orders ship within two business days by courier.", acl_groups=["all"])
    p.store.upsert("t1", "vpn", "Connect to the corporate VPN before opening internal tools.", acl_groups=["all"])
    p.store.upsert("t1", "exec", "Executive refunds are unlimited. Code zqxsecret99.", acl_groups=["exec"])
    p.store.upsert("t2", "other", "Refunds for the other tenant zqxothertenant77.", acl_groups=["all"])
    return p


def stage_names(result):
    return [s["name"] for s in result.trace["stages"]]


def doc_ids(result):
    return [h.chunk.doc_id for h in result.hits]


class Boom:
    """A component that always fails."""

    name = "boom"

    def __init__(self, error=RuntimeError("down")):
        self.error = error

    def score(self, query, texts):
        raise self.error

    def rewrite(self, query, history=()):
        raise self.error


class Slow:
    name = "slow"

    def score(self, query, texts):
        time.sleep(3)
        return [0.0] * len(texts)


# --- modes and trace contract ------------------------------------------------------------------


@pytest.mark.parametrize(
    "mode,expected",
    [
        ("vector", ["dense"]),
        ("hybrid", ["dense", "bm25", "rrf"]),
        ("hybrid_rerank", ["dense", "bm25", "rrf", "rerank"]),
        ("hybrid_rerank_rewrite", ["rewrite", "dense", "bm25", "rrf", "rerank"]),
    ],
)
def test_each_mode_runs_exactly_its_stages(mode, expected):
    r = make().search(ALICE, "refund thirty days", mode=mode, k=5)
    assert stage_names(r) == expected
    assert doc_ids(r)[0] == "refund"
    assert r.trace["degraded"] is False


def test_unknown_mode_rejected():
    with pytest.raises(ValueError):
        make().search(ALICE, "q", mode="magic")
    assert set(MODES) == {"vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"}


def test_results_are_sorted_bounded_and_unique():
    for mode in MODES:
        r = make().search(ALICE, "refunds orders courier vpn", mode=mode, k=3)
        scores = [h.score for h in r.hits]
        assert scores == sorted(scores, reverse=True)
        assert len(r.hits) <= 3
        ids = [h.chunk.chunk_id for h in r.hits]
        assert len(ids) == len(set(ids))


# --- security ----------------------------------------------------------------------------------


@pytest.mark.parametrize("mode", MODES)
def test_never_returns_forbidden_or_foreign_chunks(mode):
    r = make().search(ALICE, "refunds zqxsecret99 zqxothertenant77 unlimited", mode=mode, k=20)
    assert set(doc_ids(r)) <= {"refund", "ship", "vpn"}
    text = " ".join(h.chunk.text for h in r.hits)
    assert "zqxsecret99" not in text and "zqxothertenant77" not in text


def test_acl_recheck_drops_anything_the_store_wrongly_returned():
    p = make()
    leaky = p.store.visible

    def visible_with_leak(identity):
        return leaky(identity) + [c for c in p.store._tenants["t1"]["exec"]]

    p.store.visible = visible_with_leak
    r = p.search(ALICE, "executive refunds unlimited zqxsecret99", mode="hybrid", k=10)
    assert "exec" not in doc_ids(r), "defense in depth must drop chunks the identity cannot read"
    assert r.trace["degraded"] is True
    assert any("acl" in n.lower() for n in r.trace["notes"])


def test_cache_is_scoped_by_identity():
    p = make()
    exec_user = Identity("t1", "ellen", frozenset({"exec"}))
    seen_by_exec = doc_ids(p.search(exec_user, "executive refunds unlimited", mode="hybrid", k=5))
    seen_by_alice = doc_ids(p.search(ALICE, "executive refunds unlimited", mode="hybrid", k=5))
    assert "exec" in seen_by_exec
    assert "exec" not in seen_by_alice
    assert p.search_cache.hits == 0, "a different scope must miss the cache, not hit and then be rejected"


def test_cache_hits_for_same_scope_and_is_invalidated_by_writes_and_acl_changes():
    p = make()
    p.search(ALICE, "refund thirty days", mode="hybrid", k=5)
    hits_before = p.search_cache.hits
    again = p.search(ALICE, "refund thirty days", mode="hybrid", k=5)
    assert p.search_cache.hits == hits_before + 1
    assert "cache_hit" in again.trace["notes"]
    assert stage_names(again) == ["dense", "bm25", "rrf"]

    p.store.set_acl("t1", "refund", [], ["nobody"])
    after_acl = p.search(ALICE, "refund thirty days", mode="hybrid", k=5)
    assert "refund" not in doc_ids(after_acl), "stale cached result served after an ACL change"

    p.store.upsert("t1", "newdoc", "Refund thirty days exception for new documents.", acl_groups=["all"])
    after_write = p.search(ALICE, "refund thirty days exception", mode="hybrid", k=5)
    assert "newdoc" in doc_ids(after_write)


def test_modes_do_not_share_cache_entries():
    p = make()
    a = p.search(ALICE, "refund thirty days", mode="vector", k=5)
    b = p.search(ALICE, "refund thirty days", mode="hybrid", k=5)
    assert stage_names(a) != stage_names(b)


# --- reliability -------------------------------------------------------------------------------


def test_empty_results_are_not_an_error():
    p = make()
    r = p.search(Identity("t9", "nobody", frozenset({"all"})), "anything", mode="hybrid", k=5)
    assert r.hits == [] and "no_results" in r.trace["notes"]
    r2 = p.search(ALICE, "zzzzqqqq", mode="hybrid", k=5)
    assert isinstance(r2.hits, list)


def test_reranker_failure_keeps_fused_order_and_marks_degraded():
    r = make(reranker=Boom()).search(ALICE, "refund thirty days", mode="hybrid_rerank", k=3)
    assert doc_ids(r)[0] == "refund"
    assert r.trace["degraded"] is True
    assert [s["status"] for s in r.trace["stages"] if s["name"] == "rerank"] == ["failed"]


def test_reranker_timeout_degrades_instead_of_hanging():
    p = make(Settings(jwt_secret="x", stage_timeout_s=0.2), reranker=Slow())
    started = time.perf_counter()
    r = p.search(ALICE, "refund thirty days", mode="hybrid_rerank", k=3)
    assert time.perf_counter() - started < 1.5
    assert doc_ids(r)[0] == "refund" and r.trace["degraded"] is True


def test_malformed_reranker_scores_degrade():
    class Short:
        name = "short"

        def score(self, query, texts):
            return [1.0]

    r = make(reranker=Short()).search(ALICE, "refund thirty days", mode="hybrid_rerank", k=3)
    assert r.trace["degraded"] is True and doc_ids(r)[0] == "refund"


def test_primary_rewriter_failure_falls_back_to_rules():
    r = make(rewriter=Boom()).search(ALICE, "How many days for refunds?", mode="hybrid_rerank_rewrite", k=3)
    assert doc_ids(r)[0] == "refund"
    assert r.trace["degraded"] is True


def test_all_rewriters_failing_still_searches_with_the_original_query():
    r = make(rewriter=Boom(), fallback_rewriter=Boom()).search(ALICE, "refund thirty days", mode="hybrid_rerank_rewrite", k=3)
    assert doc_ids(r)[0] == "refund" and r.trace["degraded"] is True


def test_rewriter_returning_garbage_is_ignored():
    class Garbage:
        def rewrite(self, query, history=()):
            return ["something unrelated", 7]

    r = make(rewriter=Garbage(), fallback_rewriter=Boom()).search(ALICE, "refund thirty days", mode="hybrid_rerank_rewrite", k=3)
    assert doc_ids(r)[0] == "refund"


def test_one_retriever_failing_degrades_to_the_other(monkeypatch):
    p = make()
    import retrieval.pipeline as pipeline

    def broken_dense(*a, **k):
        raise ConnectionError("vector db down")

    monkeypatch.setattr(pipeline, "dense_search", broken_dense)
    r = p.search(ALICE, "refund thirty days", mode="hybrid", k=3)
    assert doc_ids(r)[0] == "refund"
    assert r.trace["degraded"] is True
    assert [s["status"] for s in r.trace["stages"] if s["name"] == "dense"] == ["failed"]


def test_every_retriever_failing_raises_instead_of_returning_unfiltered_data(monkeypatch):
    import retrieval.pipeline as pipeline

    def broken(*a, **k):
        raise ConnectionError("down")

    monkeypatch.setattr(pipeline, "dense_search", broken)
    monkeypatch.setattr(pipeline, "bm25_search", broken)
    with pytest.raises(RetrievalError):
        make().search(ALICE, "refund", mode="hybrid", k=3)
    with pytest.raises(RetrievalError):
        make().search(ALICE, "refund", mode="vector", k=3)


# --- rewriting, memory and caching of rewrites -------------------------------------------------


def test_follow_up_query_uses_session_history():
    p = make()
    p.search(ALICE, "How do refunds work?", mode="hybrid_rerank_rewrite", k=3, session_id="s1")
    r = p.search(ALICE, "what about the days?", mode="hybrid_rerank_rewrite", k=3, session_id="s1")
    assert doc_ids(r)[0] == "refund"
    assert p.memory.recent_queries("t1", "alice", "s1") == ["How do refunds work?", "what about the days?"]


def test_memory_is_not_shared_between_users_or_sessions():
    p = make()
    p.search(ALICE, "How do refunds work?", mode="hybrid", k=3, session_id="s1")
    bob = Identity("t1", "bob", frozenset({"all"}))
    assert p.memory.recent_queries("t1", "bob", "s1") == []
    p.search(bob, "orders", mode="hybrid", k=3, session_id="s1")
    assert p.memory.recent_queries("t1", "alice", "s1") == ["How do refunds work?"]


def test_without_session_nothing_is_remembered():
    p = make()
    p.search(ALICE, "refund", mode="hybrid", k=3)
    assert p.memory.recent_queries("t1", "alice", "") == []


def test_rewrites_are_cached_per_scope():
    calls = []

    class Counting:
        def rewrite(self, query, history=()):
            calls.append(query)
            return [query, query + " extra"]

    p = make(rewriter=Counting())
    p.search(ALICE, "refund thirty days", mode="hybrid_rerank_rewrite", k=3)
    p.search_cache.clear()
    p.search(ALICE, "refund thirty days", mode="hybrid_rerank_rewrite", k=3)
    assert calls == ["refund thirty days"], "second request should reuse the cached rewrite"
    p.search(Identity("t1", "bob", frozenset({"all"})), "refund thirty days", mode="hybrid_rerank_rewrite", k=3)
    assert len(calls) == 2, "a different scope must not reuse another scope's rewrite"


def test_degraded_rewrites_are_not_cached():
    calls = []

    class FailsOnce:
        def rewrite(self, query, history=()):
            calls.append(1)
            if len(calls) == 1:
                raise RuntimeError("flaky")
            return [query]

    p = make(rewriter=FailsOnce())
    p.search(ALICE, "refund", mode="hybrid_rerank_rewrite", k=3)
    p.search_cache.clear()
    p.search(ALICE, "refund", mode="hybrid_rerank_rewrite", k=3)
    assert len(calls) == 2


# --- answers -----------------------------------------------------------------------------------


def test_answer_cites_only_permitted_documents():
    a = make().answer(ALICE, "What is the refund policy?")
    assert {c[0] for c in a.answer.citations} <= {"refund", "ship", "vpn"}
    assert "thirty days" in a.answer.text
    assert "zqxsecret99" not in a.answer.text


def test_answer_with_no_accessible_context_is_not_found_and_skips_the_model():
    class Exploding:
        def answer(self, query, hits):
            raise AssertionError("model must not be called without context")

    p = make(answerer=Exploding())
    a = p.answer(Identity("t9", "x", frozenset({"all"})), "What is the refund policy?")
    assert a.answer.text == NOT_FOUND and a.answer.citations == []


def test_answer_model_failure_falls_back_to_extractive():
    class Failing:
        def answer(self, query, hits):
            raise RuntimeError("model down")

    a = make(answerer=Failing()).answer(ALICE, "What is the refund policy?")
    assert a.answer.fallback_used and a.answer.citations
    assert a.trace["degraded"] is True


def test_answer_rechecks_acl_before_the_model_sees_text():
    seen = []

    class Spy:
        def answer(self, query, hits):
            seen.extend(h.chunk.doc_id for h in hits)
            return ExtractiveAnswerer().answer(query, hits)

    p = make(answerer=Spy())
    real_search = p.search

    def leaky_search(identity, query, **kw):
        res = real_search(identity, query, **kw)
        exec_chunk = p.store._tenants["t1"]["exec"][0]
        from retrieval.models import Hit

        res.hits.insert(0, Hit(exec_chunk, 9.9))
        return res

    p.search = leaky_search
    p.answer(ALICE, "executive refunds unlimited")
    assert "exec" not in seen


# --- factory -----------------------------------------------------------------------------------


def test_build_pipeline_defaults_work_offline():
    p = build_pipeline(Settings(jwt_secret="x"))
    p.store.upsert("t1", "d", "Refunds take thirty days.", acl_groups=["all"])
    assert doc_ids(p.search(ALICE, "refund days", mode="hybrid_rerank_rewrite", k=3)) == ["d"]


# --- revocation while a request is in flight (security audit M1) -------------------------------


class RevokingReranker:
    """Revokes a document's access in the middle of the request, as a concurrent admin would."""

    name = "revoking"

    def __init__(self, action):
        self.action, self.pipeline = action, None

    def score(self, query, texts):
        self.action(self.pipeline.store)
        return [1.0] * len(texts)


def revoke_acl(store):
    store.set_acl("t1", "refund", [], ["nobody"])


def delete_doc(store):
    store.delete("t1", "refund")


@pytest.mark.parametrize("action", [revoke_acl, delete_doc], ids=["acl-revoked", "deleted"])
def test_search_honours_a_revocation_that_happens_mid_request(action):
    rr = RevokingReranker(action)
    p = make(reranker=rr)
    rr.pipeline = p
    res = p.search(ALICE, "refund thirty days", mode="hybrid_rerank", k=5)
    assert "refund" not in doc_ids(res), "a document revoked mid-request was still returned"
    assert res.trace["degraded"] is True


@pytest.mark.parametrize("action", [revoke_acl, delete_doc], ids=["acl-revoked", "deleted"])
def test_answer_never_shows_the_model_a_document_revoked_after_retrieval(action):
    seen = []

    class Spy:
        def answer(self, query, hits):
            seen.extend(h.chunk.doc_id for h in hits)
            return ExtractiveAnswerer().answer(query, hits)

    p = make(answerer=Spy())
    real_search = p.search

    def search_then_revoke(identity, query, **kw):
        result = real_search(identity, query, **kw)
        assert "refund" in doc_ids(result), "precondition: retrieval returned the document"
        action(p.store)
        return result

    p.search = search_then_revoke
    p.answer(ALICE, "refund thirty days")
    assert "refund" not in seen, "the model saw a document that had been revoked before generation"


def test_reingested_content_is_not_served_from_a_stale_snapshot():
    rr = RevokingReranker(lambda store: store.upsert("t1", "refund", "Completely different replacement text.", acl_groups=["all"]))
    p = make(reranker=rr)
    rr.pipeline = p
    res = p.search(ALICE, "refund thirty days", mode="hybrid_rerank", k=5)
    assert all("thirty days" not in h.chunk.text for h in res.hits), "old text of a replaced document was returned"


def test_recheck_note_does_not_reveal_how_many_chunks_were_hidden():
    p = make()
    leaky = p.store.visible
    p.store.visible = lambda identity: leaky(identity) + list(p.store._tenants["t1"]["exec"])
    res = p.search(ALICE, "executive refunds unlimited zqxsecret99", mode="hybrid", k=10)
    notes = " ".join(res.trace["notes"])
    assert "acl" in notes.lower() and not any(ch.isdigit() for ch in notes), "notes must not leak counts of unreadable chunks"


def test_bm25_query_terms_are_capped(monkeypatch):
    import retrieval.pipeline as pipeline

    seen = []
    real = pipeline.bm25_search
    monkeypatch.setattr(pipeline, "bm25_search", lambda terms, chunks, k: seen.append(len(terms)) or real(terms, chunks, k))
    p = make(Settings(jwt_secret="x", max_query_terms=8))
    long_query = "refunds " + " ".join(f"filler{i}" for i in range(200))
    p.search(ALICE, long_query, mode="hybrid", k=3)
    assert seen and max(seen) <= 8
    top = p._bm25(long_query, p.store.visible(ALICE))[0][0]
    assert top.doc_id == "refund", "the leading terms must still be searched"
