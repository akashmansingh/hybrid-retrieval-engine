"""Retrieval behaviour: lexical exact match, semantic match, ordering and bounds."""

import pytest

from helpers import LLM_ENABLED, MODES, canary, doc_ids, memo

DISTRACTORS = [
    "Quarterly revenue grew modestly while operating costs remained flat.",
    "The marketing team scheduled a webinar on brand positioning for next spring.",
    "Server maintenance windows are announced two weeks in advance by the platform team.",
    "Employees must complete annual security awareness training before the deadline.",
    "The cafeteria menu rotates weekly and includes vegetarian options.",
    "Travel expenses over the approved limit require written manager sign-off.",
    "The data warehouse migration finished and dashboards were repointed.",
    "New hires receive laptops during their first week of onboarding.",
]

ACTIVE_MODES = [m for m in MODES if LLM_ENABLED or m != "hybrid_rerank_rewrite"]


@pytest.fixture()
def corpus(api, tenant):
    admin = tenant.admin()
    for i, text in enumerate(DISTRACTORS):
        api.ingest_ok(admin, tenant.doc(f"noise{i}"), text, acl_groups=["all"])
    return tenant, tenant.user("u", ["all"])


def test_exact_rare_token_ranks_in_top3_for_hybrid(api, corpus):
    tenant, user = corpus
    c = canary()
    target = tenant.doc("target")
    api.ingest_ok(tenant.admin(), target, memo(c), acl_groups=["all"])

    for mode in ("hybrid", "hybrid_rerank"):
        top = doc_ids(api.search(user, c, mode=mode, k=3))
        assert target in top, f"{mode}: exact token query missed the target, got {top}"


@pytest.mark.skipif(
    __import__("os").getenv("HRE_EMBEDDER", "hashing") == "hashing",
    reason="semantic paraphrase matching requires a semantic embedder (e.g. HRE_EMBEDDER=sentence-transformers)",
)
def test_semantic_paraphrase_is_found(api, corpus):
    tenant, user = corpus
    target = tenant.doc("cat")
    api.ingest_ok(
        tenant.admin(),
        target,
        "The cat sat quietly on the warm windowsill in the afternoon sun.",
        acl_groups=["all"],
    )
    query = "a feline resting near a sunny window ledge"

    for mode in ("vector", "hybrid"):
        top = doc_ids(api.search(user, query, mode=mode, k=3))
        assert target in top, f"{mode}: paraphrase query missed the target, got {top}"


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_result_count_is_bounded_by_k(api, corpus, mode):
    _, user = corpus
    for k in (1, 3, 5):
        r = api.search(user, "security training and onboarding", mode=mode, k=k)
        assert len(doc_ids(r)) <= k


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_scores_are_sorted_descending(api, corpus, mode):
    _, user = corpus
    r = api.search(user, "manager approval for travel expenses", mode=mode, k=8)
    scores = [x["score"] for x in r.json()["results"]]
    assert scores == sorted(scores, reverse=True)


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_no_duplicate_chunks_in_results(api, corpus, mode):
    _, user = corpus
    r = api.search(user, "platform maintenance announcements", mode=mode, k=8)
    chunk_ids = [x["chunk_id"] for x in r.json()["results"]]
    assert len(chunk_ids) == len(set(chunk_ids))


def test_empty_tenant_returns_empty_results_not_error(api, tenant):
    r = api.search(tenant.user("u", ["all"]), "anything at all", mode="hybrid", k=5)
    assert r.status_code == 200
    assert r.json()["results"] == []
