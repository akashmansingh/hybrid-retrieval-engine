"""API contract: health, response shape, validation, trace stages per mode."""

import pytest

from helpers import canary, memo

TRACE_STAGES = [
    ("vector", ["dense"], ["bm25", "rrf", "rerank", "rewrite"]),
    ("hybrid", ["dense", "bm25", "rrf"], ["rerank", "rewrite"]),
    ("hybrid_rerank", ["dense", "bm25", "rrf", "rerank"], ["rewrite"]),
    pytest.param(
        "hybrid_rerank_rewrite",
        ["rewrite", "dense", "bm25", "rrf", "rerank"],
        [],
        marks=pytest.mark.llm,
    ),
]


@pytest.fixture()
def seeded(api, tenant):
    c = canary()
    api.ingest_ok(tenant.admin(), tenant.doc("d1"), memo(c), acl_groups=["all"])
    return {"user": tenant.user("u1", ["all"]), "canary": c, "query": memo(c)}


def test_health(api):
    r = api.client.get("/health")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_ingest_reports_chunk_count(api, tenant):
    r = api.ingest(tenant.admin(), tenant.doc("d1"), memo(canary()), acl_groups=["all"])
    assert r.status_code in (200, 201)
    body = r.json()
    assert body["doc_id"] == tenant.doc("d1")
    assert body["chunks"] >= 1


def test_search_response_shape(api, seeded):
    r = api.search(seeded["user"], seeded["query"], mode="hybrid", k=5)
    assert r.status_code == 200
    body = r.json()
    assert {"results", "trace"} <= set(body)
    assert body["results"], "expected at least one result"
    for item in body["results"]:
        assert {"doc_id", "chunk_id", "score", "text"} <= set(item)
        assert isinstance(item["score"], (int, float))


@pytest.mark.parametrize("k", [0, -1, 1001])
def test_invalid_k_rejected(api, seeded, k):
    assert api.search(seeded["user"], seeded["query"], k=k).status_code == 422


def test_unknown_mode_rejected(api, seeded):
    assert api.search(seeded["user"], seeded["query"], mode="magic").status_code == 422


def test_empty_query_rejected(api, seeded):
    assert api.search(seeded["user"], "", mode="hybrid").status_code == 422


@pytest.mark.parametrize("mode,present,absent", TRACE_STAGES)
def test_trace_stages_per_mode(api, seeded, mode, present, absent):
    r = api.search(seeded["user"], seeded["query"], mode=mode, k=5)
    assert r.status_code == 200
    stages = r.json()["trace"]["stages"]
    names = [s["name"] for s in stages]
    for name in present:
        assert name in names, f"{mode}: missing stage {name}, got {names}"
    for name in absent:
        assert name not in names, f"{mode}: unexpected stage {name}, got {names}"
    for s in stages:
        assert isinstance(s["count"], int)
