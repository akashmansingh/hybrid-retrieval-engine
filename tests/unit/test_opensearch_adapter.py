from collections import Counter
import json

import httpx
import numpy as np
import pytest

from retrieval.models import Chunk
from retrieval.opensearch_adapter import OpenSearchAdapter, acl_bool_filter, doc_key
from security.auth import Identity


def _chunk(tenant: str, doc_id: str, chunk_id: str, text: str, users=(), groups=()) -> Chunk:
    return Chunk(
        tenant_id=tenant,
        doc_id=doc_id,
        chunk_id=chunk_id,
        text=text,
        acl_users=frozenset(users),
        acl_groups=frozenset(groups),
        vector=np.empty(0, dtype=np.float32),
        tf=Counter({"hybrid": 1}),
        length=1,
        terms=frozenset({"hybrid"}),
    )


def test_acl_bool_filter_pushes_tenant_and_acl_into_opensearch_query() -> None:
    ident = Identity("t1", "alice", frozenset({"eng"}))
    flt = acl_bool_filter(ident)
    assert "bool" in flt
    clauses = flt["bool"]["filter"]
    assert {"term": {"tenant_id": "t1"}} in clauses
    acl_clause = clauses[1]["bool"]
    assert acl_clause["minimum_should_match"] == 1
    assert {"terms": {"acl_users": ["alice"]}} in acl_clause["should"]
    assert {"terms": {"acl_groups": ["eng"]}} in acl_clause["should"]


def test_doc_key_avoids_delimiter_collisions() -> None:
    assert doc_key("org", "team::doc#0") != doc_key("org::team", "doc#0")


def test_opensearch_adapter_bulk_upsert_search_acl_and_delete() -> None:
    calls: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        calls.append((request.method, request.url.path))
        if request.url.path == "/hre_chunks" and request.method == "HEAD":
            return httpx.Response(404)
        if request.url.path == "/_bulk":
            assert request.headers["content-type"] == "application/x-ndjson"
            return httpx.Response(200, json={"errors": False, "items": []})
        if request.url.path == "/hre_chunks/_search":
            body = json.loads(request.content.decode())
            assert body["query"]["bool"]["filter"]
            return httpx.Response(
                200,
                json={
                    "hits": {
                        "hits": [
                            {
                                "_score": 4.2,
                                "_source": {
                                    "tenant_id": "t1",
                                    "doc_id": "d1",
                                    "chunk_id": "d1#0",
                                    "text": "hybrid bm25 text",
                                    "acl_users": ["alice"],
                                    "acl_groups": ["eng"],
                                },
                            }
                        ]
                    }
                },
            )
        if request.url.path == "/hre_chunks/_update_by_query":
            assert request.url.params["conflicts"] == "proceed"
            assert request.url.params["refresh"] == "true"
            body = json.loads(request.content.decode())
            assert body["script"]["params"] == {"users": ["bob"], "groups": ["sales"]}
        return httpx.Response(200, json={"acknowledged": True})

    adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(handler))
    adapter.ensure_index()
    adapter.upsert_chunks([_chunk("t1", "d1", "d1#0", "hybrid bm25 text", users=["alice"], groups=["eng"])])

    ident = Identity("t1", "alice", frozenset({"eng"}))
    hits = adapter.search(ident, ["hybrid", "bm25"], k=5)
    assert len(hits) == 1
    assert hits[0][0].chunk_id == "d1#0"
    assert hits[0][1] == 4.2
    assert hits[0][0].terms == frozenset({"hybrid", "bm25", "text"})
    assert hits[0][0].tf == Counter({"hybrid": 1, "bm25": 1, "text": 1})
    assert hits[0][0].length == 3

    adapter.set_acl("t1", "d1", ["bob"], ["sales"])
    adapter.delete_doc("t1", "d1")

    assert ("PUT", "/hre_chunks") in calls
    assert ("POST", "/_bulk") in calls
    assert ("POST", "/hre_chunks/_search") in calls
    assert ("POST", "/hre_chunks/_update_by_query") in calls
    assert ("POST", "/hre_chunks/_delete_by_query") in calls


def test_opensearch_bulk_errors_raise_runtime_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"errors": True, "items": [{"index": {"error": "mapper_parsing_exception"}}]})

    adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError):
        adapter.upsert_chunks([_chunk("t1", "d1", "d1#0", "bad")])


def test_opensearch_delete_and_set_acl_check_failures_and_conflicts() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/_delete_by_query"):
            return httpx.Response(200, json={"failures": [{"reason": "shard_failed"}], "version_conflicts": 0})
        return httpx.Response(200, json={"failures": [], "version_conflicts": 2})

    adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError):
        adapter.delete_doc("t1", "d1")
    with pytest.raises(RuntimeError):
        adapter.set_acl("t1", "d1", ["bob"], [])


def test_opensearch_400_only_ignores_already_exists_and_batches_and_handles_null_hits() -> None:
    bulk_batches: list[int] = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "HEAD":
            return httpx.Response(404)
        if request.method == "PUT":
            return httpx.Response(400, json={"error": {"type": "mapper_parsing_exception"}})
        if request.url.path == "/_bulk":
            bulk_batches.append(len(request.content.decode().strip().splitlines()) // 2)
            return httpx.Response(200, json={"errors": False, "items": []})
        return httpx.Response(200, json={"hits": None})

    adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError, match="400"):
        adapter.ensure_index()

    adapter.upsert_chunks([_chunk("t1", "d1", f"d1#{i}", "txt") for i in range(300)])
    assert bulk_batches == [256, 44]
    assert adapter.search(Identity("t1", "alice", frozenset({"eng"})), ["txt"], 5) == []


def test_opensearch_rejects_timed_out_shard_failures_and_bad_mappings_and_nan_score() -> None:
    def timeout_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/_mapping"):
            return httpx.Response(
                200,
                json={"hre_chunks": {"mappings": {"properties": {"tenant_id": {"type": "keyword"}, "doc_id": {"type": "keyword"}, "acl_users": {"type": "keyword"}, "acl_groups": {"type": "text"}}}}},
            )
        if request.method == "HEAD":
            return httpx.Response(200)
        if request.url.path.endswith("/_search"):
            return httpx.Response(
                200,
                json={
                    "timed_out": False,
                    "_shards": {"failed": 0},
                    "hits": {"hits": [{"_score": float("nan"), "_source": {"tenant_id": "t1", "doc_id": "d1", "chunk_id": "c1", "text": "x"}}]},
                },
            )
        return httpx.Response(200, json={"timed_out": True, "failures": [], "version_conflicts": 0})

    adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(RuntimeError, match="mapping|keyword"):
        adapter.ensure_index()
    with pytest.raises(RuntimeError, match="timed out"):
        adapter.delete_doc("t1", "d1")
    with pytest.raises(RuntimeError, match="timed out"):
        adapter.set_acl("t1", "d1", ["bob"], [])

    # Also test NaN handling using raw JSON bytes ("NaN" isn't valid strict JSON, httpx allows or pass content)
    def nan_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b'{"timed_out":false,"_shards":{"failed":0},"hits":{"hits":[{"_score":NaN,"_source":{"tenant_id":"t1","doc_id":"d1","chunk_id":"c1","text":"x"}}]}}',
        )

    nan_adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(nan_handler))
    assert nan_adapter.search(Identity("t1", "alice", frozenset({"eng"})), ["x"], 5) == []

    def shard_fail_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"timed_out": False, "_shards": {"failed": 1}, "hits": {"hits": []}})

    sf_adapter = OpenSearchAdapter("http://opensearch.local:9200", "hre_chunks", transport=httpx.MockTransport(shard_fail_handler))
    with pytest.raises(RuntimeError, match="shard"):
        sf_adapter.search(Identity("t1", "alice", frozenset({"eng"})), ["x"], 5)

