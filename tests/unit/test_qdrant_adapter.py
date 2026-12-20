from collections import Counter
import json

import httpx
import numpy as np

from retrieval.models import Chunk
from retrieval.qdrant_adapter import QdrantAdapter, acl_filter_payload, point_id_for
from security.auth import Identity


def _chunk(tenant: str, doc_id: str, chunk_id: str, text: str, users=(), groups=()) -> Chunk:
    return Chunk(
        tenant_id=tenant,
        doc_id=doc_id,
        chunk_id=chunk_id,
        text=text,
        acl_users=frozenset(users),
        acl_groups=frozenset(groups),
        vector=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        tf=Counter({"alpha": 1}),
        length=1,
        terms=frozenset({"alpha"}),
    )


def test_acl_filter_payload_pushes_tenant_and_acl_into_qdrant_filter() -> None:
    ident = Identity("t1", "alice", frozenset({"eng", "sec"}))
    flt = acl_filter_payload(ident)
    assert {"key": "tenant_id", "match": {"value": "t1"}} in flt["must"]
    should = flt["must"][1]["should"]
    assert {"key": "acl_users", "match": {"any": ["alice"]}} in should
    assert {"key": "acl_groups", "match": {"any": ["eng", "sec"]}} in should


def test_qdrant_adapter_ensure_upsert_search_set_acl_and_delete() -> None:
    calls: list[tuple[str, str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode()) if request.content else {}
        calls.append((request.method, request.url.path, body))
        if request.url.path.endswith("/points/search"):
            return httpx.Response(
                200,
                json={
                    "result": [
                        {
                            "id": point_id_for("t1", "d1#0"),
                            "score": 0.91,
                            "payload": {
                                "tenant_id": "t1",
                                "doc_id": "d1",
                                "chunk_id": "d1#0",
                                "text": "hello qdrant",
                                "acl_users": ["alice"],
                                "acl_groups": ["eng"],
                            },
                        }
                    ]
                },
            )
        return httpx.Response(200, json={"result": {"status": "ok"}})

    adapter = QdrantAdapter("http://qdrant.local:6333", "hre_chunks", transport=httpx.MockTransport(handler))
    adapter.ensure_collection(vector_dim=3)
    adapter.upsert_chunks([_chunk("t1", "d1", "d1#0", "hello qdrant", users=["alice"], groups=["eng"])])

    ident = Identity("t1", "alice", frozenset({"eng"}))
    hits = adapter.search(ident, np.array([1.0, 0.0, 0.0], dtype=np.float32), k=5)
    assert len(hits) == 1
    assert hits[0][0].chunk_id == "d1#0"
    assert hits[0][1] == 0.91
    assert hits[0][0].terms == frozenset({"hello", "qdrant"})
    assert hits[0][0].tf == Counter({"hello": 1, "qdrant": 1})
    assert hits[0][0].length == 2

    adapter.set_acl("t1", "d1", ["bob"], ["sales"])
    adapter.delete_doc("t1", "d1")

    paths = [p for _, p, _ in calls]
    assert "/collections/hre_chunks" in paths
    assert "/collections/hre_chunks/index" in paths
    assert "/collections/hre_chunks/points" in paths
    assert "/collections/hre_chunks/points/search" in paths
    assert "/collections/hre_chunks/points/payload" in paths
    assert "/collections/hre_chunks/points/delete" in paths


def test_qdrant_409_verifies_dim_and_distance_and_handles_null_result_and_batches() -> None:
    import pytest

    put_batches: list[int] = []

    def mismatch_handler(request: httpx.Request) -> httpx.Response:
        if request.method == "PUT":
            return httpx.Response(409, json={"status": {"error": "exists"}})
        return httpx.Response(200, json={"result": {"config": {"params": {"vectors": {"size": 768, "distance": "Dot"}}}}})

    bad = QdrantAdapter("http://qdrant.local:6333", "c", transport=httpx.MockTransport(mismatch_handler))
    with pytest.raises(RuntimeError, match="mismatch"):
        bad.ensure_collection(vector_dim=3)

    def ok_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/points/search"):
            return httpx.Response(200, json={"result": None})
        if request.url.path.endswith("/points") and request.method == "PUT":
            body = json.loads(request.content.decode())
            put_batches.append(len(body["points"]))
        return httpx.Response(200, json={"result": {"status": "ok"}})

    good = QdrantAdapter("http://qdrant.local:6333", "c", transport=httpx.MockTransport(ok_handler))
    good.upsert_chunks([_chunk("t1", "d1", f"d1#{i}", "txt") for i in range(300)])
    assert put_batches == [256, 44]
    assert good.search(Identity("t1", "alice", frozenset({"eng"})), np.array([1.0, 0.0, 0.0], dtype=np.float32), 5) == []


def test_qdrant_point_id_no_delimiter_collision_and_filters_nan_score() -> None:
    assert point_id_for("org", "team\0doc#0") != point_id_for("org\0team", "doc#0")

    def nan_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "application/json"},
            content=b'{"result":[{"id":"1","score":NaN,"payload":{"tenant_id":"t1","doc_id":"d1","chunk_id":"c1","text":"x"}}]}',
        )

    adapter = QdrantAdapter("http://qdrant.local:6333", "c", transport=httpx.MockTransport(nan_handler))
    assert adapter.search(Identity("t1", "alice", frozenset({"eng"})), np.array([1.0, 0.0, 0.0], dtype=np.float32), 5) == []

