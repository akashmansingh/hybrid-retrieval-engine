"""Live Qdrant tests that call the adapter directly, with no coordinator recheck in between.

`test_11` goes through `IndexCoordinator.search_*`, which drops anything `readable_now` rejects, so a broken Qdrant
filter would be hidden by the recheck and show up only as lost recall. These tests look at the raw backend answer.

Skipped unless Qdrant is reachable, or fails if HRE_DUAL_REQUIRED=1. Needs only Qdrant, not OpenSearch.
"""

from __future__ import annotations

import os
import uuid
from collections import Counter
from collections.abc import Iterator

import httpx
import pytest

from retrieval.embed import HashingEmbedder
from retrieval.models import Chunk
from retrieval.qdrant_adapter import QdrantAdapter
from retrieval.text import tokenize
from security.auth import Identity

pytestmark = pytest.mark.dual

QDRANT_URL = os.getenv("HRE_QDRANT_URL", "http://localhost:6333")
REQUIRED = os.getenv("HRE_DUAL_REQUIRED") == "1"
EMBEDDER = HashingEmbedder()


@pytest.fixture()
def collection() -> Iterator[str]:
    try:
        if httpx.get(f"{QDRANT_URL}/healthz", timeout=3.0).status_code != 200:
            raise RuntimeError("non-200 health status")
    except Exception as exc:  # noqa: BLE001
        msg = f"Qdrant not reachable ({QDRANT_URL}): {exc}"
        if REQUIRED:
            pytest.fail(msg)
        pytest.skip(msg)
    name = f"hre_test_{uuid.uuid4().hex[:8]}"
    yield name
    httpx.delete(f"{QDRANT_URL}/collections/{name}", timeout=10.0)


@pytest.fixture()
def adapter(collection: str) -> Iterator[QdrantAdapter]:
    qdrant = QdrantAdapter(QDRANT_URL, collection)
    qdrant.ensure_collection(EMBEDDER.dim)
    yield qdrant
    qdrant.close()


def _chunk(tenant: str, doc_id: str, text: str, groups: tuple[str, ...] = (), users: tuple[str, ...] = (), n: int = 0) -> Chunk:
    tokens = tokenize(text)
    return Chunk(
        tenant_id=tenant,
        doc_id=doc_id,
        chunk_id=f"{doc_id}#{n}",
        text=text,
        acl_users=frozenset(users),
        acl_groups=frozenset(groups),
        vector=EMBEDDER.embed([text])[0],
        tf=Counter(tokens),
        length=len(tokens),
        terms=frozenset(tokens),
    )


def _search(adapter: QdrantAdapter, who: Identity, text: str, k: int = 50) -> list[Chunk]:
    return [c for c, _ in adapter.search(who, EMBEDDER.embed([text])[0], k)]


def test_raw_backend_never_returns_forbidden_chunks(adapter: QdrantAdapter) -> None:
    token = f"canary{uuid.uuid4().hex[:10]}"
    groups = {"t1": ("eng",), "t2": ("eng",), "t3": ("sales",)}
    for tenant, g in groups.items():
        for i in range(5):
            adapter.upsert_chunks([_chunk(tenant, f"{tenant}-doc{i}", f"{token} shared words {tenant} {i}", groups=g)])

    legit = Identity("t1", "alice", frozenset({"eng"}))
    intruder = Identity("t2", "mallory", frozenset({"eng", "sales"}))  # another tenant, holds every group
    outsider = Identity("t1", "olga", frozenset())  # same tenant, holds no group

    assert {c.tenant_id for c in _search(adapter, legit, token)} == {"t1"}
    assert {c.tenant_id for c in _search(adapter, intruder, token)} == {"t2"}
    assert _search(adapter, outsider, token) == []


def test_empty_acl_matches_nobody(adapter: QdrantAdapter) -> None:
    adapter.upsert_chunks([_chunk("t1", "locked", "locked document", groups=(), users=())])
    everyone = Identity("t1", "admin", frozenset({"eng", "sales", "all"}))
    assert _search(adapter, everyone, "locked document") == []


def test_identity_with_no_groups_can_still_read_a_document_granted_to_the_user(adapter: QdrantAdapter) -> None:
    adapter.upsert_chunks([_chunk("t1", "personal", "personal note", users=("alice",))])
    assert [c.doc_id for c in _search(adapter, Identity("t1", "alice", frozenset()), "personal note")] == ["personal"]
    assert _search(adapter, Identity("t1", "bob", frozenset()), "personal note") == []


def test_replacing_a_document_with_fewer_chunks_leaves_no_stale_points(adapter: QdrantAdapter) -> None:
    reader = Identity("t1", "alice", frozenset({"eng"}))
    adapter.upsert_chunks([_chunk("t1", "doc", f"part {i}", groups=("eng",), n=i) for i in range(3)])
    assert len(_search(adapter, reader, "part")) == 3

    adapter.delete_doc("t1", "doc")  # what IndexCoordinator does before re-upserting a replaced document
    adapter.upsert_chunks([_chunk("t1", "doc", "part 0", groups=("eng",), n=0)])
    assert [c.chunk_id for c in _search(adapter, reader, "part")] == ["doc#0"]


def test_server_reports_a_version_to_record_in_run_logs(adapter: QdrantAdapter) -> None:
    assert adapter.server_version()[0].isdigit()


def test_tenant_id_index_is_created_as_a_tenant_index(adapter: QdrantAdapter, collection: str) -> None:
    info = httpx.get(f"{QDRANT_URL}/collections/{collection}", timeout=10.0).json()["result"]
    schema = info["payload_schema"]["tenant_id"]
    assert "is_tenant" in str(schema), f"tenant_id index is not a tenant index: {schema}"


def test_ensure_collection_is_idempotent_and_upgrades_a_collection_with_plain_indexes(collection: str) -> None:
    """Existing deployments have plain keyword indexes; build_pipeline calls ensure_collection on every start.

    This is a characterization test: if Qdrant rejects changing an existing index, it fails and tells us that
    an explicit migration (drop and recreate the tenant_id index) is needed.
    """
    httpx.put(
        f"{QDRANT_URL}/collections/{collection}",
        json={"vectors": {"size": EMBEDDER.dim, "distance": "Cosine"}},
        timeout=10.0,
    ).raise_for_status()
    for field in ("tenant_id", "doc_id", "acl_users", "acl_groups"):
        httpx.put(
            f"{QDRANT_URL}/collections/{collection}/index",
            params={"wait": "true"},
            json={"field_name": field, "field_schema": "keyword"},
            timeout=10.0,
        ).raise_for_status()

    qdrant = QdrantAdapter(QDRANT_URL, collection)
    try:
        qdrant.ensure_collection(EMBEDDER.dim)
        qdrant.ensure_collection(EMBEDDER.dim)  # twice: restarts must be safe
    finally:
        qdrant.close()
