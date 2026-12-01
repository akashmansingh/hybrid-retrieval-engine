"""Live integration tests against Qdrant and OpenSearch containers (Stage 14).

Skipped locally unless Qdrant and OpenSearch are reachable, or fails if HRE_DUAL_REQUIRED=1.
"""

from __future__ import annotations

import os
import uuid

import httpx
import pytest

from retrieval.coordinator import IndexCoordinator
from retrieval.embed import HashingEmbedder
from retrieval.opensearch_adapter import OpenSearchAdapter
from retrieval.qdrant_adapter import QdrantAdapter
from security.auth import Identity

pytestmark = pytest.mark.dual

QDRANT_URL = os.getenv("HRE_QDRANT_URL", "http://localhost:6333")
OPENSEARCH_URL = os.getenv("HRE_OPENSEARCH_URL", "http://localhost:9200")
REQUIRED = os.getenv("HRE_DUAL_REQUIRED") == "1"


@pytest.fixture()
def dual_coordinator():
    try:
        q_ok = httpx.get(f"{QDRANT_URL}/healthz", timeout=3.0).status_code == 200
        o_ok = httpx.get(f"{OPENSEARCH_URL}/_cluster/health", timeout=3.0).status_code == 200
        if not (q_ok and o_ok):
            raise RuntimeError("backends returned non-200 health status")
    except Exception as exc:  # noqa: BLE001
        msg = f"Qdrant/OpenSearch not reachable ({QDRANT_URL}, {OPENSEARCH_URL}): {exc}"
        if REQUIRED:
            pytest.fail(msg)
        pytest.skip(msg)

    suffix = uuid.uuid4().hex[:8]
    embedder = HashingEmbedder()
    qdrant = QdrantAdapter(QDRANT_URL, collection=f"hre_test_{suffix}")
    opensearch = OpenSearchAdapter(OPENSEARCH_URL, index=f"hre_test_{suffix}")
    qdrant.ensure_collection(embedder.dim)
    opensearch.ensure_index()

    coord = IndexCoordinator(embedder, qdrant, opensearch)
    yield coord

    qdrant.close()
    opensearch.close()


def test_live_qdrant_and_opensearch_prefilter_acl_and_delete(dual_coordinator: IndexCoordinator) -> None:
    token = f"canary{uuid.uuid4().hex[:10]}"
    dual_coordinator.upsert("t1", "doc_eng", f"Engineering architecture {token}", acl_groups=["eng"])
    dual_coordinator.upsert("t1", "doc_sales", f"Sales playbook {token}", acl_groups=["sales"])
    dual_coordinator.upsert("t2", "doc_other", f"Tenant two secret {token}", acl_groups=["eng"])

    alice_eng = Identity("t1", "alice", frozenset({"eng"}))
    q_vec = dual_coordinator.embedder.embed([token])[0]

    dense_hits = dual_coordinator.search_dense(alice_eng, q_vec, k=10)
    bm25_hits = dual_coordinator.search_bm25(alice_eng, [token], k=10)
    assert {c.doc_id for c, _ in dense_hits} == {"doc_eng"}
    assert {c.doc_id for c, _ in bm25_hits} == {"doc_eng"}

    # Revoke eng -> grant sales, verify fail-closed + updated retrieval
    assert dual_coordinator.set_acl("t1", "doc_eng", acl_users=[], acl_groups=["sales"])
    assert dual_coordinator.search_dense(alice_eng, q_vec, k=10) == []
    assert dual_coordinator.search_bm25(alice_eng, [token], k=10) == []

    sam_sales = Identity("t1", "sam", frozenset({"sales"}))
    assert {c.doc_id for c, _ in dual_coordinator.search_bm25(sam_sales, [token], k=10)} == {"doc_eng", "doc_sales"}

    # Delete doc_eng and confirm removal from both indexes
    assert dual_coordinator.delete("t1", "doc_eng")
    assert {c.doc_id for c, _ in dual_coordinator.search_dense(sam_sales, q_vec, k=10)} == {"doc_sales"}
    assert {c.doc_id for c, _ in dual_coordinator.search_bm25(sam_sales, [token], k=10)} == {"doc_sales"}
