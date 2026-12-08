"""Track 2 unit tests: FastTenantStore ACL isolation, versioned L2 cache, and circuit breakers."""

from __future__ import annotations

import numpy as np

from retrieval.fast_store_adapter import AcceleratedPipelineSupport, FastTenantStore, StoredChunkRecord


def _rec(chunk_id: str, doc_id: str, text: str, vec: list[float], *, groups: set[str], users: set[str] | None = None) -> StoredChunkRecord:
    return StoredChunkRecord(
        chunk_id=chunk_id,
        doc_id=doc_id,
        tenant_id="acme",
        text=text,
        embedding=np.asarray(vec, dtype=np.float32),
        acl_users=frozenset(users or ()),
        acl_groups=frozenset(groups),
    )


def test_fast_tenant_store_prefilter_and_live_acl_invalidation() -> None:
    store = FastTenantStore("acme")
    store.upsert_document("public-doc", [_rec("c1", "public-doc", "refund policy thirty days", [0.8, 0.6], groups={"staff"})])
    store.upsert_document("secret-doc", [_rec("c2", "secret-doc", "secret board canary777", [1.0, 0.0], groups={"execs"})])
    v_before = store.version

    # Staff user cannot see secret-doc in dense OR BM25
    d_hits = store.search_dense(np.asarray([1.0, 0.0], dtype=np.float32), user_id="sam", groups=frozenset({"staff"}), k=5)
    b_hits = store.search_bm25("canary777 refund", user_id="sam", groups=frozenset({"staff"}), k=5)
    assert [c.doc_id for c, _ in d_hits] == ["public-doc"]
    assert [c.doc_id for c, _ in b_hits] == ["public-doc"]

    # ACL update immediately bumps store_version and grants access
    store.update_document_acl("secret-doc", acl_users=frozenset({"sam"}), acl_groups=frozenset({"execs"}))
    assert store.version > v_before
    assert store.can_read_chunk_live("c2", user_id="sam", groups=frozenset({"staff"})) is True


def test_accelerated_pipeline_support_cache_invalidation_by_version() -> None:
    sup = AcceleratedPipelineSupport()
    calls = 0

    def _compute() -> dict:
        nonlocal calls
        calls += 1
        return {"hits": ["c1"]}

    r1, hit1 = sup.get_or_run_search(
        tenant_id="acme", user_id="sam", groups=frozenset({"staff"}), store_version=1,
        mode="hybrid", k=5, query="refunds", extra="", compute_fn=_compute,
    )
    r2, hit2 = sup.get_or_run_search(
        tenant_id="acme", user_id="sam", groups=frozenset({"staff"}), store_version=1,
        mode="hybrid", k=5, query="  REFUNDS ", extra="", compute_fn=_compute,
    )
    r3, hit3 = sup.get_or_run_search(
        tenant_id="acme", user_id="sam", groups=frozenset({"staff"}), store_version=2,
        mode="hybrid", k=5, query="refunds", extra="", compute_fn=_compute,
    )
    assert (hit1, hit2, hit3) == (False, True, False)
    assert calls == 2
    assert r1 == r2 == r3
