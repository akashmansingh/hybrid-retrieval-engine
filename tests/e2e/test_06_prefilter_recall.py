"""Pre-filter vs post-filter.

If ACLs were applied AFTER taking the top-K, a user with narrow access would get fewer than K results
even though enough permitted documents exist. Filters pushed into the index queries do not have this flaw.
"""

import pytest

from helpers import canary, doc_ids

N_ENG = 27
N_SALES = 3


@pytest.fixture()
def crowded(api, tenant):
    shared = canary()
    admin = tenant.admin()
    eng_docs, sales_docs = [], []
    for i in range(N_ENG):
        d = tenant.doc(f"eng{i}")
        api.ingest_ok(admin, d, f"Engineering note number {i} about {shared} and release planning.", acl_groups=["eng"])
        eng_docs.append(d)
    for i in range(N_SALES):
        d = tenant.doc(f"sales{i}")
        api.ingest_ok(admin, d, f"Sales note number {i} about {shared} and customer pipeline.", acl_groups=["sales"])
        sales_docs.append(d)
    return {"shared": shared, "sales_user": tenant.user("sam", ["sales"]), "sales_docs": set(sales_docs)}


@pytest.mark.parametrize("mode", ["vector", "hybrid", "hybrid_rerank"])
def test_narrow_acl_still_returns_all_permitted_docs(api, crowded, mode):
    r = api.search(crowded["sales_user"], crowded["shared"], mode=mode, k=3)
    ids = doc_ids(r)
    assert len(ids) == N_SALES, f"{mode}: got {len(ids)} results, expected {N_SALES} (post-filtering?)"
    assert set(ids) == crowded["sales_docs"]


@pytest.mark.parametrize("mode", ["vector", "hybrid"])
def test_larger_k_never_exposes_forbidden_docs(api, crowded, mode):
    r = api.search(crowded["sales_user"], crowded["shared"], mode=mode, k=100)
    ids = doc_ids(r)
    assert set(ids) <= crowded["sales_docs"]
