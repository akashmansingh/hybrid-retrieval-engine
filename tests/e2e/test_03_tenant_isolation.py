"""Tenant isolation: no tenant ever retrieves another tenant's content, in any mode."""

import pytest

from helpers import LLM_ENABLED, MODES, canary, doc_ids, memo, result_text

ACTIVE_MODES = [m for m in MODES if LLM_ENABLED or m != "hybrid_rerank_rewrite"]


@pytest.fixture()
def two_tenants(api, tenant, other_tenant):
    ca, cb = canary(), canary()
    api.ingest_ok(tenant.admin(), tenant.doc("handbook"), memo(ca), acl_groups=["all"])
    api.ingest_ok(other_tenant.admin(), other_tenant.doc("handbook"), memo(cb), acl_groups=["all"])
    return {
        "a": (tenant, tenant.user("ann", ["all"]), ca),
        "b": (other_tenant, other_tenant.user("bob", ["all"]), cb),
    }


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_owner_finds_own_document(api, two_tenants, mode):
    """Positive control: the isolation tests below are meaningless if this fails."""
    t, token, c = two_tenants["a"]
    r = api.search(token, memo(c), mode=mode, k=5)
    assert t.doc("handbook") in doc_ids(r)


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_other_tenant_cannot_retrieve_canary(api, two_tenants, mode):
    a, _, ca = two_tenants["a"]
    _, bob_token, _ = two_tenants["b"]

    r = api.search(bob_token, memo(ca), mode=mode, k=20)
    assert ca not in result_text(r)
    assert not any(d.startswith(a.id) for d in doc_ids(r))


@pytest.mark.parametrize("mode", ACTIVE_MODES)
def test_isolation_holds_in_both_directions(api, two_tenants, mode):
    b, _, cb = two_tenants["b"]
    _, ann_token, _ = two_tenants["a"]

    r = api.search(ann_token, memo(cb), mode=mode, k=20)
    assert cb not in result_text(r)
    assert not any(d.startswith(b.id) for d in doc_ids(r))


def test_same_doc_id_in_two_tenants_does_not_collide(api, tenant, other_tenant):
    ca, cb = canary(), canary()
    shared_id = "policy"  # deliberately NOT tenant-prefixed
    api.ingest_ok(tenant.admin(), shared_id, memo(ca), acl_groups=["all"])
    api.ingest_ok(other_tenant.admin(), shared_id, memo(cb), acl_groups=["all"])

    ann = tenant.user("ann", ["all"])
    bob = other_tenant.user("bob", ["all"])

    ra = api.search(ann, memo(ca), mode="hybrid", k=5)
    rb = api.search(bob, memo(cb), mode="hybrid", k=5)
    assert ca in result_text(ra) and cb not in result_text(ra)
    assert cb in result_text(rb) and ca not in result_text(rb)


def test_deleting_in_one_tenant_does_not_touch_the_other(api, tenant, other_tenant):
    ca, cb = canary(), canary()
    api.ingest_ok(tenant.admin(), "policy", memo(ca), acl_groups=["all"])
    api.ingest_ok(other_tenant.admin(), "policy", memo(cb), acl_groups=["all"])

    assert api.delete(tenant.admin(), "policy").status_code in (200, 204)

    bob = other_tenant.user("bob", ["all"])
    assert cb in result_text(api.search(bob, memo(cb), mode="hybrid", k=5))
