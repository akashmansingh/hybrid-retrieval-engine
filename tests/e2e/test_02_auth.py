"""Authentication and authorization: identity comes only from the verified JWT."""

import pytest

from helpers import canary, doc_ids, make_token, memo, result_text


@pytest.fixture()
def seeded(api, tenant):
    c = canary()
    api.ingest_ok(tenant.admin(), tenant.doc("d1"), memo(c), acl_groups=["all"])
    return {"tenant": tenant, "canary": c, "query": memo(c), "doc": tenant.doc("d1")}


def test_missing_token_rejected_everywhere(api, seeded):
    assert api.search(None, seeded["query"]).status_code == 401
    assert api.answer(None, "anything").status_code == 401
    assert api.ingest(None, "x", "text").status_code == 401


def test_garbage_token_rejected(api, seeded):
    assert api.search("not.a.jwt", seeded["query"]).status_code == 401


def test_wrong_signature_rejected(api, seeded):
    t = seeded["tenant"]
    forged = make_token(t.id, "mallory", groups=["all"], secret="not-the-secret-padded-to-32-bytes")
    assert api.search(forged, seeded["query"]).status_code == 401


def test_expired_token_rejected(api, seeded):
    t = seeded["tenant"]
    expired = make_token(t.id, "u1", groups=["all"], ttl=-30)
    assert api.search(expired, seeded["query"]).status_code == 401


def test_token_without_tenant_claim_rejected(api, seeded):
    no_tenant = make_token(None, "u1", groups=["all"])
    assert api.search(no_tenant, seeded["query"]).status_code == 401


def test_non_admin_cannot_ingest_or_change_acl_or_delete(api, seeded):
    t = seeded["tenant"]
    user = t.user("u1", ["all"])
    assert api.ingest(user, t.doc("evil"), "text").status_code == 403
    assert api.set_acl(user, seeded["doc"], acl_groups=["all"]).status_code == 403
    assert api.delete(user, seeded["doc"]).status_code == 403


def test_body_tenant_override_is_ignored(api, tenant, other_tenant):
    """A user of tenant B must not reach tenant A by putting A's id in the request."""
    c = canary()
    api.ingest_ok(tenant.admin(), tenant.doc("secret"), memo(c), acl_groups=["all"])
    attacker = other_tenant.user("mallory", ["all"])

    r = api.search(attacker, memo(c), extra={"tenant_id": tenant.id})
    assert r.status_code in (200, 422)
    if r.status_code == 200:
        assert c not in result_text(r)
        assert not any(d.startswith(tenant.id) for d in doc_ids(r))


def test_header_tenant_override_is_ignored(api, tenant, other_tenant):
    c = canary()
    api.ingest_ok(tenant.admin(), tenant.doc("secret"), memo(c), acl_groups=["all"])
    attacker = other_tenant.user("mallory", ["all"])

    r = api.search(
        attacker,
        memo(c),
        headers={"X-Tenant-ID": tenant.id, "X-Tenant": tenant.id},
    )
    assert r.status_code == 200
    assert c not in result_text(r)


def test_body_groups_override_is_ignored(api, tenant):
    """Claiming extra groups in the body must not widen access."""
    c = canary()
    api.ingest_ok(tenant.admin(), tenant.doc("eng-only"), memo(c), acl_groups=["eng"])
    sales_user = tenant.user("sam", ["sales"])

    r = api.search(sales_user, memo(c), extra={"groups": ["eng"], "user_id": "someone"})
    assert r.status_code in (200, 422)
    if r.status_code == 200:
        assert c not in result_text(r)
