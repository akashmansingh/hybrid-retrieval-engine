"""Document-level ACLs: user and group grants, revoke, delete, update. Read-your-writes, no sleeps."""

import pytest

from helpers import canary, doc_ids, memo, result_text

SEARCH_MODES = ["vector", "hybrid", "hybrid_rerank"]


def finds(api, token, doc_id, c, mode):
    return doc_id in doc_ids(api.search(token, memo(c), mode=mode, k=10))


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_user_level_acl(api, tenant, mode):
    c, d = canary(), tenant.doc("alice-only")
    api.ingest_ok(tenant.admin(), d, memo(c), acl_users=["alice"])

    assert finds(api, tenant.user("alice"), d, c, mode)
    assert not finds(api, tenant.user("bob"), d, c, mode)


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_group_level_acl(api, tenant, mode):
    c, d = canary(), tenant.doc("eng-doc")
    api.ingest_ok(tenant.admin(), d, memo(c), acl_groups=["eng"])

    assert finds(api, tenant.user("e1", ["eng"]), d, c, mode)
    assert finds(api, tenant.user("e2", ["eng", "sales"]), d, c, mode)
    assert not finds(api, tenant.user("s1", ["sales"]), d, c, mode)
    assert not finds(api, tenant.user("nogroup"), d, c, mode)


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_empty_acl_fails_closed(api, tenant, mode):
    c, d = canary(), tenant.doc("no-acl")
    api.ingest_ok(tenant.admin(), d, memo(c))

    assert not finds(api, tenant.user("alice", ["all"]), d, c, mode)
    assert not finds(api, tenant.user("anyone"), d, c, mode)


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_revoke_takes_effect_immediately(api, tenant, mode):
    c, d = canary(), tenant.doc("revocable")
    api.ingest_ok(tenant.admin(), d, memo(c), acl_users=["alice"])
    alice, bob = tenant.user("alice"), tenant.user("bob")

    assert finds(api, alice, d, c, mode)
    assert not finds(api, bob, d, c, mode)

    assert api.set_acl(tenant.admin(), d, acl_users=["bob"]).status_code in (200, 204)

    assert not finds(api, alice, d, c, mode), "revoked user still sees the document"
    assert finds(api, bob, d, c, mode)


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_grant_takes_effect_immediately(api, tenant, mode):
    c, d = canary(), tenant.doc("grantable")
    api.ingest_ok(tenant.admin(), d, memo(c), acl_groups=["eng"])
    sales = tenant.user("sam", ["sales"])

    assert not finds(api, sales, d, c, mode)
    assert api.set_acl(tenant.admin(), d, acl_groups=["eng", "sales"]).status_code in (200, 204)
    assert finds(api, sales, d, c, mode)


@pytest.mark.parametrize("mode", SEARCH_MODES)
def test_delete_removes_from_every_index(api, tenant, mode):
    c, d = canary(), tenant.doc("doomed")
    api.ingest_ok(tenant.admin(), d, memo(c), acl_groups=["all"])
    user = tenant.user("u", ["all"])

    assert finds(api, user, d, c, mode)
    assert api.delete(tenant.admin(), d).status_code in (200, 204)
    assert not finds(api, user, d, c, mode)


def test_reingest_replaces_old_content(api, tenant):
    old, new, d = canary(), canary(), tenant.doc("versioned")
    api.ingest_ok(tenant.admin(), d, memo(old), acl_groups=["all"])
    user = tenant.user("u", ["all"])
    assert finds(api, user, d, old, "hybrid")

    api.ingest_ok(tenant.admin(), d, memo(new), acl_groups=["all"])

    # Compare content, not doc ids: a similar query may legitimately still return the same document.
    for mode in SEARCH_MODES:
        new_hit = api.search(user, memo(new), mode=mode, k=10)
        old_hit = api.search(user, memo(old), mode=mode, k=10)
        assert new in result_text(new_hit), f"{mode}: new version not searchable"
        assert old not in result_text(old_hit), f"{mode}: stale chunks of the old version remain"
        assert old not in result_text(new_hit), f"{mode}: stale chunks of the old version remain"


def test_acl_change_on_unknown_doc_is_404(api, tenant):
    r = api.set_acl(tenant.admin(), tenant.doc("ghost"), acl_users=["x"])
    assert r.status_code == 404
