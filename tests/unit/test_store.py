import pytest

from retrieval.embed import HashingEmbedder
from retrieval.store import ChunkStore
from security.auth import Identity


@pytest.fixture()
def store():
    return ChunkStore(HashingEmbedder(), chunk_words=10, chunk_overlap=2)


def ident(tenant="t1", user="alice", groups=()):
    return Identity(tenant, user, frozenset(groups))


def doc_ids(chunks):
    return {c.doc_id for c in chunks}


def test_upsert_returns_chunk_count_and_is_immediately_visible(store):
    n = store.upsert("t1", "d1", " ".join(f"w{i}" for i in range(25)), acl_groups=["all"])
    assert n == 3
    assert len(store.visible(ident(groups=["all"]))) == 3


def test_blank_document_rejected(store):
    with pytest.raises(ValueError):
        store.upsert("t1", "d1", "   ")


def test_visibility_follows_tenant_and_acl(store):
    store.upsert("t1", "public", "alpha text", acl_groups=["all"])
    store.upsert("t1", "alice-only", "beta text", acl_users=["alice"])
    store.upsert("t1", "nobody", "gamma text")
    store.upsert("t2", "other-tenant", "delta text", acl_groups=["all"])

    assert doc_ids(store.visible(ident(groups=["all"]))) == {"public", "alice-only"}
    assert doc_ids(store.visible(ident(user="bob", groups=["all"]))) == {"public"}
    assert doc_ids(store.visible(ident(tenant="t2", groups=["all"]))) == {"other-tenant"}
    assert store.visible(ident(tenant="t3", groups=["all"])) == []


def test_same_doc_id_in_two_tenants_is_independent(store):
    store.upsert("t1", "policy", "tenant one text", acl_groups=["all"])
    store.upsert("t2", "policy", "tenant two text", acl_groups=["all"])
    assert store.delete("t1", "policy")
    assert [c.text for c in store.visible(ident("t2", groups=["all"]))] == ["tenant two text"]


def test_reingest_replaces_old_content(store):
    store.upsert("t1", "d", "old content here", acl_groups=["all"])
    store.upsert("t1", "d", "new content here", acl_groups=["all"])
    assert [c.text for c in store.visible(ident(groups=["all"]))] == ["new content here"]


def test_set_acl_takes_effect_and_reports_missing(store):
    store.upsert("t1", "d", "some text", acl_users=["alice"])
    assert store.set_acl("t1", "d", ["bob"], [])
    assert store.visible(ident(user="alice")) == []
    assert doc_ids(store.visible(ident(user="bob"))) == {"d"}
    assert not store.set_acl("t1", "ghost", [], [])


def test_delete_is_idempotent(store):
    store.upsert("t1", "d", "some text", acl_groups=["all"])
    assert store.delete("t1", "d") is True
    assert store.delete("t1", "d") is False


def test_version_bumps_only_for_the_changed_tenant(store):
    v1, v2 = store.version("t1"), store.version("t2")
    store.upsert("t1", "d", "text", acl_groups=["all"])
    assert store.version("t1") == v1 + 1
    assert store.version("t2") == v2
    store.set_acl("t1", "d", [], ["x"])
    store.delete("t1", "d")
    assert store.version("t1") == v1 + 3


def test_readable_now_reflects_live_state_not_a_snapshot(store):
    store.upsert("t1", "d", "some text here", acl_users=["alice"])
    old_snapshot = store.visible(ident(user="alice"))[0]
    alice = ident(user="alice")
    assert store.readable_now(alice, old_snapshot)

    store.set_acl("t1", "d", ["bob"], [])
    assert not store.readable_now(alice, old_snapshot), "revoked after the snapshot was taken"
    assert store.readable_now(ident(user="bob"), old_snapshot)

    store.upsert("t1", "d", "entirely new text", acl_users=["alice", "bob"])
    assert not store.readable_now(alice, old_snapshot), "the old text no longer exists"

    store.delete("t1", "d")
    assert not store.readable_now(ident(user="bob"), old_snapshot)


def test_readable_now_never_crosses_tenants(store):
    store.upsert("t1", "d", "some text here", acl_groups=["all"])
    chunk = store.visible(ident(groups=["all"]))[0]
    assert not store.readable_now(ident(tenant="t2", groups=["all"]), chunk)
