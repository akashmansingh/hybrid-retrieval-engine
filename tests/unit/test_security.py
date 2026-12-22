import time
from types import SimpleNamespace

import jwt
import pytest

from security.acl import can_read
from security.auth import AuthError, Identity, decode_token
from security.filters import pre_filter

SECRET = "unit-test-secret-unit-test-secret"


def token(**over):
    claims = {"sub": "alice", "tenant_id": "t1", "groups": ["eng"], "roles": ["user"], "exp": int(time.time()) + 60}
    claims.update(over)
    claims = {k: v for k, v in claims.items() if v is not None}
    return jwt.encode(claims, SECRET, algorithm="HS256")


def test_valid_token_yields_identity():
    ident = decode_token(token(), SECRET)
    assert ident == Identity("t1", "alice", frozenset({"eng"}), frozenset({"user"}))
    assert not ident.is_admin


def test_admin_role():
    assert decode_token(token(roles=["admin"]), SECRET).is_admin


@pytest.mark.parametrize(
    "bad",
    [
        token(exp=int(time.time()) - 10),
        token(tenant_id=None),
        token(tenant_id=""),
        token(sub=None),
        token(groups="eng"),
        jwt.encode({"sub": "a", "tenant_id": "t1", "exp": int(time.time()) + 60}, "other-secret-other-secret-other-sec", algorithm="HS256"),
        "garbage",
    ],
)
def test_bad_tokens_rejected(bad):
    with pytest.raises(AuthError):
        decode_token(bad, SECRET)


@pytest.mark.parametrize("bad", ["   ", " t1", "t1 ", "t\n1", "t" * 257, "t\x00x"])
def test_blank_padded_or_control_character_ids_are_rejected(bad):
    with pytest.raises(AuthError):
        decode_token(token(tenant_id=bad), SECRET)
    with pytest.raises(AuthError):
        decode_token(token(sub=bad), SECRET)


def test_ordinary_ids_with_punctuation_are_fine():
    ident = decode_token(token(tenant_id="acme-corp.eu_1", sub="alice@example.com"), SECRET)
    assert (ident.tenant_id, ident.user_id) == ("acme-corp.eu_1", "alice@example.com")


def test_scope_is_order_independent():
    a = Identity("t", "u", frozenset({"a", "b"}))
    b = Identity("t", "u", frozenset({"b", "a"}))
    assert a.scope == b.scope


def test_acl_rules():
    alice = Identity("t1", "alice", frozenset({"eng"}))
    assert can_read(alice, "t1", {"alice"}, set())
    assert can_read(alice, "t1", set(), {"eng"})
    assert not can_read(alice, "t1", {"bob"}, {"sales"})
    assert not can_read(alice, "t1", set(), set()), "empty ACL must fail closed"
    assert not can_read(alice, "t2", {"alice"}, {"eng"}), "other tenant is never readable"


def test_pre_filter_keeps_only_readable():
    alice = Identity("t1", "alice", frozenset({"eng"}))

    def mk(t, u, g):
        return SimpleNamespace(tenant_id=t, acl_users=frozenset(u), acl_groups=frozenset(g))

    keep = mk("t1", [], ["eng"])
    items = [keep, mk("t2", [], ["eng"]), mk("t1", [], []), mk("t1", ["bob"], [])]
    assert pre_filter(alice, items) == [keep]


@pytest.mark.parametrize("bad_alg", ["none", "NONE", "RS256", "hs256", ""])
def test_decode_token_rejects_disallowed_algorithm(bad_alg):
    with pytest.raises(AuthError, match="algorithm"):
        decode_token(token(), SECRET, alg=bad_alg)


@pytest.mark.parametrize(
    "bad_list",
    [
        [""],
        [" padded"],
        ["bad\ngroup"],
        ["g" * 257],
        [f"g{i}" for i in range(1001)],
    ],
)
def test_decode_token_rejects_invalid_or_unbounded_claim_lists(bad_list):
    with pytest.raises(AuthError):
        decode_token(token(groups=bad_list), SECRET)
    with pytest.raises(AuthError):
        decode_token(token(roles=bad_list), SECRET)


@pytest.mark.parametrize("env_name", ["HRE_PRODUCTION", "HRE_DEMO_MODE"])
def test_demo_guard_rejects_unrecognized_bool_values(monkeypatch, env_name):
    from security.demo_guard import assert_safe_deployment_mode

    monkeypatch.setenv("HRE_PRODUCTION", "0")
    monkeypatch.setenv("HRE_DEMO_MODE", "0")
    monkeypatch.setenv(env_name, "on")
    with pytest.raises(RuntimeError, match=env_name):
        assert_safe_deployment_mode()

