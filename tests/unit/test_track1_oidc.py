"""Track 1 unit tests: OIDC/JWKS + HS256 verification and /auth/* routes."""

from __future__ import annotations

import time

import jwt
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from security.oidc import OIDCConfig, OIDCVerifier, create_oidc_auth_router

SECRET = "unit-test-secret-key-with-at-least-32-chars!"


def _hs256(sub: str = "alice", tenant_id: str = "acme", groups: list[str] | None = None) -> str:
    return jwt.encode(
        {
            "sub": sub,
            "tenant_id": tenant_id,
            "groups": groups if groups is not None else ["staff"],
            "roles": ["user"],
            "exp": int(time.time()) + 300,
        },
        SECRET,
        algorithm="HS256",
    )


def test_verifier_hs256_valid_and_missing_tenant_rejected() -> None:
    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    p = verifier.verify(_hs256("alice", "acme", ["staff", "finance"]))
    assert p.user_id == "alice"
    assert p.tenant_id == "acme"
    assert p.groups == frozenset({"staff", "finance"})
    assert p.auth_scheme == "hs256"

    bad = jwt.encode({"sub": "alice", "exp": int(time.time()) + 300}, SECRET, algorithm="HS256")
    with pytest.raises(ValueError, match="tenant"):
        verifier.verify(bad)


def test_oidc_auth_router_config_me_and_logout() -> None:
    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    app = FastAPI()
    app.include_router(create_oidc_auth_router(verifier))
    client = TestClient(app)

    assert client.get("/auth/config").status_code == 200
    assert client.get("/auth/me").status_code == 401

    r_me = client.get("/auth/me", headers={"Authorization": f"Bearer {_hs256('alice', 'acme')}"})
    assert r_me.status_code == 200
    assert r_me.json()["tenant_id"] == "acme"

    r_out = client.post("/auth/logout")
    assert r_out.status_code == 200
    assert r_out.json() == {"logged_out": True}
