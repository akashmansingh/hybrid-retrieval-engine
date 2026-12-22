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
    client = TestClient(app, base_url="https://app.example.com")

    assert client.get("/auth/config").status_code == 200
    assert client.get("/auth/me").status_code == 401

    r_me = client.get("/auth/me", headers={"Authorization": f"Bearer {_hs256('alice', 'acme')}"})
    assert r_me.status_code == 200
    assert r_me.json()["tenant_id"] == "acme"

    r_out = client.post("/auth/logout")
    assert r_out.status_code == 200
    assert r_out.json() == {"logged_out": True}


def test_oidc_config_rejects_default_tenant_and_insecure_http(monkeypatch) -> None:
    monkeypatch.setenv("HRE_OIDC_ISSUER", "https://idp.example.com")
    monkeypatch.setenv("HRE_OIDC_AUDIENCE", "hre-api")
    monkeypatch.setenv("HRE_OIDC_DEFAULT_TENANT", "acme")
    with pytest.raises(ValueError, match="HRE_OIDC_DEFAULT_TENANT"):
        OIDCConfig.from_env()

    monkeypatch.delenv("HRE_OIDC_DEFAULT_TENANT")
    monkeypatch.setenv("HRE_OIDC_TOKEN_ENDPOINT", "http://evil.example.com/token")
    with pytest.raises(ValueError, match="https"):
        OIDCConfig.from_env()


def test_verifier_strict_claims_and_no_none_coercion() -> None:
    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)

    for claims in (
        {"sub": None, "tenant_id": "acme", "exp": int(time.time()) + 300},
        {"sub": "alice", "tenant_id": None, "exp": int(time.time()) + 300},
        {"sub": " padded", "tenant_id": "acme", "exp": int(time.time()) + 300},
        {"sub": "alice", "tenant_id": "bad\nid", "exp": int(time.time()) + 300},
        {"sub": "alice", "tenant_id": "acme", "groups": [123], "exp": int(time.time()) + 300},
        {"sub": "alice", "tenant_id": "acme", "roles": {"admin": True}, "exp": int(time.time()) + 300},
    ):
        tok = jwt.encode(claims, SECRET, algorithm="HS256")
        with pytest.raises(ValueError):
            verifier.verify(tok)

    with pytest.raises(ValueError, match="HS256"):
        verifier.verify(_hs256("alice", "acme"), allow_hs256=False)

    # HS256 secret configured with HS512 rejects HS256 tokens.
    secret_512 = "unit-test-secret-key-for-hs512-at-least-64-bytes-long-0123456789abcdef"
    v512 = OIDCVerifier(oidc_config=None, hs256_secret=secret_512, hs256_alg="HS512")
    with pytest.raises(ValueError):
        v512.verify(_hs256("alice", "acme"))
    hs512_tok = jwt.encode(
        {"sub": "alice", "tenant_id": "acme", "exp": int(time.time()) + 300},
        secret_512,
        algorithm="HS512",
    )
    assert v512.verify(hs512_tok).tenant_id == "acme"


def test_auth_me_does_not_fallback_to_cookie_and_hides_raw_error() -> None:
    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    app = FastAPI()
    app.include_router(create_oidc_auth_router(verifier))
    client = TestClient(app, base_url="https://app.example.com")
    valid = _hs256("alice", "acme")
    client.cookies.set("hre_session", valid)

    # Valid cookie alone succeeds.
    assert client.get("/auth/me").status_code == 200

    # Non-Bearer Authorization header must NOT fall back to cookie.
    r_basic = client.get("/auth/me", headers={"Authorization": "Basic abc"})
    assert r_basic.status_code == 401

    # Raw exception details must not leak.
    r_bad = client.get("/auth/me", headers={"Authorization": "Bearer not-a-jwt"})
    assert r_bad.status_code == 401
    assert "segments" not in r_bad.text.lower() and "decode" not in r_bad.text.lower()


def test_oidc_login_pkce_state_binding_nonce_and_cap(monkeypatch) -> None:
    from urllib.parse import parse_qs, urlparse

    import httpx

    from security import oidc as oidc_mod

    cfg = OIDCConfig(
        issuer="https://idp.example.com",
        audience="hre-api",
        jwks_uri="https://idp.example.com/.well-known/jwks.json",
        client_id="client-1",
        client_secret="secret-1",
        authorization_endpoint="https://idp.example.com/authorize",
        token_endpoint="https://idp.example.com/token",
        redirect_uri="https://app.example.com/auth/callback",
    )
    exp_ts = int(time.time()) + 120

    class FakeJWKClient:
        def get_signing_key_from_jwt(self, token: str):
            class _Key:
                key = "fake-public-key"

            return _Key()

    decoded_calls: list[dict] = []

    def fake_decode(token, key, algorithms=None, audience=None, issuer=None, options=None):
        decoded_calls.append({"token": token, "algorithms": algorithms, "options": options})
        if token == "id.tok.valid":
            return {"sub": "alice", "tenant_id": "acme", "groups": ["eng"], "roles": ["user"], "exp": exp_ts, "nonce": captured_nonce["v"]}
        if token == "id.tok.badnonce":
            return {"sub": "alice", "tenant_id": "acme", "exp": exp_ts, "nonce": "wrong-nonce"}
        if token == "access.tok.valid":
            return {"sub": "alice", "tenant_id": "acme", "groups": ["eng"], "roles": ["user"], "exp": exp_ts}
        raise jwt.InvalidTokenError("secret parser internals")

    monkeypatch.setattr(oidc_mod.jwt, "get_unverified_header", lambda t: {"alg": "RS256"})
    monkeypatch.setattr(oidc_mod.jwt, "decode", fake_decode)

    captured_token_post: dict = {}
    captured_nonce: dict[str, str] = {}
    next_token_response: dict = {"status": 200, "body": {"id_token": "id.tok.valid", "access_token": "access.tok.valid"}}
    seen_client_kwargs: dict = {}

    class FakeAsyncClient:
        def __init__(self, **kwargs):
            seen_client_kwargs.update(kwargs)

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return None

        async def post(self, url, data=None, headers=None):
            captured_token_post["url"] = url
            captured_token_post["data"] = data
            return httpx.Response(
                next_token_response["status"],
                content=next_token_response["body"]
                if isinstance(next_token_response["body"], (bytes, str))
                else __import__("json").dumps(next_token_response["body"]),
                headers={"content-type": "application/json"},
            )

    monkeypatch.setattr(oidc_mod.httpx, "AsyncClient", FakeAsyncClient)

    verifier = OIDCVerifier(oidc_config=cfg, hs256_secret=SECRET, jwk_client=FakeJWKClient())
    app = FastAPI()
    app.include_router(create_oidc_auth_router(verifier))
    client = TestClient(app, base_url="https://app.example.com")

    r_login = client.get("/auth/login", follow_redirects=False)
    assert r_login.status_code == 302
    loc = urlparse(r_login.headers["location"])
    qs = parse_qs(loc.query)
    assert qs["code_challenge_method"] == ["S256"]
    assert qs["code_challenge"][0]
    assert qs["nonce"][0]
    state = qs["state"][0]
    captured_nonce["v"] = qs["nonce"][0]
    assert "hre_oidc_state" in r_login.cookies

    # Login CSRF: missing binding cookie must fail without consuming victim state.
    no_cookie_client = TestClient(app)
    r_csrf = no_cookie_client.get(f"/auth/callback?code=c1&state={state}", follow_redirects=False)
    assert r_csrf.status_code == 400

    # Valid callback with cookie succeeds, sends PKCE code_verifier, uses trust_env=False, prefers access_token, respects exp.
    r_cb = client.get(f"/auth/callback?code=c1&state={state}", follow_redirects=False)
    assert r_cb.status_code == 302
    assert captured_token_post["data"]["code_verifier"]
    assert seen_client_kwargs.get("trust_env") is False
    assert seen_client_kwargs.get("follow_redirects") is False
    assert r_cb.cookies.get("hre_session") == "access.tok.valid"
    set_cookie_hdr = " ".join(r_cb.headers.get_list("set-cookie"))
    assert "Secure" in set_cookie_hdr and "HttpOnly" in set_cookie_hdr
    # max_age should be <= exp remaining (120), not hardcoded 3600.
    import re
    m = re.search(r"hre_session=[^;]+;.*Max-Age=(\d+)", set_cookie_hdr)
    assert m and int(m.group(1)) <= 125

    # Nonce mismatch fails with generic 401.
    r_login2 = client.get("/auth/login", follow_redirects=False)
    qs2 = parse_qs(urlparse(r_login2.headers["location"]).query)
    next_token_response["body"] = {"id_token": "id.tok.badnonce"}
    r_bad_nonce = client.get(f"/auth/callback?code=c2&state={qs2['state'][0]}", follow_redirects=False)
    assert r_bad_nonce.status_code == 401
    assert "wrong-nonce" not in r_bad_nonce.text

    # Non-JSON token response fails cleanly with 401 instead of 500.
    r_login3 = client.get("/auth/login", follow_redirects=False)
    qs3 = parse_qs(urlparse(r_login3.headers["location"]).query)
    next_token_response["body"] = "not-json{{"
    r_bad_json = client.get(f"/auth/callback?code=c3&state={qs3['state'][0]}", follow_redirects=False)
    assert r_bad_json.status_code == 401

    # Cap pending states returns 429 instead of evicting legitimate logins.
    monkeypatch.setattr(oidc_mod, "_MAX_PENDING_STATES", 2)
    cap_app = FastAPI()
    cap_app.include_router(create_oidc_auth_router(verifier))
    cap_client = TestClient(cap_app)
    assert cap_client.get("/auth/login", follow_redirects=False).status_code == 302
    assert cap_client.get("/auth/login", follow_redirects=False).status_code == 302
    assert cap_client.get("/auth/login", follow_redirects=False).status_code == 429


def test_oidc_config_and_cookie_hardening_followups() -> None:
    from security.oidc import extract_token_from_headers, validate_cookie_csrf

    # Uppercase HTTP issuer must be rejected.
    with pytest.raises(ValueError, match="https"):
        OIDCConfig(
            issuer="HTTP://idp.example.com",
            audience="hre-api",
            jwks_uri="https://idp.example.com/jwks",
        )

    # Empty or reserved claim names must be rejected.
    for bad_claim in ("", "sub", "exp", "nonce"):
        with pytest.raises(ValueError, match="claim"):
            OIDCConfig(
                issuer="https://idp.example.com",
                audience="hre-api",
                jwks_uri="https://idp.example.com/jwks",
                tenant_claim=bad_claim,
            )

    # Backslash in URL must be rejected.
    with pytest.raises(ValueError):
        OIDCConfig(
            issuer="https://idp.example.com",
            audience="hre-api",
            jwks_uri="https://idp.example.com/\\jwks",
        )

    # Conflicting hre_session cookies across headers or within one header must fail closed.
    assert extract_token_from_headers([(b"cookie", b"hre_session=a; hre_session=b")]) == (None, None)
    assert extract_token_from_headers([(b"cookie", b"hre_session=a"), (b"cookie", b"hre_session=b")]) == (None, None)
    assert extract_token_from_headers([(b"cookie", b"bad[key]=1"), (b"cookie", b"hre_session=a")]) == (None, None)
    assert extract_token_from_headers([(b"cookie", b"hre_session=a")]) == ("a", "cookie")

    # CSRF blocks same-site, duplicate Origin, and untrusted Origin against trusted_origins.
    assert not validate_cookie_csrf("POST", [(b"sec-fetch-site", b"same-site"), (b"host", b"app.example")])
    assert not validate_cookie_csrf(
        "POST",
        [(b"origin", b"https://app.example"), (b"origin", b"https://evil.example"), (b"host", b"app.example")],
    )
    assert not validate_cookie_csrf(
        "POST",
        [(b"origin", b"https://evil.example"), (b"host", b"evil.example")],
        trusted_origins=frozenset({"https://app.example"}),
    )
    assert validate_cookie_csrf(
        "POST",
        [(b"origin", b"https://app.example"), (b"sec-fetch-site", b"same-origin"), (b"host", b"app.example")],
        trusted_origins=frozenset({"https://app.example"}),
    )


def test_oidc_logout_blocks_cross_site_csrf_and_pins_jwk_alg(monkeypatch) -> None:
    from security import oidc as oidc_mod

    cfg = OIDCConfig(
        issuer="https://idp.example.com",
        audience="hre-api",
        jwks_uri="https://idp.example.com/.well-known/jwks.json",
        redirect_uri="HTTPS://app.example.com/auth/callback",
    )

    class PinnedJWKClient:
        def get_signing_key_from_jwt(self, token: str):
            class _Key:
                key = "fake"
                algorithm_name = "RS256"

            return _Key()

    monkeypatch.setattr(oidc_mod.jwt, "get_unverified_header", lambda t: {"alg": "PS256"})
    monkeypatch.setattr(
        oidc_mod.jwt,
        "decode",
        lambda *a, **kw: {"sub": "alice", "tenant_id": "acme", "exp": int(time.time()) + 60},
    )
    verifier = OIDCVerifier(oidc_config=cfg, hs256_secret=SECRET, jwk_client=PinnedJWKClient())
    with pytest.raises(ValueError, match="algorithm"):
        verifier.verify("a.b.c")

    app = FastAPI()
    app.include_router(create_oidc_auth_router(verifier))
    client = TestClient(app, base_url="https://app.example.com")
    client.cookies.set("hre_session", "tok")
    assert client.post("/auth/logout", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
    r_ok = client.post("/auth/logout", headers={"Origin": "https://app.example.com"})
    assert r_ok.status_code == 200
    assert "Secure" in " ".join(r_ok.headers.get_list("set-cookie"))


