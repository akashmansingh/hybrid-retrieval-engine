"""Track 4 unit tests: Pre-parse JWT auth, per-tenant JSONL audit sinks, and acl_users isolation."""

from __future__ import annotations

import time
from pathlib import Path

import jwt
import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from eval.tenancy_acl_users import build_acl_users_benchmark, evaluate_acl_users_isolation
from security.audit import TenantAuditLogger, validate_tenant_slug
from security.oidc import OIDCVerifier
from security.pre_auth_middleware import PreParseJWTAuthMiddleware

SECRET = "track4-security-test-secret-at-least-32-chars!"


def test_pre_parse_jwt_blocks_before_body_read() -> None:
    body_read = False
    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    app = FastAPI()

    @app.post("/ingest")
    async def ingest(request: Request) -> dict:
        nonlocal body_read
        _ = await request.body()
        body_read = True
        return {"tenant": request.state.principal.tenant_id}

    app.add_middleware(PreParseJWTAuthMiddleware, verify_token=verifier.verify)
    client = TestClient(app)

    r_unauth = client.post("/ingest", content=b"{bad-json", headers={"content-type": "application/json"})
    assert r_unauth.status_code == 401
    assert body_read is False

    token = jwt.encode(
        {"sub": "admin", "tenant_id": "acme", "groups": ["staff"], "roles": ["admin"], "exp": int(time.time()) + 300},
        SECRET,
        algorithm="HS256",
    )
    r_ok = client.post("/ingest", headers={"Authorization": f"Bearer {token}"}, json={"ok": True})
    assert r_ok.status_code == 200 and r_ok.json() == {"tenant": "acme"} and body_read is True


def test_per_tenant_audit_sinks_isolate_and_redact(tmp_path: Path) -> None:
    audit = TenantAuditLogger(root_dir=tmp_path)
    audit.log(
        tenant_id="acme",
        user_id="alice",
        action="search",
        outcome="ok",
        metadata={"mode": "hybrid", "query": "PRIVATE_QUERY", "text": "PRIVATE_DOC"},
    )
    audit.log(tenant_id="rival", user_id="bob", action="search", outcome="ok")

    acme_txt = (tmp_path / "acme" / "audit.jsonl").read_text(encoding="utf-8")
    rival_txt = (tmp_path / "rival" / "audit.jsonl").read_text(encoding="utf-8")
    assert "alice" in acme_txt and "bob" not in acme_txt
    assert "PRIVATE_QUERY" not in acme_txt and "PRIVATE_DOC" not in acme_txt
    assert "bob" in rival_txt and "alice" not in rival_txt

    with pytest.raises(ValueError):
        validate_tenant_slug("../escape")


def test_acl_users_isolation_passes_secure_and_fails_leaky() -> None:
    docs, cases = build_acl_users_benchmark(seed=13)

    def secure_search(caller, query: str):
        out = []
        for d in docs:
            if d.tenant_id != caller.tenant_id:
                continue
            can_read = (caller.user_id in d.acl_users) or bool(set(caller.groups) & set(d.acl_groups))
            if can_read and any(tok in d.text for tok in query.split()):
                out.append({"doc_id": d.doc_id, "text": d.text})
        return out

    ok = evaluate_acl_users_isolation(secure_search, cases)
    assert ok.passed is True and ok.leakage_count == 0 and ok.allowed_recall == 1.0

    bad = evaluate_acl_users_isolation(
        lambda caller, q: [{"doc_id": d.doc_id, "text": d.text} for d in docs if caller.user_id in d.acl_users],
        cases,
    )
    assert bad.passed is False and bad.leakage_count >= 1


def test_pre_parse_jwt_hardening_defaults_cookies_headers_and_paths() -> None:
    import asyncio
    import threading

    seen_threads: list[int] = []
    main_thread = threading.get_ident()

    def slow_verify(raw: str):
        seen_threads.append(threading.get_ident())
        if raw == "good-tok":
            return {"tenant_id": "acme"}
        raise ValueError("bad")

    app = FastAPI()

    @app.get("/ui/api/secret")
    async def ui_secret():
        return {"ok": True}

    @app.post("/search")
    async def search():
        return {"ok": True}

    @app.get("/static/app.js")
    async def static_js():
        return {"ok": True}

    app.add_middleware(PreParseJWTAuthMiddleware, verify_token=slow_verify)
    client = TestClient(app)

    # /ui/api/ must NOT be public by default.
    assert client.get("/ui/api/secret").status_code == 401

    # Path traversal against /static/ must NOT bypass auth.
    assert client.post("/static/../search").status_code == 401
    assert client.get("/static/app.js").status_code == 200

    # Percent-encoded dot/slash bypass must NOT match /static/.
    sent: list[dict] = []

    async def send(msg):
        sent.append(msg)

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/static/../search",
        "raw_path": b"/static/%2e%2e/search",
        "query_string": b"",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "headers": [],
    }
    asyncio.run(app(scope, receive, send))
    assert next(m["status"] for m in sent if m["type"] == "http.response.start") == 401

    # Malformed Cookie header must return 401, never 500.
    assert client.post("/search", headers={"Cookie": "bad[cookie=1; hre_session="}).status_code == 401

    # Duplicate Authorization header or non-Bearer + valid cookie must return 401.
    assert (
        client.post(
            "/search",
            headers=[("Authorization", "Basic x"), ("Cookie", "hre_session=good-tok")],
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/search",
            headers=[("Authorization", "Bearer good-tok"), ("Authorization", "Bearer other-tok")],
        ).status_code
        == 401
    )

    # Valid token succeeds and verify_token runs off the event-loop thread.
    r_ok = client.post("/search", headers={"Authorization": "Bearer good-tok"})
    assert r_ok.status_code == 200
    assert seen_threads and all(tid != main_thread for tid in seen_threads)

    # Cookie-auth cross-site / same-site write is blocked with 403 by middleware itself.
    assert (
        client.post(
            "/search",
            headers={"Cookie": "hre_session=good-tok", "Sec-Fetch-Site": "cross-site"},
        ).status_code
        == 403
    )

    # Bare OPTIONS without CORS preflight headers must NOT bypass auth.
    assert client.options("/search").status_code == 401
    assert (
        client.options(
            "/search",
            headers={"Origin": "https://app.example", "Access-Control-Request-Method": "POST"},
        ).status_code
        == 405
    )

    # Double-encoded path must NOT match /static/.
    sent2: list[dict] = []

    async def send2(msg):
        sent2.append(msg)

    scope2 = {**scope, "path": "/static/a", "raw_path": b"/static/%252e%252e/search"}
    asyncio.run(app(scope2, receive, send2))
    assert next(m["status"] for m in sent2 if m["type"] == "http.response.start") == 401


