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
