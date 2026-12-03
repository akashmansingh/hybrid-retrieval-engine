"""Unit tests for production middleware and upload router security invariants."""

from __future__ import annotations

from dataclasses import dataclass

from fastapi import FastAPI, Header, HTTPException
from fastapi.testclient import TestClient

from api.prod_middleware import (
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimitMiddleware,
)
from api.upload_router import create_upload_router


@dataclass(frozen=True)
class FakePrincipal:
    tenant_id: str
    user_id: str
    groups: frozenset[str]
    roles: frozenset[str]


def _build_test_app() -> tuple[FastAPI, list[dict]]:
    stored: list[dict] = []

    def fake_principal(x_role: str = Header("admin"), x_tenant: str = Header("acme"), x_groups: str = Header("staff")) -> FakePrincipal:
        if x_role == "none":
            raise HTTPException(status_code=401, detail="Unauthorized")
        return FakePrincipal(
            tenant_id=x_tenant,
            user_id="tester",
            groups=frozenset(g for g in x_groups.split(",") if g),
            roles=frozenset([x_role]),
        )

    def fake_ingest(principal: FakePrincipal, *, doc_id: str, text: str, acl_groups: list[str], acl_users: list[str], metadata: dict) -> int:
        stored.append(
            {
                "tenant_id": principal.tenant_id,
                "doc_id": doc_id,
                "text": text,
                "acl_groups": acl_groups,
                "acl_users": acl_users,
                "chunk_count": max(1, len(text) // 50),
                "source_filename": metadata.get("source_filename"),
            }
        )
        return max(1, len(text) // 50)

    def fake_list(tenant_id: str) -> list[dict]:
        # Intentionally include a wrong-tenant record to verify defense-in-depth filtering in router.
        return stored + [
            {"tenant_id": "other-tenant", "doc_id": "canary-leak", "acl_groups": ["staff"], "acl_users": [], "chunk_count": 1}
        ]

    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(SecurityHeadersMiddleware)
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=4096)
    app.add_middleware(SlidingWindowRateLimitMiddleware, requests_per_minute=20, write_requests_per_minute=3)

    app.include_router(
        create_upload_router(
            get_principal=fake_principal,
            ingest_document=fake_ingest,
            list_tenant_documents=fake_list,
            max_upload_bytes=2048,
        )
    )
    return app, stored


def test_upload_success_and_security_headers() -> None:
    app, stored = _build_test_app()
    client = TestClient(app)

    resp = client.post(
        "/ingest/file",
        files={"file": ("policy.txt", b"All refunds happen in 14 days.", "text/plain")},
        data={"acl_groups": "staff,finance"},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["doc_id"] == "policy"
    assert body["searchable"] is True
    assert body["acl_groups"] == ["staff", "finance"]
    assert resp.headers["x-content-type-options"] == "nosniff"
    assert resp.headers["x-frame-options"] == "DENY"
    assert len(stored) == 1
    assert stored[0]["tenant_id"] == "acme"


def test_upload_rejects_non_admin_403() -> None:
    app, _ = _build_test_app()
    client = TestClient(app)

    resp = client.post(
        "/ingest/file",
        headers={"x-role": "user"},
        files={"file": ("note.txt", b"hello", "text/plain")},
    )
    assert resp.status_code == 403


def test_upload_rejects_smuggled_tenant_id_in_form_422() -> None:
    app, _ = _build_test_app()
    client = TestClient(app)

    resp = client.post(
        "/ingest/file",
        files={"file": ("note.txt", b"hello", "text/plain")},
        data={"tenant_id": "rival", "acl_groups": "staff"},
    )
    assert resp.status_code == 422


def test_list_docs_never_leaks_other_tenant() -> None:
    app, _ = _build_test_app()
    client = TestClient(app)

    client.post(
        "/ingest/file",
        files={"file": ("acme-doc.txt", b"Acme secret text", "text/plain")},
        data={"acl_groups": "staff"},
    )
    resp = client.get("/documents", headers={"x-tenant": "acme", "x-role": "admin"})
    assert resp.status_code == 200
    ids = [d["doc_id"] for d in resp.json()]
    assert "acme-doc" in ids
    assert "canary-leak" not in ids


def test_request_size_limit_returns_413() -> None:
    app, _ = _build_test_app()
    client = TestClient(app)

    resp = client.post(
        "/ingest/file",
        files={"file": ("huge.txt", b"x" * 5000, "text/plain")},
    )
    assert resp.status_code == 413


def test_write_rate_limit_returns_429() -> None:
    app, _ = _build_test_app()
    client = TestClient(app)

    statuses = []
    for i in range(4):
        r = client.post(
            "/ingest/file",
            files={"file": (f"doc-{i}.txt", b"short text", "text/plain")},
            data={"acl_groups": "staff"},
        )
        statuses.append(r.status_code)
    assert statuses[:3] == [200, 200, 200]
    assert statuses[3] == 429
