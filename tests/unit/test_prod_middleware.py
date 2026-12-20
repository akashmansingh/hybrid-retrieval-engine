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


def test_upload_router_maps_errors_preserves_acl_user_case_and_enforces_case_sensitive_admin() -> None:
    from retrieval.coordinator import SyncError
    from retrieval.store import QuotaExceeded

    mode = "ok"

    def fake_principal(x_role: str = Header("admin")) -> FakePrincipal:
        return FakePrincipal("acme", "tester", frozenset({"staff"}), frozenset([x_role]))

    def fake_ingest(principal: FakePrincipal, **kwargs) -> int:
        if mode == "quota":
            raise QuotaExceeded("full")
        if mode == "sync":
            raise SyncError("down")
        if mode == "value":
            raise ValueError("bad doc")
        return 1

    app = FastAPI()
    app.include_router(create_upload_router(get_principal=fake_principal, ingest_document=fake_ingest))
    client = TestClient(app)

    # Case-sensitive admin check (mirrors Identity.is_admin).
    assert (
        client.post(
            "/ingest/file",
            headers={"x-role": "Admin"},
            files={"file": ("a.txt", b"hello", "text/plain")},
        ).status_code
        == 403
    )

    # acl_users preserves case on /ingest/file.
    r_ok = client.post(
        "/ingest/file",
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"acl_users": "Alice,Bob"},
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["acl_users"] == ["Alice", "Bob"]

    # Bounded ACL item length and count.
    assert (
        client.post(
            "/ingest/file",
            files={"file": ("a.txt", b"hello", "text/plain")},
            data={"acl_users": "a" * 257},
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/ingest/file",
            files={"file": ("a.txt", b"hello", "text/plain")},
            data={"acl_groups": ",".join(f"g{i}" for i in range(1001))},
        ).status_code
        == 422
    )

    # QuotaExceeded -> 413, SyncError -> 503, ValueError -> 422.
    for err_mode, expected in (("quota", 413), ("sync", 503), ("value", 422)):
        mode = err_mode
        assert (
            client.post(
                "/ingest/file",
                files={"file": ("a.txt", b"hello", "text/plain")},
            ).status_code
            == expected
        )

    # max_upload_bytes=0 is respected (not ignored via `or`).
    zero_app = FastAPI()
    zero_app.include_router(
        create_upload_router(get_principal=fake_principal, ingest_document=fake_ingest, max_upload_bytes=0)
    )
    assert (
        TestClient(zero_app)
        .post("/ingest/file", files={"file": ("a.txt", b"hello", "text/plain")})
        .status_code
        == 413
    )


def test_middleware_order_headers_on_413_429_trusted_proxy_and_write_paths() -> None:
    app = FastAPI()

    @app.post("/answer")
    async def answer():
        return {"ok": True}

    @app.post("/memory/search")
    async def mem_search():
        return {"ok": True}

    # Exact deploy_app.py order (innermost -> outermost): Size -> RateLimit -> SecurityHeaders.
    app.add_middleware(RequestSizeLimitMiddleware, max_bytes=256)
    app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=20,
        write_requests_per_minute=2,
    )
    app.add_middleware(SecurityHeadersMiddleware)
    client = TestClient(app)

    # Default trust_proxy_headers=False: spoofing XFF / CF-Connecting-IP must NOT bypass write limit on /answer.
    assert client.post("/answer", json={"q": "1"}, headers={"CF-Connecting-IP": "1.1.1.1"}).status_code == 200
    assert client.post("/answer", json={"q": "2"}, headers={"CF-Connecting-IP": "2.2.2.2"}).status_code == 200
    r_429 = client.post("/answer", json={"q": "3"}, headers={"CF-Connecting-IP": "3.3.3.3"})
    assert r_429.status_code == 429
    assert r_429.headers.get("x-content-type-options") == "nosniff"
    assert "content-security-policy" in r_429.headers

    # Security headers must appear on 413 as well.
    r_413 = client.post("/memory/search", content=b"x" * 500, headers={"content-type": "application/json"})
    assert r_413.status_code == 413
    assert r_413.headers.get("x-content-type-options") == "nosniff"
    assert "content-security-policy" in r_413.headers

    # Negative/+ Content-Length rejected with 400.
    r_neg = client.post("/memory/search", content=b"{}", headers={"content-length": "-5"})
    assert r_neg.status_code == 400

    # /memory/search is read-only (uses rpm=20, NOT write_rpm=2).
    for _ in range(3):
        assert client.post("/memory/search", json={"q": "hi"}).status_code == 200


def test_trusted_proxy_cidrs_walks_xff_right_to_left() -> None:
    app = FastAPI()

    @app.post("/answer")
    async def answer():
        return {"ok": True}

    app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=20,
        write_requests_per_minute=1,
        trust_proxy_headers=True,
        trusted_proxy_cidrs=["127.0.0.1/32", "10.0.0.0/8"],
    )
    client = TestClient(app, client=("10.0.0.5", 1234))
    # Spoofed leftmost IP ignored; first untrusted IP from right is 203.0.113.9.
    assert client.post("/answer", headers={"X-Forwarded-For": "1.1.1.1, 203.0.113.9, 10.0.0.2"}).status_code == 200
    assert client.post("/answer", headers={"X-Forwarded-For": "9.9.9.9, 203.0.113.9, 10.0.0.3"}).status_code == 429
    assert client.post("/answer", headers={"X-Forwarded-For": "9.9.9.9, 198.51.100.4, 10.0.0.3"}).status_code == 200


def test_duplicate_xff_empty_cidrs_cl_te_and_acl_group_case() -> None:
    app = FastAPI()

    @app.post("/answer")
    async def answer():
        return {"ok": True}

    # 1. Duplicate X-Forwarded-For header lines joined in wire order.
    app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=20,
        write_requests_per_minute=1,
        trust_proxy_headers=True,
        trusted_proxy_cidrs=["10.0.0.0/8"],
    )
    c1 = TestClient(app, client=("10.0.0.5", 1234))
    assert (
        c1.post(
            "/answer",
            headers=[("X-Forwarded-For", "198.51.100.1"), ("X-Forwarded-For", "203.0.113.9")],
        ).status_code
        == 200
    )
    assert (
        c1.post(
            "/answer",
            headers=[("X-Forwarded-For", "198.51.100.2"), ("X-Forwarded-For", "203.0.113.9")],
        ).status_code
        == 429
    )

    # 2. trust_proxy_headers=True with EMPTY trusted_proxy_cidrs must FAIL CLOSED (ignore XFF).
    app2 = FastAPI()

    @app2.post("/answer")
    async def answer2():
        return {"ok": True}

    app2.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=20,
        write_requests_per_minute=1,
        trust_proxy_headers=True,
        trusted_proxy_cidrs=(),
    )
    c2 = TestClient(app2, client=("203.0.113.7", 1234))
    assert c2.post("/answer", headers={"X-Forwarded-For": "1.1.1.1"}).status_code == 200
    assert c2.post("/answer", headers={"X-Forwarded-For": "2.2.2.2"}).status_code == 429

    # 3. Simultaneous Content-Length and Transfer-Encoding rejected with 400.
    import asyncio

    app3 = FastAPI()
    app3.add_middleware(RequestSizeLimitMiddleware, max_bytes=1024)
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
        "path": "/answer",
        "raw_path": b"/answer",
        "query_string": b"",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "headers": [(b"content-length", b"2"), (b"transfer-encoding", b"chunked")],
    }
    asyncio.run(app3(scope, receive, send))
    assert next(m["status"] for m in sent if m["type"] == "http.response.start") == 400

    # 4. acl_groups preserves case on /ingest/file.
    up_app = FastAPI()
    up_app.include_router(
        create_upload_router(
            get_principal=lambda: FakePrincipal("acme", "t", frozenset({"Engineering"}), frozenset({"admin"})),
            ingest_document=lambda *a, **kw: 1,
        )
    )
    r_up = TestClient(up_app).post(
        "/ingest/file",
        files={"file": ("a.txt", b"hello", "text/plain")},
        data={"acl_groups": "Engineering"},
    )
    assert r_up.status_code == 200
    assert r_up.json()["acl_groups"] == ["Engineering"]



