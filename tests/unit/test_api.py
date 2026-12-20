import json
import logging
import time

import jwt
import pytest
from fastapi.testclient import TestClient

from api.main import create_app
from core.config import Settings
from core.reliability import RetrievalError
from retrieval.pipeline import build_pipeline

SECRET = "api-unit-test-secret-api-unit-test"
SETTINGS = Settings(jwt_secret=SECRET)


def token(tenant="t1", user="alice", groups=("all",), roles=("user",), exp=None, secret=SECRET):
    claims = {"sub": user, "tenant_id": tenant, "groups": list(groups), "roles": list(roles), "exp": exp or int(time.time()) + 600}
    return jwt.encode({k: v for k, v in claims.items() if v is not None}, secret, algorithm="HS256")


def bearer(**kw):
    return {"Authorization": f"Bearer {token(**kw)}"}


ADMIN = bearer(user="admin", roles=("admin",))
USER = bearer()


@pytest.fixture()
def pipeline():
    return build_pipeline(SETTINGS)


@pytest.fixture()
def client(pipeline):
    return TestClient(create_app(SETTINGS, pipeline))


def ingest(client, doc="d1", text="Refunds are accepted within thirty days of purchase.", **acl):
    acl = acl or {"acl_groups": ["all"]}
    return client.post("/ingest", json={"doc_id": doc, "text": text, **acl}, headers=ADMIN)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_round_trip_ingest_search_answer(client):
    assert ingest(client).json() == {"doc_id": "d1", "chunks": 1}
    r = client.post("/search", json={"query": "refund days", "mode": "hybrid", "k": 3}, headers=USER)
    assert r.status_code == 200
    body = r.json()
    assert body["results"][0]["doc_id"] == "d1"
    assert {"doc_id", "chunk_id", "score", "text"} <= set(body["results"][0])
    assert [s["name"] for s in body["trace"]["stages"]] == ["dense", "bm25", "rrf"]

    a = client.post("/answer", json={"query": "How many days for a refund?"}, headers=USER).json()
    assert "thirty days" in a["answer"] and a["citations"] == [{"doc_id": "d1", "chunk_id": "d1#0"}]


@pytest.mark.parametrize("headers", [{}, {"Authorization": "Bearer nope"}, {"Authorization": "Basic abc"}, bearer(secret="x" * 40), bearer(exp=1)])
def test_bad_credentials_are_401_on_every_endpoint(client, headers):
    assert client.post("/search", json={"query": "q"}, headers=headers).status_code == 401
    assert client.post("/answer", json={"query": "q"}, headers=headers).status_code == 401
    assert client.post("/ingest", json={"doc_id": "d", "text": "t"}, headers=headers).status_code == 401


def test_auth_is_checked_before_body_validation(client):
    assert client.post("/search", json={"query": ""}).status_code == 401


def test_token_without_tenant_is_401(client):
    assert client.post("/search", json={"query": "q"}, headers=bearer(tenant=None)).status_code == 401


def test_non_admin_gets_403_on_every_write(client):
    ingest(client)
    assert client.post("/ingest", json={"doc_id": "x", "text": "t"}, headers=USER).status_code == 403
    assert client.put("/docs/d1/acl", json={}, headers=USER).status_code == 403
    assert client.delete("/docs/d1", headers=USER).status_code == 403


@pytest.mark.parametrize(
    "body",
    [
        {"query": ""},
        {"query": "q", "k": 0},
        {"query": "q", "k": 1001},
        {"query": "q", "mode": "magic"},
        {"query": "q", "tenant_id": "other"},
        {"query": "q", "groups": ["exec"]},
        {"query": "q", "user_id": "someone"},
    ],
)
def test_invalid_or_identity_overriding_bodies_are_422(client, body):
    assert client.post("/search", json=body, headers=USER).status_code == 422


def test_ingest_validation(client):
    assert client.post("/ingest", json={"doc_id": "d", "text": "   "}, headers=ADMIN).status_code == 422
    assert client.post("/ingest", json={"doc_id": "", "text": "t"}, headers=ADMIN).status_code == 422
    assert client.post("/ingest", json={"doc_id": "d", "text": "t", "tenant_id": "x"}, headers=ADMIN).status_code == 422


def test_tenant_from_token_decides_where_documents_land(client):
    ingest(client)
    other = bearer(tenant="t2", user="mallory")
    r = client.post("/search", json={"query": "refund days"}, headers=other)
    assert r.json()["results"] == []


def test_acl_update_delete_and_404(client):
    ingest(client, acl_users=["alice"])
    assert client.put("/docs/d1/acl", json={"acl_users": ["bob"]}, headers=ADMIN).status_code == 200
    assert client.post("/search", json={"query": "refund"}, headers=USER).json()["results"] == []
    assert client.put("/docs/ghost/acl", json={}, headers=ADMIN).status_code == 404
    assert client.delete("/docs/d1", headers=ADMIN).json()["removed"] is True
    assert client.delete("/docs/d1", headers=ADMIN).json()["removed"] is False


def test_total_retrieval_failure_is_503_not_unfiltered_data(pipeline):
    def broken(*a, **k):
        raise RetrievalError("every retriever failed: secret internals")

    pipeline.search = broken
    c = TestClient(create_app(SETTINGS, pipeline))
    r = c.post("/search", json={"query": "q"}, headers=USER)
    assert r.status_code == 503
    assert "secret internals" not in r.text
    assert c.post("/answer", json={"query": "q"}, headers=USER).status_code == 503


def test_audit_log_has_identity_and_action_but_never_query_or_document_text(client, caplog):
    caplog.set_level(logging.INFO, logger="hre.audit")
    ingest(client, text="Highly confidential document body zqxdoctext.")
    client.post("/search", json={"query": "confidential zqxquerytext"}, headers=USER)
    # Must NOT propagate to the shared cross-tenant hre.audit logger.
    assert not [rec for rec in caplog.records if rec.name.startswith("hre.audit")]

    audit_logger = client.app.state.audit_logger
    t1_records = list(audit_logger.sink_for("t1").records)
    assert [r["action"] for r in t1_records] == ["ingest", "search"]
    assert all(r["tenant_id"] == "t1" for r in t1_records)
    raw = json.dumps(t1_records)
    assert "zqxdoctext" not in raw and "zqxquerytext" not in raw
    assert t1_records[1]["metadata"]["query_chars"] == len("confidential zqxquerytext")
    assert list(audit_logger.sink_for("t2").records) == []


def test_session_memory_flows_through_the_api(client, pipeline):
    ingest(client)
    client.post("/search", json={"query": "How do refunds work?", "mode": "hybrid_rerank_rewrite", "session_id": "s1"}, headers=USER)
    assert pipeline.memory.recent_queries("t1", "alice", "s1") == ["How do refunds work?"]


# --- hardening (audit L4, M2) ------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/docs", "/redoc", "/openapi.json"])
def test_interactive_docs_are_off_by_default(client, path):
    assert client.get(path).status_code == 404


def test_docs_can_be_enabled_explicitly(pipeline):
    c = TestClient(create_app(SETTINGS, pipeline, enable_docs=True))
    assert c.get("/openapi.json").status_code == 200


def test_oversized_bodies_are_rejected_before_any_work(pipeline):
    c = TestClient(create_app(SETTINGS, pipeline, max_body_bytes=500))
    r = c.post("/ingest", json={"doc_id": "d", "text": "x " * 1000}, headers=ADMIN)
    assert r.status_code == 413
    assert c.post("/search", json={"query": "small"}, headers=USER).status_code == 200


def test_tenant_storage_quota_is_enforced_with_413():
    small = Settings(jwt_secret=SECRET, max_chunks_per_tenant=2, chunk_words=5, chunk_overlap=1)
    c = TestClient(create_app(small, build_pipeline(small)))
    big = " ".join(f"w{i}" for i in range(40))  # many chunks at 5 words each
    assert c.post("/ingest", json={"doc_id": "big", "text": big, "acl_groups": ["all"]}, headers=ADMIN).status_code == 413
    assert c.post("/ingest", json={"doc_id": "ok", "text": "just five words in here", "acl_groups": ["all"]}, headers=ADMIN).status_code == 200


@pytest.mark.parametrize("raw_length", [b"\xb2", b"abc", b"-1", b"", b"99999999999999999999"])
def test_malformed_content_length_never_causes_a_server_error(pipeline, raw_length):
    import asyncio

    app = create_app(SETTINGS, pipeline, max_body_bytes=500)
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"{}", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST", "path": "/search",
        "raw_path": b"/search", "query_string": b"", "scheme": "http", "server": ("test", 80), "client": ("test", 1),
        "headers": [(b"content-type", b"application/json"), (b"content-length", raw_length)],
    }
    asyncio.run(app(scope, receive, send))
    status = next(m["status"] for m in sent if m["type"] == "http.response.start")
    assert status < 500


def test_current_identity_accepts_hre_session_cookie_and_oidc_verifier(pipeline):
    from security.oidc import VerifiedPrincipal

    class FakeOIDCVerifier:
        def verify(self, raw_token: str) -> VerifiedPrincipal:
            if raw_token == "oidc-valid-token":
                return VerifiedPrincipal(
                    user_id="alice-oidc",
                    tenant_id="t1",
                    groups=frozenset({"all"}),
                    roles=frozenset({"user"}),
                    auth_scheme="oidc",
                    exp=time.time() + 300,
                )
            raise ValueError("bad token")

    c = TestClient(create_app(SETTINGS, pipeline, oidc_verifier=FakeOIDCVerifier()))
    c.cookies.set("hre_session", "oidc-valid-token")

    # Cookie auth succeeds on /search and /auth/me.
    assert c.get("/auth/me").status_code == 200
    assert c.post("/search", json={"query": "hello"}).status_code == 200

    # Non-Bearer Authorization header must not fall back to hre_session cookie.
    assert c.post("/search", json={"query": "hello"}, headers={"Authorization": "Basic abc"}).status_code == 401

    # Cross-origin cookie-auth write is blocked (CSRF defense in depth).
    assert c.post("/search", json={"query": "hello"}, headers={"Origin": "https://evil.example"}).status_code == 403
    assert c.post("/search", json={"query": "hello"}, headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403

    # Bearer header succeeds even when Origin differs.
    assert (
        c.post(
            "/search",
            json={"query": "hello"},
            headers={"Authorization": "Bearer oidc-valid-token", "Origin": "https://app.example"},
        ).status_code
        == 200
    )


def test_create_app_respects_jwt_alg_setting(pipeline):
    secret_512 = "api-unit-test-secret-for-hs512-at-least-64-bytes-long-0123456789abcdef"
    settings_512 = Settings(jwt_secret=secret_512, jwt_alg="HS512")
    c = TestClient(create_app(settings_512, pipeline))
    hs256_tok = jwt.encode(
        {"sub": "alice", "tenant_id": "t1", "groups": ["all"], "roles": ["user"], "exp": int(time.time()) + 300},
        secret_512,
        algorithm="HS256",
    )
    hs512_tok = jwt.encode(
        {"sub": "alice", "tenant_id": "t1", "groups": ["all"], "roles": ["user"], "exp": int(time.time()) + 300},
        secret_512,
        algorithm="HS512",
    )
    assert c.post("/search", json={"query": "q"}, headers={"Authorization": f"Bearer {hs256_tok}"}).status_code == 401
    assert c.post("/search", json={"query": "q"}, headers={"Authorization": f"Bearer {hs512_tok}"}).status_code == 200


def test_platform_stream_rechecks_live_acls_and_respects_web_k(pipeline):
    c = TestClient(create_app(SETTINGS, pipeline))
    ingest(c, doc="d1", text="Refund policy is thirty days.", acl_groups=["all"])

    # Simulate revocation between search_pipeline and stream emission.
    orig_search = pipeline.search

    def revoking_search(*args, **kwargs):
        res = orig_search(*args, **kwargs)
        pipeline.store.set_acl("t1", "d1", [], ["other"])
        return res

    pipeline.search = revoking_search
    r = c.post("/answer/stream", json={"query": "refund policy"}, headers=USER)
    assert r.status_code == 200
    assert "thirty days" not in r.text
    assert "could not find" in r.text.lower()


def test_build_pipeline_does_not_override_anthropic_model_when_gemini_key_present(monkeypatch):
    import sys
    import types

    monkeypatch.setenv("GEMINI_API_KEY", "fake-gemini")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "fake-anthropic")
    seen: list[str] = []

    class FakeAnthropic:
        def __init__(self, **kwargs):
            seen.append("anthropic")

    monkeypatch.setitem(sys.modules, "anthropic", types.SimpleNamespace(Anthropic=FakeAnthropic, APIStatusError=Exception))
    p = build_pipeline(Settings(jwt_secret=SECRET, answerer="llm", llm_model="claude-sonnet-5-5"))
    assert seen == ["anthropic"]
    assert p.answerer is not p.fallback_answerer


def test_pipeline_search_web_uses_web_k_separately_from_k():
    seen_k: list[int] = []

    class FakeWeb:
        name = "fake"

        def search(self, query: str, k: int):
            seen_k.append(k)
            return []

    p = build_pipeline(Settings(jwt_secret=SECRET))
    p.web_provider = FakeWeb()
    from security.auth import Identity

    p.search(Identity("t1", "alice", frozenset({"all"})), "q", k=20, include_web=True, web_k=2)
    assert seen_k == [2]


def test_source_filenames_cleared_on_overwrite_and_delete(pipeline):
    c = TestClient(create_app(SETTINGS, pipeline))
    r_up = c.post(
        "/ingest/file",
        files={"file": ("orig.txt", b"Refunds happen in 30 days.", "text/plain")},
        data={"doc_id": "d1", "acl_groups": "all"},
        headers=ADMIN,
    )
    assert r_up.status_code == 200
    assert c.get("/documents", headers=ADMIN).json()[0]["source_filename"] == "orig.txt"

    # Overwrite via /ingest must clear stale source_filename.
    assert ingest(c, doc="d1", text="Updated refund text.").status_code == 200
    assert c.get("/documents", headers=ADMIN).json()[0]["source_filename"] is None

    # Upload again then delete -> re-upload via /ingest stays clean.
    assert (
        c.post(
            "/ingest/file",
            files={"file": ("second.txt", b"Second file text.", "text/plain")},
            data={"doc_id": "d1", "acl_groups": "all"},
            headers=ADMIN,
        ).status_code
        == 200
    )
    assert c.delete("/docs/d1", headers=ADMIN).status_code == 200
    assert ingest(c, doc="d1", text="Fresh text.").status_code == 200
    assert c.get("/documents", headers=ADMIN).json()[0]["source_filename"] is None


def test_main_body_limit_caps_chunked_bodies_and_reads_env(pipeline, monkeypatch):
    import asyncio

    monkeypatch.setenv("HRE_MAX_REQUEST_BYTES", "123")
    app = create_app(SETTINGS, pipeline)
    sent = []

    async def receive():
        return {"type": "http.request", "body": b"x" * 200, "more_body": False}

    async def send(msg):
        sent.append(msg)

    scope = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "path": "/search",
        "raw_path": b"/search",
        "query_string": b"",
        "scheme": "http",
        "server": ("test", 80),
        "client": ("test", 1),
        "headers": [(b"content-type", b"application/json"), (b"transfer-encoding", b"chunked")],
    }
    asyncio.run(app(scope, receive, send))
    assert next(m["status"] for m in sent if m["type"] == "http.response.start") == 413




