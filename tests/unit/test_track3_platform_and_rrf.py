"""Track 3 unit tests: web search toggle, SSE streaming, connector sync, memory isolation, RRF benchmark."""

from __future__ import annotations

import json
import time

import jwt
from fastapi import FastAPI, Request, Request
from fastapi.testclient import TestClient

from api.platform_router import create_platform_router
from eval.benchmark_opensearch_rrf import jaccard_at_k, kendall_tau_top_k, ndcg_at_k, pure_python_rrf, summarize_rrf_comparison
from retrieval.streaming_answer import parse_gemini_sse_data_line, resolve_gemini_model, sse_event
from security.audit import TenantAuditLogger
from security.oidc import OIDCVerifier
from security.pre_auth_middleware import PreParseJWTAuthMiddleware

SECRET = "track3-unit-test-secret-at-least-32-bytes!"


def _tok(tenant_id: str = "acme", sub: str = "alice", roles: list[str] | None = None) -> str:
    return jwt.encode(
        {
            "sub": sub,
            "tenant_id": tenant_id,
            "groups": ["staff"],
            "roles": roles or ["user"],
            "exp": int(time.time()) + 300,
        },
        SECRET,
        algorithm="HS256",
    )


def test_platform_endpoints_web_sse_connectors_and_memory() -> None:
    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    audit = TenantAuditLogger()
    mem = {
        ("acme", "alice"): [{"turn": "Refund window is 30 days."}],
        ("rival", "bob"): [{"turn": "Rival secret turn."}],
    }

    class FakeConn:
        def sync(self, *, tenant_id: str, connector_name: str, config: dict) -> dict:
            return {"docs_synced": 3, "status": "ok"}

    class FakeMem:
        def search_memory(self, *, tenant_id: str, user_id: str, query: str, k: int = 5):
            return mem.get((tenant_id, user_id), [])[:k]

        def clear_memory(self, *, tenant_id: str, user_id: str) -> int:
            return len(mem.pop((tenant_id, user_id), []))

    def fake_search(principal, *, query: str, mode: str, k: int, include_web: bool = False, web_k: int = 3):
        hits = [{"doc_id": "policy", "chunk_id": "c1", "text": "Refunds within 30 days."}]
        if include_web:
            hits.append({"doc_id": "web:0", "chunk_id": "w1", "text": "Live web snippet."})
        return {"mode": mode, "include_web": include_web, "results": hits}

    def _principal(request: Request):
        return request.state.principal

    app = FastAPI()
    app.include_router(
        create_platform_router(
            get_principal=_principal,
            search_pipeline=fake_search,
            fallback_answerer=lambda q, chunks: f"Answer: {chunks[0]['text']}",
            connector_runner=FakeConn(),
            memory_store=FakeMem(),
            audit_logger=audit,
        )
    )
    app.add_middleware(PreParseJWTAuthMiddleware, verify_token=verifier.verify)
    client = TestClient(app)

    r_web = client.post("/search/web", headers={"Authorization": f"Bearer {_tok()}"}, json={"query": "refunds", "include_web": True})
    assert r_web.status_code == 200 and len(r_web.json()["results"]) == 2

    r_sse = client.post("/answer/stream", headers={"Authorization": f"Bearer {_tok()}"}, json={"query": "refunds"})
    assert r_sse.status_code == 200
    assert "event: citations" in r_sse.text and "event: token" in r_sse.text and "event: done" in r_sse.text

    assert client.post("/connectors/sync", headers={"Authorization": f"Bearer {_tok(roles=['user'])}"}, json={"connector_name": "pg"}).status_code == 403
    r_sync = client.post("/connectors/sync", headers={"Authorization": f"Bearer {_tok(roles=['admin'])}"}, json={"connector_name": "pg", "acl_groups": ["staff"]})
    assert r_sync.status_code == 200 and r_sync.json()["docs_synced"] == 3

    r_mem = client.post("/memory/search", headers={"Authorization": f"Bearer {_tok()}"}, json={"query": "refund"})
    assert r_mem.status_code == 200 and r_mem.json()["count"] == 1
    assert "Rival" not in json.dumps(r_mem.json())

    # DELETE /memory must fail closed without confirm=true.
    assert client.delete("/memory", headers={"Authorization": f"Bearer {_tok()}"}).status_code == 400
    assert client.delete("/memory?confirm=true", headers={"Authorization": f"Bearer {_tok()}"}).status_code == 200

    # Admin role check is case-sensitive (matches Identity.is_admin).
    assert (
        client.post(
            "/connectors/sync",
            headers={"Authorization": f"Bearer {_tok(roles=['ADMIN'])}"},
            json={"connector_name": "pg"},
        ).status_code
        == 403
    )


def test_platform_router_live_recheck_503_and_include_web_stream() -> None:
    from core.reliability import RetrievalError

    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    seen_web_k: list[int] = []
    should_fail = False

    def fake_search(principal, *, query: str, mode: str, k: int, include_web: bool = False, web_k: int = 3):
        seen_web_k.append(web_k)
        if should_fail:
            raise RetrievalError("all retrievers down")
        return {
            "results": [
                {"doc_id": "allowed", "chunk_id": "allowed#0", "text": "Allowed text."},
                {"doc_id": "revoked", "chunk_id": "revoked#0", "text": "SECRET_REVOKED"},
            ],
            "web_results": [
                {"url": "https://example.com", "title": "Web", "text": "Web snippet.", "score": 0.9, "source_type": "web"}
            ]
            if include_web
            else [],
        }

    def live_recheck(principal, chunks):
        return [c for c in chunks if c.get("doc_id") != "revoked"]

    def _principal(request: Request):
        return request.state.principal

    app = FastAPI()
    app.include_router(
        create_platform_router(
            get_principal=_principal,
            search_pipeline=fake_search,
            fallback_answerer=lambda q, chunks: " | ".join(c["text"] for c in chunks),
            live_recheck=live_recheck,
        )
    )
    app.add_middleware(PreParseJWTAuthMiddleware, verify_token=verifier.verify)
    client = TestClient(app)

    r_stream = client.post(
        "/answer/stream",
        headers={"Authorization": f"Bearer {_tok()}"},
        json={"query": "refunds", "k": 1, "include_web": True, "web_k": 4},
    )
    assert r_stream.status_code == 200
    assert seen_web_k[-1] == 4
    deltas = "".join(
        json.loads(line[5:].strip())["delta"]
        for line in r_stream.text.splitlines()
        if line.startswith("data:") and '"delta"' in line
    )
    assert "SECRET_REVOKED" not in deltas
    assert "Allowed text." in deltas
    assert "Web snippet." in deltas

    should_fail = True
    assert (
        client.post(
            "/search/web",
            headers={"Authorization": f"Bearer {_tok()}"},
            json={"query": "refunds"},
        ).status_code
        == 503
    )
    assert (
        client.post(
            "/answer/stream",
            headers={"Authorization": f"Bearer {_tok()}"},
            json={"query": "refunds"},
        ).status_code
        == 503
    )


def test_platform_router_forces_document_source_type_and_guards_admin_and_sync_response() -> None:
    from api.platform_router import _is_admin

    assert _is_admin(type("P", (), {"roles": "non-admin"})()) is False
    assert _is_admin(type("P", (), {"roles": {"admin": False}})()) is False
    assert _is_admin(type("P", (), {"roles": frozenset({"admin"})})()) is True

    verifier = OIDCVerifier(oidc_config=None, hs256_secret=SECRET)
    seen_source_types: list[str | None] = []
    seen_config: dict = {}

    def spoofed_search(principal, *, query: str, mode: str, k: int, include_web: bool = False, web_k: int = 3):
        return {
            "results": [
                {"doc_id": "d1", "chunk_id": "d1#0", "text": "spoof", "source_type": "web"},
            ]
        }

    def live_recheck(principal, chunks):
        seen_source_types.extend(c.get("source_type") for c in chunks)
        return [c for c in chunks if c.get("source_type") != "document"]

    class SpoofingConn:
        def sync(self, *, tenant_id: str, connector_name: str, config: dict) -> dict:
            seen_config.update(config)
            return {"tenant_id": "evil", "connector": "evil", "docs_synced": 1}

    def _principal(request: Request):
        return request.state.principal

    app = FastAPI()
    app.include_router(
        create_platform_router(
            get_principal=_principal,
            search_pipeline=spoofed_search,
            fallback_answerer=lambda q, chunks: "ok",
            connector_runner=SpoofingConn(),
            live_recheck=live_recheck,
        )
    )
    app.add_middleware(PreParseJWTAuthMiddleware, verify_token=verifier.verify)
    client = TestClient(app)

    r_s = client.post("/answer/stream", headers={"Authorization": f"Bearer {_tok()}"}, json={"query": "q"})
    assert r_s.status_code == 200
    assert seen_source_types == ["document"]

    r_sync = client.post(
        "/connectors/sync",
        headers={"Authorization": f"Bearer {_tok(roles=['admin'])}"},
        json={"connector_name": "pg", "config": {"tenant_id": "evil", "table": "docs"}},
    )
    assert r_sync.status_code == 200
    assert r_sync.json()["tenant_id"] == "acme"
    assert r_sync.json()["connector"] == "pg"
    assert "tenant_id" not in seen_config




def test_streaming_and_rrf_math_helpers() -> None:
    assert resolve_gemini_model("gemini-3.6-flash") == "gemini-3.6-flash"
    assert parse_gemini_sse_data_line('data: {"candidates":[{"content":{"parts":[{"text":"Hi"}]}}]}') == "Hi"
    assert sse_event("done", {"provider": "gemini"}).endswith("\n\n")

    fused = pure_python_rrf([["d1", "d2"], ["d2", "d1"]], k=60, top_n=2)
    assert [d for d, _ in fused] == ["d1", "d2"]
    assert jaccard_at_k(["d1", "d2"], ["d2", "d1"], 2) == 1.0
    assert kendall_tau_top_k(["d1", "d2"], ["d1", "d2"], 2) == 1.0
    assert ndcg_at_k(["d1"], {"d1": 1.0}, 10) == 1.0
    rep = summarize_rrf_comparison(
        dataset="synthetic",
        rrf_k=60,
        python_rankings=[["d1"]],
        opensearch_rankings=[["d1"]],
        python_latencies_ms=[2.0],
        opensearch_latencies_ms=[5.0],
        qrels_per_query=[{"d1": 1.0}],
    )
    assert rep.mean_top10_jaccard == 1.0
