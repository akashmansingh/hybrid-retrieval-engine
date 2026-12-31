"""Workspace ownership: one browser session must not delete another session's uploads."""

from __future__ import annotations

import asyncio

import httpx
import pytest


H = {"X-HRE-Request": "1"}


def test_session_cannot_delete_another_sessions_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    monkeypatch.setenv("HRE_PRODUCTION", "0")
    monkeypatch.setenv("HRE_JWT_SECRET", "workspace-ownership-test-secret-32chars")
    monkeypatch.delenv("HRE_ALLOWED_HOSTS", raising=False)
    from api.deploy_app import build_production_app

    app = build_production_app()
    transport = httpx.ASGITransport(app=app)

    async def session() -> httpx.AsyncClient:
        # Each client has its own cookie jar -> its own hre_sid session.
        return httpx.AsyncClient(transport=transport, base_url="http://test")

    async def main() -> None:
        alice, bob = await session(), await session()
        try:
            r = await alice.post(
                "/ui/api/upload-text",
                headers=H,
                json={"doc_id": "alice-note", "text": "Alice private note about quarterly planning."},
            )
            assert r.status_code == 200, r.text

            denied = await bob.delete("/ui/api/docs/alice-note", headers=H)
            assert denied.status_code == 403, denied.text

            # Bob's workspace must not list Alice's document either.
            ws = await bob.get("/ui/api/workspace")
            assert ws.status_code == 200
            assert all(d["doc_id"] != "alice-note" for d in ws.json()["documents"])

            own = await alice.delete("/ui/api/docs/alice-note", headers=H)
            assert own.status_code == 200, own.text

            missing = await alice.delete("/ui/api/docs/alice-note", headers=H)
            assert missing.status_code == 404, missing.text
        finally:
            await alice.aclose()
            await bob.aclose()

    asyncio.run(main())


def test_workspace_signed_sid_no_overwrite_isolated_suggestions_and_chunks_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    monkeypatch.setenv("HRE_PRODUCTION", "0")
    monkeypatch.setenv("HRE_JWT_SECRET", "workspace-ownership-test-secret-32chars")
    monkeypatch.delenv("HRE_ALLOWED_HOSTS", raising=False)
    monkeypatch.setenv("HRE_ANSWERER", "extractive")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-should-not-report-gemini")
    from api.deploy_app import build_production_app

    app = build_production_app()
    transport = httpx.ASGITransport(app=app)

    async def main() -> None:
        alice = httpx.AsyncClient(transport=transport, base_url="http://test")
        bob = httpx.AsyncClient(transport=transport, base_url="http://test")
        try:
            long_text = " ".join(f"quarterly planning metric_{i}" for i in range(180))
            r_up = await alice.post("/ui/api/upload-text", headers=H, json={"doc_id": "shared-id", "text": long_text})
            assert r_up.status_code == 200
            assert r_up.json()["chunks_indexed"] >= 2  # reads IngestResponse.chunks, not hardcoded 1

            # Forging Alice's unsigned sid value must NOT grant delete/overwrite access.
            raw_cookie = alice.cookies.get("hre_sid", "")
            sid_only = raw_cookie.split(".", 1)[0]
            mallory = httpx.AsyncClient(transport=transport, base_url="http://test")
            mallory.cookies.set("hre_sid", sid_only)
            assert (await mallory.delete("/ui/api/docs/shared-id", headers=H)).status_code == 403
            await mallory.aclose()

            # Cross-session doc_id overwrite must return 409 Conflict.
            r_ow = await bob.post("/ui/api/upload-text", headers=H, json={"doc_id": "shared-id", "text": "Bob overwrite"})
            assert r_ow.status_code == 409

            # Suggestions must NOT leak across sessions or on public /ui/api/status.
            ws_bob = await bob.get("/ui/api/workspace")
            assert ws_bob.status_code == 200 and ws_bob.json()["suggested_queries"] == []
            st = await bob.get("/ui/api/status")
            assert st.status_code == 200
            assert st.json()["suggested_queries"] == []
            assert "llm_provider" not in st.json()

            # Cleanup alice's doc so global catalog stays tidy.
            assert (await alice.delete("/ui/api/docs/shared-id", headers=H)).status_code == 200
        finally:
            await alice.aclose()
            await bob.aclose()

    asyncio.run(main())


def test_workspace_csrf_non_ascii_cookie_extra_form_and_url_collision(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    monkeypatch.setenv("HRE_PRODUCTION", "0")
    monkeypatch.setenv("HRE_JWT_SECRET", "workspace-ownership-test-secret-32chars")
    import ui.workspace_api as wa
    from fastapi import FastAPI

    assert wa._verify_signed_sid("abc.\u00e9" + "0" * 63, "s" * 32) is None

    async def fake_core_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/ingest/url":
            body = __import__("json").loads(request.content.decode())
            assert body["doc_id"] and body["doc_id"] != "report"
            return httpx.Response(200, json={"doc_id": body["doc_id"], "chunks_indexed": 1, "word_count": 5, "suggested_queries": []})
        return httpx.Response(200, json={"chunks": 1})

    app = FastAPI()
    app.include_router(wa.create_workspace_api_router(transport=httpx.MockTransport(fake_core_handler)))
    transport = httpx.ASGITransport(app=app)

    async def main() -> None:
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            # Missing X-HRE-Request header must be rejected with 403.
            r_no_hdr = await client.post("/ui/api/upload-text", json={"doc_id": "x1", "text": "hello"})
            assert r_no_hdr.status_code == 403

            # Cross-origin mutation must be rejected with 403.
            r_cross = await client.post(
                "/ui/api/upload-text",
                headers={**H, "Origin": "https://evil.example"},
                json={"doc_id": "x1", "text": "hello"},
            )
            assert r_cross.status_code == 403

            # Extra form field (tenant_id) on upload-file must be rejected with 422.
            r_extra = await client.post(
                "/ui/api/upload-file",
                headers=H,
                files={"file": ("a.txt", b"hello", "text/plain")},
                data={"tenant_id": "evil"},
            )
            assert r_extra.status_code == 422

            # upload-url without doc_id must assign a collision-free random-suffixed doc_id BEFORE calling core.
            r_url = await client.post(
                "/ui/api/upload-url",
                headers=H,
                json={"url": "https://example.com/report.pdf"},
            )
            assert r_url.status_code == 200
            assert r_url.json()["doc_id"].startswith("report-")

    asyncio.run(main())

