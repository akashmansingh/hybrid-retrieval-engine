"""Workspace ownership: one browser session must not delete another session's uploads."""

from __future__ import annotations

import asyncio

import httpx
import pytest


def test_session_cannot_delete_another_sessions_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    import api.deploy_app as deploy

    app = deploy.app
    transport = httpx.ASGITransport(app=app)

    async def session() -> httpx.AsyncClient:
        # Each client has its own cookie jar -> its own hre_sid session.
        return httpx.AsyncClient(transport=transport, base_url="http://test")

    async def main() -> None:
        alice, bob = await session(), await session()
        try:
            r = await alice.post(
                "/ui/api/upload-text",
                json={"doc_id": "alice-note", "text": "Alice private note about quarterly planning."},
            )
            assert r.status_code == 200, r.text

            denied = await bob.delete("/ui/api/docs/alice-note")
            assert denied.status_code == 403, denied.text

            # Bob's workspace must not list Alice's document either.
            ws = await bob.get("/ui/api/workspace")
            assert ws.status_code == 200
            assert all(d["doc_id"] != "alice-note" for d in ws.json()["documents"])

            own = await alice.delete("/ui/api/docs/alice-note")
            assert own.status_code == 200, own.text

            missing = await alice.delete("/ui/api/docs/alice-note")
            assert missing.status_code == 404, missing.text
        finally:
            await alice.aclose()
            await bob.aclose()

    asyncio.run(main())


def test_workspace_signed_sid_no_overwrite_isolated_suggestions_and_chunks_count(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    monkeypatch.setenv("HRE_ANSWERER", "extractive")
    monkeypatch.setenv("GEMINI_API_KEY", "fake-should-not-report-gemini")
    import api.deploy_app as deploy

    app = deploy.app
    transport = httpx.ASGITransport(app=app)

    async def main() -> None:
        alice = httpx.AsyncClient(transport=transport, base_url="http://test")
        bob = httpx.AsyncClient(transport=transport, base_url="http://test")
        try:
            long_text = " ".join(f"quarterly planning metric_{i}" for i in range(180))
            r_up = await alice.post("/ui/api/upload-text", json={"doc_id": "shared-id", "text": long_text})
            assert r_up.status_code == 200
            assert r_up.json()["chunks_indexed"] >= 2  # reads IngestResponse.chunks, not hardcoded 1

            # Forging Alice's unsigned sid value must NOT grant delete/overwrite access.
            raw_cookie = alice.cookies.get("hre_sid", "")
            sid_only = raw_cookie.split(".", 1)[0]
            mallory = httpx.AsyncClient(transport=transport, base_url="http://test")
            mallory.cookies.set("hre_sid", sid_only)
            assert (await mallory.delete("/ui/api/docs/shared-id")).status_code == 403
            await mallory.aclose()

            # Cross-session doc_id overwrite must return 409 Conflict.
            r_ow = await bob.post("/ui/api/upload-text", json={"doc_id": "shared-id", "text": "Bob overwrite"})
            assert r_ow.status_code == 409

            # Suggestions must NOT leak across sessions or on public /ui/api/status.
            ws_bob = await bob.get("/ui/api/workspace")
            assert ws_bob.status_code == 200 and ws_bob.json()["suggested_queries"] == []
            st = await bob.get("/ui/api/status")
            assert st.status_code == 200
            assert st.json()["suggested_queries"] == []
            assert st.json()["llm_provider"] == "none"

            # Cleanup alice's doc so global catalog stays tidy.
            assert (await alice.delete("/ui/api/docs/shared-id")).status_code == 200
        finally:
            await alice.aclose()
            await bob.aclose()

    asyncio.run(main())

