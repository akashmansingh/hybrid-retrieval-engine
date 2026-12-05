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
