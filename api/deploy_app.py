"""Unified single-process production ASGI entrypoint for live deployment.

Why a single process?
- Respects AGENTS.md Invariant 9 (single uvicorn worker for the in-memory store).
- Eliminates CORS complexity and avoids paying for two separate services.
- Serves the Console UI at `/`, static assets at `/static/*`, demo BFF routes
  at `/ui/api/*` (strictly gated by `HRE_DEMO_MODE=1`), and the full JWT-protected
  retrieval API (`/ingest`, `/ingest/file`, `/docs`, `/search`, `/answer`, `/health`).

Run locally or in Docker:
    export HRE_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
    export HRE_DEMO_MODE=1
    uvicorn api.deploy_app:app --host 0.0.0.0 --port ${PORT:-8000} --workers 1
"""

from __future__ import annotations

import logging
import os
import secrets
from contextlib import asynccontextmanager
from pathlib import Path
from typing import AsyncIterator

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.prod_middleware import (
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimitMiddleware,
)
from ui.upload_proxy import create_ui_upload_proxy_router

logger = logging.getLogger("hre.deploy")

# Ensure HRE_JWT_SECRET exists in ephemeral demo sandboxes ONLY if explicitly opted in.
# In real deployments (HRE_DEMO_MODE != 1), api.main still refuses to start without HRE_JWT_SECRET.
if os.getenv("HRE_DEMO_MODE", "0") == "1" and not os.getenv("HRE_JWT_SECRET"):
    os.environ["HRE_JWT_SECRET"] = secrets.token_urlsafe(48)
    logger.warning("HRE_DEMO_MODE=1 without HRE_JWT_SECRET: generated an ephemeral process secret.")

# Import the repository's core FastAPI app factory (api/main.py).
from api.main import create_app  # noqa: E402

core_app = create_app()

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_STATIC_DIR = REPO_ROOT / "ui" / "static"


def _inprocess_forward(app_instance: FastAPI):
    client = httpx.Client(transport=httpx.ASGITransport(app=app_instance), base_url="http://localhost:8000")

    def forward(method: str, path: str, headers: dict[str, str], body: bytes | None) -> tuple[int, bytes]:
        r = client.request(method, path, headers=headers, content=body)
        return r.status_code, r.content

    return forward


def _seed_demo_corpus_if_configured(app_instance: FastAPI) -> None:
    """Optionally seed the 6 demo documents on startup when HRE_DEMO_SEED=1."""
    if os.getenv("HRE_DEMO_SEED", "1") != "1":
        return
    secret = os.environ.get("HRE_JWT_SECRET", "")
    if not secret:
        return
    try:
        from ui.server import seed_demo_documents

        ok, msg = seed_demo_documents(_inprocess_forward(app_instance), secret)
        if ok:
            logger.info("Seeded demo corpus via ui.server.")
        else:
            logger.warning("Demo auto-seed failed: %s", msg)
    except Exception as exc:  # pragma: no cover - defensive startup log
        logger.info("Demo auto-seed skipped: %s", exc)


def build_production_app() -> FastAPI:
    """Attach production middleware, demo upload BFF, lifespan seeding, and Console UI to core_app."""
    max_req_bytes = int(os.getenv("HRE_MAX_REQUEST_BYTES", str(6 * 1024 * 1024)))
    rpm = int(os.getenv("HRE_RATE_LIMIT_RPM", "120"))
    write_rpm = int(os.getenv("HRE_WRITE_RATE_LIMIT_RPM", "25"))

    core_app.add_middleware(SecurityHeadersMiddleware)
    core_app.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_req_bytes)
    core_app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=rpm,
        write_requests_per_minute=write_rpm,
    )

    # Chain startup seeding with any existing lifespan on core_app.
    original_lifespan = core_app.router.lifespan_context

    @asynccontextmanager
    async def combined_lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        async with original_lifespan(app_instance):
            _seed_demo_corpus_if_configured(app_instance)
            yield

    core_app.router.lifespan_context = combined_lifespan

    # Mount the Console UI upload/ACL/delete BFF using in-process ASGI transport (zero loopback overhead).
    proxy_router = create_ui_upload_proxy_router(transport=httpx.ASGITransport(app=core_app))
    core_app.include_router(proxy_router)

    # Mount existing ui/server.py `/dev/*` routes for search/answer/benchmark BFF.
    try:
        from ui.server import create_ui_api_router

        secret = os.environ.get("HRE_JWT_SECRET", "")
        if secret:
            core_app.include_router(create_ui_api_router(secret, _inprocess_forward(core_app)))
    except Exception:
        pass

    if UI_STATIC_DIR.exists():
        core_app.mount("/static", StaticFiles(directory=str(UI_STATIC_DIR)), name="ui-static")
        fonts_dir = UI_STATIC_DIR / "fonts"
        if fonts_dir.exists():
            core_app.mount("/fonts", StaticFiles(directory=str(fonts_dir)), name="ui-fonts")

        for asset in ("style.css", "app.js", "upload-panel.css", "upload-panel.js"):
            asset_path = UI_STATIC_DIR / asset
            if asset_path.exists():

                @core_app.get(f"/{asset}", include_in_schema=False)
                async def _serve_asset(p: Path = asset_path) -> FileResponse:
                    return FileResponse(str(p))

        index_html = UI_STATIC_DIR / "index.html"
        if index_html.exists():

            @core_app.get("/", include_in_schema=False)
            async def serve_console_index() -> FileResponse:
                return FileResponse(str(index_html))

    return core_app


app = build_production_app()
