"""Unified single-process production ASGI entrypoint (zero pre-seeded data).

Serves:
- Console UI at `/` and `/static/*` (plus crisp SVG favicon at `/favicon.ico`)
- Real-time Workspace BFF at `/ui/api/*` (minting real HS256 JWTs per active identity)
- Core JWT-authenticated RAG API (`/health`, `/ingest`, `/ingest/file`, `/ingest/url`,
  `/docs`, `/docs/{id}/acl`, `/docs/{id}`, `/search`, `/answer`)

Run locally (PowerShell):
    $env:HRE_JWT_SECRET = python -c "import secrets; print(secrets.token_urlsafe(48))"
    $env:HRE_DEMO_MODE = "1"
    uvicorn api.deploy_app:app --host 127.0.0.1 --port 8000 --workers 1
"""

from __future__ import annotations

import logging
import os
import secrets
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from api.prod_middleware import (
    RequestSizeLimitMiddleware,
    SecurityHeadersMiddleware,
    SlidingWindowRateLimitMiddleware,
)
from ui.workspace_api import create_workspace_api_router

logger = logging.getLogger("hre.deploy")

if os.getenv("HRE_DEMO_MODE", "1") == "1" and not os.getenv("HRE_JWT_SECRET"):
    os.environ["HRE_JWT_SECRET"] = secrets.token_urlsafe(48)
    logger.warning("HRE_DEMO_MODE=1 without HRE_JWT_SECRET: generated an ephemeral process secret.")

from api.main import create_app  # noqa: E402

core_app = create_app()

REPO_ROOT = Path(__file__).resolve().parent.parent
UI_STATIC_DIR = REPO_ROOT / "ui" / "static"


def build_production_app() -> FastAPI:
    """Attach production middleware, zero-seed Workspace BFF, and Console UI."""
    max_req_bytes = int(os.getenv("HRE_MAX_REQUEST_BYTES", str(12 * 1024 * 1024)))
    rpm = int(os.getenv("HRE_RATE_LIMIT_RPM", "120"))
    write_rpm = int(os.getenv("HRE_WRITE_RATE_LIMIT_RPM", "30"))

    core_app.add_middleware(SecurityHeadersMiddleware)
    core_app.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_req_bytes)
    core_app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=rpm,
        write_requests_per_minute=write_rpm,
    )

    workspace_router = create_workspace_api_router(transport=httpx.ASGITransport(app=core_app))
    core_app.include_router(workspace_router)

    if UI_STATIC_DIR.exists():
        core_app.mount("/static", StaticFiles(directory=str(UI_STATIC_DIR)), name="ui-static")

        favicon_svg = UI_STATIC_DIR / "favicon.svg"
        if favicon_svg.exists():

            @core_app.get("/favicon.ico", include_in_schema=False)
            async def serve_favicon() -> Response:
                return FileResponse(str(favicon_svg), media_type="image/svg+xml")

        index_html = UI_STATIC_DIR / "index.html"
        if index_html.exists():

            @core_app.get("/", include_in_schema=False)
            async def serve_console_index() -> FileResponse:
                return FileResponse(str(index_html))

    return core_app


app = build_production_app()
