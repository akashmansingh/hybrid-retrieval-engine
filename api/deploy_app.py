"""Unified single-process production ASGI entrypoint for the clean live website.

Run locally with Gemini 2.5 Flash (PowerShell):
    $env:GEMINI_API_KEY = "your-google-ai-studio-key"
    $env:HRE_ANSWERER = "llm"
    $env:HRE_REWRITER = "llm"   # optional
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
from security.demo_guard import assert_safe_deployment_mode, is_demo_mode, is_production_mode
from ui.workspace_api import create_workspace_api_router

logger = logging.getLogger("hre.deploy")
REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv_if_present() -> None:
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and val:
            os.environ.setdefault(key, val)


_load_dotenv_if_present()

# Generate an ephemeral JWT secret for public live-demo containers if none was provided.
if is_demo_mode() and not is_production_mode() and not os.getenv("HRE_JWT_SECRET"):
    os.environ["HRE_JWT_SECRET"] = secrets.token_urlsafe(48)
    logger.info("Generated ephemeral HRE_JWT_SECRET for live website container.")

from api.main import create_app  # noqa: E402

core_app = create_app()
UI_STATIC_DIR = REPO_ROOT / "ui" / "static"


def build_production_app() -> FastAPI:
    """Attach production middleware, clean live-website BFF, and static UI."""
    demo_enabled = assert_safe_deployment_mode()
    max_req_bytes = int(os.getenv("HRE_MAX_REQUEST_BYTES", str(12 * 1024 * 1024)))
    rpm = int(os.getenv("HRE_RATE_LIMIT_RPM", "120"))
    write_rpm = int(os.getenv("HRE_WRITE_RATE_LIMIT_RPM", "30"))

    core_app.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_req_bytes)
    core_app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=rpm,
        write_requests_per_minute=write_rpm,
    )
    core_app.add_middleware(SecurityHeadersMiddleware)

    if demo_enabled:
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
