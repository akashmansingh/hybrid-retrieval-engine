"""Unified single-process production ASGI entrypoint for the clean live website.

Run locally with Gemini (PowerShell):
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
    if is_production_mode():
        return
    env_path = REPO_ROOT / ".env"
    if not env_path.is_file():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in {'"', "'"}:
            val = val[1:-1]
        if key and val:
            os.environ.setdefault(key, val)


def build_production_app() -> FastAPI:
    """Build outer app with prod middleware wrapping the UI BFF and core API without loopback."""
    _load_dotenv_if_present()
    demo_enabled = assert_safe_deployment_mode()
    prod_mode = is_production_mode()
    if prod_mode and os.getenv("HRE_ENABLE_DOCS") == "1":
        raise RuntimeError("HRE_ENABLE_DOCS=1 is forbidden when HRE_PRODUCTION=1.")

    # Generate an ephemeral JWT secret for public live-demo containers if none was provided.
    if demo_enabled and not prod_mode and not os.getenv("HRE_JWT_SECRET"):
        os.environ["HRE_JWT_SECRET"] = secrets.token_urlsafe(48)
        logger.info("Generated ephemeral HRE_JWT_SECRET for live website container.")

    from api.main import create_app

    max_req_bytes = int(os.getenv("HRE_MAX_REQUEST_BYTES", str(12 * 1024 * 1024)))
    rpm = int(os.getenv("HRE_RATE_LIMIT_RPM", "120"))
    write_rpm = int(os.getenv("HRE_WRITE_RATE_LIMIT_RPM", "30"))
    if max_req_bytes < 1 or rpm < 1 or write_rpm < 1:
        raise ValueError("HRE_MAX_REQUEST_BYTES, HRE_RATE_LIMIT_RPM, and HRE_WRITE_RATE_LIMIT_RPM must be >= 1")
    trust_proxy = os.getenv("HRE_TRUST_PROXY_HEADERS", "0").strip().lower() in {"1", "true", "yes"}
    trusted_cidrs = [c.strip() for c in os.getenv("HRE_TRUSTED_PROXY_CIDRS", "").split(",") if c.strip()]
    if trust_proxy and not trusted_cidrs:
        raise RuntimeError("HRE_TRUST_PROXY_HEADERS=1 requires non-empty HRE_TRUSTED_PROXY_CIDRS.")

    # core_app has no outer middleware, so BFF calls via ASGITransport do NOT double-buffer or collapse rate limits.
    core_app = create_app(
        max_body_bytes=max_req_bytes,
        enable_body_limit=False,
        enable_docs=False if prod_mode else None,
    )
    outer_app = FastAPI(title="Hybrid Retrieval Engine", version="0.1.0", docs_url=None, redoc_url=None, openapi_url=None)

    if demo_enabled:
        workspace_router = create_workspace_api_router(transport=httpx.ASGITransport(app=core_app))
        outer_app.include_router(workspace_router)

    ui_static_dir = REPO_ROOT / "ui" / "static"
    if ui_static_dir.exists():
        outer_app.mount("/static", StaticFiles(directory=str(ui_static_dir)), name="ui-static")

        favicon_svg = ui_static_dir / "favicon.svg"
        if favicon_svg.exists():

            @outer_app.get("/favicon.ico", include_in_schema=False)
            async def serve_favicon() -> Response:
                return FileResponse(str(favicon_svg), media_type="image/svg+xml")

        index_html = ui_static_dir / "index.html"
        if index_html.exists():

            @outer_app.get("/", include_in_schema=False)
            async def serve_console_index() -> FileResponse:
                return FileResponse(str(index_html))

    # Mount core API routes at root AFTER /, /favicon.ico, /static, and /ui/api.
    outer_app.mount("/", core_app)

    # Middleware order (innermost -> outermost): Size -> RateLimit -> SecurityHeaders (headers appear on 413/429).
    outer_app.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_req_bytes)
    outer_app.add_middleware(
        SlidingWindowRateLimitMiddleware,
        requests_per_minute=rpm,
        write_requests_per_minute=write_rpm,
        trust_proxy_headers=trust_proxy,
        trusted_proxy_cidrs=trusted_cidrs,
    )
    outer_app.add_middleware(
        SecurityHeadersMiddleware,
        trust_proxy_headers=trust_proxy,
        trusted_proxy_cidrs=trusted_cidrs,
    )
    allowed_hosts = [h.strip() for h in os.getenv("HRE_ALLOWED_HOSTS", "").split(",") if h.strip()]
    if allowed_hosts:
        from starlette.middleware.trustedhost import TrustedHostMiddleware

        outer_app.add_middleware(TrustedHostMiddleware, allowed_hosts=allowed_hosts)
    return outer_app


app = build_production_app()
core_app = app  # backwards compatibility alias for callers referencing api.deploy_app.core_app
