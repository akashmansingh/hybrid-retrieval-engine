"""Deployment artifact checks: the files Render and Vercel consume must exist and stay consistent."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_dockerfile_targets_deploy_app_single_worker() -> None:
    text = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "api.deploy_app:app" in text
    assert "--workers 1" in text  # in-memory store: extra workers break read-your-writes
    assert "USER hre" in text  # non-root runtime user
    assert "python-multipart" in text


def test_render_blueprint_is_valid() -> None:
    cfg = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))
    services = cfg["services"]
    assert len(services) == 1
    svc = services[0]
    assert svc["type"] == "web"
    assert svc["runtime"] == "docker"
    assert svc["dockerfilePath"] == "./Dockerfile"
    assert svc["healthCheckPath"] == "/health"
    env_keys = {e["key"] for e in svc["envVars"]}
    assert "HRE_JWT_SECRET" in env_keys and "GEMINI_API_KEY" in env_keys


def test_dockerignore_excludes_secrets_and_bulk_data() -> None:
    lines = {ln.strip() for ln in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines() if ln.strip()}
    for required in (".env", ".git", "data/", "results/"):
        assert required in lines, f".dockerignore must exclude {required}"


def test_vercel_config_proxies_ui_api() -> None:
    cfg = json.loads((ROOT / "ui" / "vercel.json").read_text(encoding="utf-8"))
    destinations = [r["destination"] for r in cfg["rewrites"]]
    assert any(d.endswith("/ui/api/:path*") for d in destinations), "must proxy /ui/api/* to the backend"
    assert any(d == "/static/index.html" for d in destinations), "must serve the SPA at /"


def test_deploy_app_builds_with_demo_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    import httpx

    monkeypatch.setenv("HRE_DEMO_MODE", "1")
    monkeypatch.setenv("HRE_PRODUCTION", "0")
    monkeypatch.delenv("HRE_JWT_SECRET", raising=False)
    monkeypatch.delenv("HRE_ALLOWED_HOSTS", raising=False)
    from api.deploy_app import build_production_app

    async def check() -> None:
        app = build_production_app()
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            assert (await client.get("/health")).status_code == 200
            assert (await client.get("/ui/api/status")).status_code == 200
            assert (await client.get("/")).status_code == 200

    asyncio.run(check())
