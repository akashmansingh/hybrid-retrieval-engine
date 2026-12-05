"""Console UI BFF routes for live document upload, ACL updates, and deletion.

Only active when HRE_DEMO_MODE=1 is set explicitly for the live public demo.
Signs short-lived HS256 JWTs with HRE_JWT_SECRET for the selected demo company
admin so every request still flows through the real JWT auth, pre-filtering,
read-your-writes, and ACL enforcement pipeline.
"""

from __future__ import annotations

import os
import time
from typing import Any

import httpx
import jwt
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

DEMO_PERSONAS: dict[str, dict[str, Any]] = {
    "sam": {"sub": "sam", "name": "Sam Okafor", "tenant_id": "acme", "groups": ["staff"], "roles": ["user"]},
    "priya": {"sub": "priya", "name": "Priya Nair", "tenant_id": "acme", "groups": ["staff", "finance"], "roles": ["user"]},
    "elena": {"sub": "elena", "name": "Elena Rossi", "tenant_id": "acme", "groups": ["staff", "finance", "execs"], "roles": ["admin"]},
    "jo": {"sub": "jo", "name": "Jo Bennett", "tenant_id": "acme", "groups": [], "roles": ["user"]},
    "ben": {"sub": "ben", "name": "Ben Carter", "tenant_id": "rival", "groups": ["staff"], "roles": ["admin"]},
}

DEMO_ADMINS_BY_TENANT: dict[str, dict[str, Any]] = {
    "acme": {"sub": "demo-acme-admin", "tenant_id": "acme", "groups": ["staff", "finance", "execs"], "roles": ["admin"]},
    "rival": {"sub": "demo-rival-admin", "tenant_id": "rival", "groups": ["staff"], "roles": ["admin"]},
}


class PasteUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant: str = Field(pattern="^(acme|rival)$")
    doc_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=250_000)
    acl_groups: list[str] = Field(default_factory=list)


class UpdateAclProxyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant: str = Field(pattern="^(acme|rival)$")
    acl_groups: list[str] = Field(default_factory=list)
    acl_users: list[str] = Field(default_factory=list)


def _demo_enabled() -> bool:
    return os.getenv("HRE_DEMO_MODE", "0").strip().lower() in {"1", "true", "yes"}


def _require_demo_mode() -> None:
    if not _demo_enabled():
        raise HTTPException(status_code=404, detail="Demo upload routes are disabled.")


def _mint_jwt(claims_base: dict[str, Any], ttl_seconds: int = 120) -> str:
    secret = os.getenv("HRE_JWT_SECRET", "")
    if len(secret) < 32:
        raise HTTPException(status_code=500, detail="HRE_JWT_SECRET is not configured.")
    now = int(time.time())
    claims = {**claims_base, "iat": now, "exp": now + ttl_seconds}
    return jwt.encode(claims, secret, algorithm="HS256")


def create_ui_upload_proxy_router(
    *,
    api_base_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> APIRouter:
    """Create BFF routes mounted under /ui/api/... for the Console UI.

    Pass `transport=httpx.ASGITransport(app=core_app)` when running inside the
    unified single-process `api/deploy_app.py` to avoid self-HTTP deadlocks.
    """
    router = APIRouter(prefix="/ui/api", tags=["console-upload"])
    base_url = (api_base_url or os.getenv("HRE_URL", "http://127.0.0.1:8000")).rstrip("/")

    def _client() -> httpx.AsyncClient:
        if transport is not None:
            return httpx.AsyncClient(transport=transport, base_url="http://internal.hre", timeout=30.0)
        return httpx.AsyncClient(base_url=base_url, timeout=30.0)

    @router.post("/upload-file")
    async def proxy_upload_file(
        file: UploadFile = File(...),
        tenant: str = Form("acme"),
        doc_id: str | None = Form(default=None),
        acl_groups: str = Form("staff"),
    ) -> dict[str, Any]:
        _require_demo_mode()
        if tenant not in DEMO_ADMINS_BY_TENANT:
            raise HTTPException(status_code=422, detail="Unknown demo tenant. Choose 'acme' or 'rival'.")

        token = _mint_jwt(DEMO_ADMINS_BY_TENANT[tenant])
        raw = await file.read()
        data: dict[str, str] = {"acl_groups": acl_groups}
        if doc_id and doc_id.strip():
            data["doc_id"] = doc_id.strip()

        async with _client() as client:
            resp = await client.post(
                "/ingest/file",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": (file.filename or "upload.txt", raw, file.content_type or "application/octet-stream")},
                data=data,
            )
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)
        payload = resp.json()
        payload["tenant_id"] = tenant
        return payload

    @router.post("/upload-text")
    async def proxy_upload_text(req: PasteUploadRequest) -> dict[str, Any]:
        _require_demo_mode()
        token = _mint_jwt(DEMO_ADMINS_BY_TENANT[req.tenant])
        t0 = time.perf_counter()
        async with _client() as client:
            resp = await client.post(
                "/ingest",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "doc_id": req.doc_id.strip().lower(),
                    "text": req.text,
                    "acl_groups": req.acl_groups,
                    "acl_users": [],
                },
            )
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)
        body = resp.json()
        return {
            "doc_id": req.doc_id.strip().lower(),
            "tenant_id": req.tenant,
            "acl_groups": req.acl_groups,
            "chunks_indexed": body.get("chunks_indexed", body.get("chunk_count", 1)),
            "ingest_ms": round((time.perf_counter() - t0) * 1000.0, 2),
            "searchable": True,
        }

    @router.get("/docs")
    async def proxy_list_all_demo_docs(persona: str = "elena") -> dict[str, Any]:
        """Fetch live document lists for both demo companies and annotate can_read for the selected persona."""
        _require_demo_mode()
        active = DEMO_PERSONAS.get(persona, DEMO_PERSONAS["elena"])
        active_tenant = active["tenant_id"]
        active_groups = set(active["groups"])

        docs: list[dict[str, Any]] = []
        async with _client() as client:
            for tenant_key, admin_claims in DEMO_ADMINS_BY_TENANT.items():
                token = _mint_jwt(admin_claims)
                resp = await client.get("/documents", headers={"Authorization": f"Bearer {token}"})
                if resp.status_code == 200:
                    for item in resp.json():
                        item_groups = set(item.get("acl_groups", []))
                        can_read = (tenant_key == active_tenant) and bool(active_groups & item_groups)
                        docs.append({**item, "tenant_id": tenant_key, "can_read": can_read})

        return {"persona": persona, "tenant_id": active_tenant, "documents": docs}

    @router.put("/docs/{doc_id}/acl")
    async def proxy_update_acl(doc_id: str, req: UpdateAclProxyRequest) -> dict[str, Any]:
        _require_demo_mode()
        token = _mint_jwt(DEMO_ADMINS_BY_TENANT[req.tenant])
        async with _client() as client:
            resp = await client.put(
                f"/docs/{doc_id}/acl",
                headers={"Authorization": f"Bearer {token}"},
                json={"acl_groups": req.acl_groups, "acl_users": req.acl_users},
            )
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)
        return {"doc_id": doc_id, "tenant_id": req.tenant, "acl_groups": req.acl_groups, "updated": True}

    @router.delete("/docs/{doc_id}")
    async def proxy_delete_doc(doc_id: str, tenant: str = "acme") -> dict[str, Any]:
        _require_demo_mode()
        if tenant not in DEMO_ADMINS_BY_TENANT:
            raise HTTPException(status_code=422, detail="Unknown demo tenant.")
        token = _mint_jwt(DEMO_ADMINS_BY_TENANT[tenant])
        async with _client() as client:
            resp = await client.delete(f"/docs/{doc_id}", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code >= 400:
            detail = resp.json().get("detail", resp.text) if resp.headers.get("content-type", "").startswith("application/json") else resp.text
            raise HTTPException(status_code=resp.status_code, detail=detail)
        return {"doc_id": doc_id, "tenant_id": tenant, "deleted": True}

    return router
