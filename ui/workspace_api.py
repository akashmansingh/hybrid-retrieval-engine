"""Zero-preseeded, real-time Workspace BFF for the Hybrid Retrieval Engine UI.

Starts completely empty:
- Zero pre-seeded people or personas.
- Zero pre-seeded organizations or documents.
- Zero hardcoded query suggestions.

Every upload (local file, pasted text, or public URL) mints a real HS256 JWT,
indexes into the real Dense + BM25 backend, extracts live keywords and queries,
and lets users create custom viewer identities to test multi-tenant ACL boundaries.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import jwt
from fastapi import APIRouter, File, Form, HTTPException, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from ingest.doc_analyzer import analyze_document_text
from ingest.upload_parser import UploadValidationError, slugify_identifier

REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass
class WorkspaceDocRecord:
    """In-memory UI catalog entry reflecting live documents uploaded by the user."""

    doc_id: str
    tenant_id: str
    acl_groups: list[str]
    acl_users: list[str]
    chunk_count: int
    word_count: int
    est_read_minutes: int
    top_keywords: list[str]
    suggested_queries: list[str]
    excerpt: str
    filename: str
    source_url: str | None = None
    uploaded_at: float = field(default_factory=time.time)


class PasteUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(default="default", min_length=1, max_length=48)
    doc_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=350_000)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])


class UrlUploadProxyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(default="default", min_length=1, max_length=48)
    url: str = Field(min_length=8, max_length=2048)
    doc_id: str | None = Field(default=None, max_length=64)
    acl_groups: list[str] = Field(default_factory=lambda: ["public"])


class UpdateAclRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    tenant_id: str = Field(min_length=1, max_length=48)
    acl_groups: list[str] = Field(default_factory=list)
    acl_users: list[str] = Field(default_factory=list)


class WorkspaceSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="hybrid", pattern="^(vector|hybrid|hybrid_rerank|hybrid_rerank_rewrite)$")
    k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = Field(default="default", min_length=1, max_length=48)
    user_id: str = Field(default="workspace-user", min_length=1, max_length=64)
    groups: list[str] = Field(default_factory=list)


class WorkspaceAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="hybrid", pattern="^(vector|hybrid|hybrid_rerank|hybrid_rerank_rewrite)$")
    k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = Field(default="default", min_length=1, max_length=48)
    user_id: str = Field(default="workspace-user", min_length=1, max_length=64)
    groups: list[str] = Field(default_factory=list)


def _workspace_enabled() -> bool:
    return os.getenv("HRE_DEMO_MODE", "1").strip().lower() in {"1", "true", "yes"}


def _require_workspace_enabled() -> None:
    if not _workspace_enabled():
        raise HTTPException(status_code=404, detail="Interactive workspace routes are disabled (set HRE_DEMO_MODE=1).")


def _clean_slug(value: str, field_name: str) -> str:
    try:
        return slugify_identifier(value, max_len=48, field_name=field_name)
    except UploadValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _clean_groups(raw_groups: list[str] | str) -> list[str]:
    parts = raw_groups.split(",") if isinstance(raw_groups, str) else raw_groups
    out: list[str] = []
    for p in parts:
        cleaned = p.strip().lower()
        if cleaned and cleaned not in out:
            out.append(cleaned)
    return out


def _mint_jwt(*, sub: str, tenant_id: str, groups: list[str], roles: list[str], ttl_seconds: int = 120) -> tuple[str, dict[str, Any]]:
    secret = os.getenv("HRE_JWT_SECRET", "")
    if len(secret) < 32:
        raise HTTPException(status_code=500, detail="HRE_JWT_SECRET (32+ chars) is not configured.")
    now = int(time.time())
    claims: dict[str, Any] = {
        "sub": sub,
        "tenant_id": tenant_id,
        "groups": groups,
        "roles": roles,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    token = jwt.encode(claims, secret, algorithm="HS256")
    return token, claims


def _extract_error_detail(resp: httpx.Response) -> str:
    if resp.headers.get("content-type", "").startswith("application/json"):
        try:
            body = resp.json()
            if isinstance(body, dict) and "detail" in body:
                return str(body["detail"])
        except Exception:
            pass
    return resp.text or f"Upstream error ({resp.status_code})"


def _load_latest_eval_summary() -> dict[str, Any]:
    """Read real generated ablation results from results/**/summary.json if present."""
    results_dir = REPO_ROOT / "results"
    if not results_dir.exists():
        return {"available": False, "source": None, "runs": []}

    candidates = sorted(results_dir.rglob("summary.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in candidates:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
            return {
                "available": True,
                "source": str(path.relative_to(REPO_ROOT)).replace("\\", "/"),
                "data": data,
            }
        except Exception:
            continue
    return {"available": False, "source": None, "runs": []}


def create_workspace_api_router(
    *,
    api_base_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> APIRouter:
    """Create the zero-preseeded Workspace BFF router under /ui/api."""
    router = APIRouter(prefix="/ui/api", tags=["workspace"])
    base_url = (api_base_url or os.getenv("HRE_URL", "http://127.0.0.1:8000")).rstrip("/")

    catalog: dict[tuple[str, str], WorkspaceDocRecord] = {}

    def _client() -> httpx.AsyncClient:
        if transport is not None:
            return httpx.AsyncClient(transport=transport, base_url="http://internal.hre", timeout=45.0)
        return httpx.AsyncClient(base_url=base_url, timeout=45.0)

    def _all_tenants_and_groups() -> tuple[list[str], list[str], list[str]]:
        tenants: list[str] = []
        groups: list[str] = []
        suggestions: list[str] = []
        for rec in sorted(catalog.values(), key=lambda r: r.uploaded_at, reverse=True):
            if rec.tenant_id not in tenants:
                tenants.append(rec.tenant_id)
            for g in rec.acl_groups:
                if g not in groups:
                    groups.append(g)
            for q in rec.suggested_queries:
                if q not in suggestions and len(suggestions) < 5:
                    suggestions.append(q)
        return tenants, groups, suggestions

    @router.get("/status")
    async def workspace_status() -> dict[str, Any]:
        """Instant live health & runtime configuration snapshot."""
        api_ok = False
        async with _client() as client:
            try:
                r = await client.get("/health")
                api_ok = r.status_code == 200
            except Exception:
                api_ok = False

        tenants, groups, suggestions = _all_tenants_and_groups()
        return {
            "ok": api_ok,
            "embedder": os.getenv("HRE_EMBEDDER", "hashing"),
            "reranker": os.getenv("HRE_RERANKER", "lexical"),
            "rewriter": os.getenv("HRE_REWRITER", "rules"),
            "answerer": os.getenv("HRE_ANSWERER", "extractive"),
            "docs_count": len(catalog),
            "tenants": tenants,
            "groups": groups,
            "suggested_queries": suggestions,
        }

    @router.get("/workspace")
    async def get_workspace_state(tenant_id: str = "default", groups: str = "") -> dict[str, Any]:
        """Return live uploaded docs, active workspaces, groups, and dynamic suggestions."""
        _require_workspace_enabled()
        viewer_tenant = _clean_slug(tenant_id, "tenant_id")
        viewer_groups = set(_clean_groups(groups))
        tenants, all_groups, suggestions = _all_tenants_and_groups()

        docs_out: list[dict[str, Any]] = []
        for rec in sorted(catalog.values(), key=lambda r: r.uploaded_at, reverse=True):
            can_read = (rec.tenant_id == viewer_tenant) and bool(viewer_groups & set(rec.acl_groups))
            docs_out.append(
                {
                    "doc_id": rec.doc_id,
                    "tenant_id": rec.tenant_id,
                    "filename": rec.filename,
                    "source_url": rec.source_url,
                    "acl_groups": rec.acl_groups,
                    "acl_users": rec.acl_users,
                    "chunk_count": rec.chunk_count,
                    "word_count": rec.word_count,
                    "est_read_minutes": rec.est_read_minutes,
                    "top_keywords": rec.top_keywords,
                    "suggested_queries": rec.suggested_queries,
                    "excerpt": rec.excerpt,
                    "can_read": can_read,
                }
            )

        return {
            "documents": docs_out,
            "tenants": tenants,
            "groups": all_groups,
            "suggested_queries": suggestions,
        }

    @router.post("/upload-file")
    async def upload_file(
        file: UploadFile = File(...),
        tenant_id: str = Form("default"),
        doc_id: str | None = Form(default=None),
        acl_groups: str = Form("public"),
    ) -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(tenant_id, "tenant_id")
        groups = _clean_groups(acl_groups)
        token, _ = _mint_jwt(sub="workspace-admin", tenant_id=tenant, groups=groups or ["public"], roles=["admin"])

        raw = await file.read()
        form_data: dict[str, str] = {"acl_groups": ",".join(groups)}
        if doc_id and doc_id.strip():
            form_data["doc_id"] = doc_id.strip()

        async with _client() as client:
            resp = await client.post(
                "/ingest/file",
                headers={"Authorization": f"Bearer {token}"},
                files={"file": (file.filename or "upload.txt", raw, file.content_type or "application/octet-stream")},
                data=form_data,
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        body = resp.json()
        rec = WorkspaceDocRecord(
            doc_id=body["doc_id"],
            tenant_id=tenant,
            acl_groups=body.get("acl_groups", groups),
            acl_users=body.get("acl_users", []),
            chunk_count=int(body.get("chunks_indexed", 1)),
            word_count=int(body.get("word_count", 0)),
            est_read_minutes=int(body.get("est_read_minutes", 1)),
            top_keywords=list(body.get("top_keywords", [])),
            suggested_queries=list(body.get("suggested_queries", [])),
            excerpt=str(body.get("excerpt", "")),
            filename=str(body.get("filename", file.filename or body["doc_id"])),
        )
        catalog[(tenant, rec.doc_id)] = rec
        return {**body, "tenant_id": tenant}

    @router.post("/upload-text")
    async def upload_text(req: PasteUploadRequest) -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        doc_id = _clean_slug(req.doc_id, "doc_id")
        groups = _clean_groups(req.acl_groups)
        token, _ = _mint_jwt(sub="workspace-admin", tenant_id=tenant, groups=groups or ["public"], roles=["admin"])

        t0 = time.perf_counter()
        analysis = analyze_document_text(req.text)
        async with _client() as client:
            resp = await client.post(
                "/ingest",
                headers={"Authorization": f"Bearer {token}"},
                json={"doc_id": doc_id, "text": req.text, "acl_groups": groups, "acl_users": []},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        body = resp.json()
        chunks_indexed = int(body.get("chunks_indexed", body.get("chunk_count", 1)))
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        rec = WorkspaceDocRecord(
            doc_id=doc_id,
            tenant_id=tenant,
            acl_groups=groups,
            acl_users=[],
            chunk_count=chunks_indexed,
            word_count=analysis.word_count,
            est_read_minutes=analysis.est_read_minutes,
            top_keywords=list(analysis.top_keywords),
            suggested_queries=list(analysis.suggested_queries),
            excerpt=analysis.excerpt,
            filename=f"{doc_id}.txt",
        )
        catalog[(tenant, doc_id)] = rec
        return {
            "doc_id": doc_id,
            "tenant_id": tenant,
            "filename": rec.filename,
            "chunks_indexed": chunks_indexed,
            "word_count": analysis.word_count,
            "est_read_minutes": analysis.est_read_minutes,
            "acl_groups": groups,
            "top_keywords": list(analysis.top_keywords),
            "suggested_queries": list(analysis.suggested_queries),
            "excerpt": analysis.excerpt,
            "ingest_ms": elapsed_ms,
            "searchable": True,
        }

    @router.post("/upload-url")
    async def upload_url(req: UrlUploadProxyRequest) -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.acl_groups)
        token, _ = _mint_jwt(sub="workspace-admin", tenant_id=tenant, groups=groups or ["public"], roles=["admin"])

        async with _client() as client:
            resp = await client.post(
                "/ingest/url",
                headers={"Authorization": f"Bearer {token}"},
                json={
                    "url": req.url,
                    "doc_id": req.doc_id.strip() if req.doc_id and req.doc_id.strip() else None,
                    "acl_groups": groups,
                    "acl_users": [],
                },
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        body = resp.json()
        rec = WorkspaceDocRecord(
            doc_id=body["doc_id"],
            tenant_id=tenant,
            acl_groups=body.get("acl_groups", groups),
            acl_users=body.get("acl_users", []),
            chunk_count=int(body.get("chunks_indexed", 1)),
            word_count=int(body.get("word_count", 0)),
            est_read_minutes=int(body.get("est_read_minutes", 1)),
            top_keywords=list(body.get("top_keywords", [])),
            suggested_queries=list(body.get("suggested_queries", [])),
            excerpt=str(body.get("excerpt", "")),
            filename=str(body.get("filename", body["doc_id"])),
            source_url=body.get("source_url", req.url),
        )
        catalog[(tenant, rec.doc_id)] = rec
        return {**body, "tenant_id": tenant}

    @router.put("/docs/{doc_id}/acl")
    async def update_doc_acl(doc_id: str, req: UpdateAclRequest) -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.acl_groups)
        token, _ = _mint_jwt(sub="workspace-admin", tenant_id=tenant, groups=groups or ["public"], roles=["admin"])

        async with _client() as client:
            resp = await client.put(
                f"/docs/{doc_id}/acl",
                headers={"Authorization": f"Bearer {token}"},
                json={"acl_groups": groups, "acl_users": req.acl_users},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        if (tenant, doc_id) in catalog:
            catalog[(tenant, doc_id)].acl_groups = groups
            catalog[(tenant, doc_id)].acl_users = list(req.acl_users)
        return {"doc_id": doc_id, "tenant_id": tenant, "acl_groups": groups, "updated": True}

    @router.delete("/docs/{doc_id}")
    async def delete_doc(doc_id: str, tenant_id: str = "default") -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(tenant_id, "tenant_id")
        token, _ = _mint_jwt(sub="workspace-admin", tenant_id=tenant, groups=["public"], roles=["admin"])

        async with _client() as client:
            resp = await client.delete(f"/docs/{doc_id}", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        catalog.pop((tenant, doc_id), None)
        return {"doc_id": doc_id, "tenant_id": tenant, "deleted": True}

    @router.post("/search")
    async def workspace_search(req: WorkspaceSearchRequest) -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.groups)
        token, claims = _mint_jwt(sub=req.user_id, tenant_id=tenant, groups=groups, roles=["user"])

        async with _client() as client:
            resp = await client.post(
                "/search",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": req.query, "mode": req.mode, "k": req.k},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        payload = resp.json()
        return {
            "jwt_claims": {
                "sub": claims["sub"],
                "tenant_id": claims["tenant_id"],
                "groups": claims["groups"],
                "roles": claims["roles"],
            },
            "data": payload,
        }

    @router.post("/answer")
    async def workspace_answer(req: WorkspaceAnswerRequest) -> dict[str, Any]:
        _require_workspace_enabled()
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.groups)
        token, claims = _mint_jwt(sub=req.user_id, tenant_id=tenant, groups=groups, roles=["user"])

        async with _client() as client:
            resp = await client.post(
                "/answer",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": req.query, "mode": req.mode, "k": req.k},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        payload = resp.json()
        return {
            "jwt_claims": {
                "sub": claims["sub"],
                "tenant_id": claims["tenant_id"],
                "groups": claims["groups"],
                "roles": claims["roles"],
            },
            "data": payload,
        }

    @router.get("/eval-summary")
    async def get_eval_summary() -> dict[str, Any]:
        return _load_latest_eval_summary()

    return router
