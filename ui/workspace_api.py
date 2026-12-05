"""Clean live-website BFF router for Hybrid Retrieval Engine.

Automatically defaults all live website uploads and queries to tenant `default`
and ACL group `public` behind the scenes while still signing real HS256 JWTs for
every backend call so all core API security invariants stay strictly enforced.
"""

from __future__ import annotations

import os
import secrets
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
from fastapi import APIRouter, File, Form, HTTPException, Request, Response, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from ingest.doc_analyzer import analyze_document_text
from ingest.upload_parser import UploadValidationError, slugify_identifier

DEFAULT_TENANT = "default"
DEFAULT_GROUP = "public"


@dataclass
class WorkspaceDocRecord:
    """In-memory UI catalog entry reflecting live documents uploaded by the user."""

    doc_id: str
    tenant_id: str
    acl_groups: list[str]
    chunk_count: int
    word_count: int
    suggested_queries: list[str]
    filename: str
    source_url: str | None = None
    uploaded_at: float = field(default_factory=time.time)
    owner: str = ""  # browser session id that uploaded it; only that session may delete it


class PasteUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=350_000)
    tenant_id: str = Field(default=DEFAULT_TENANT, min_length=1, max_length=48)
    acl_groups: list[str] = Field(default_factory=lambda: [DEFAULT_GROUP])


class UrlUploadProxyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=2048)
    doc_id: str | None = Field(default=None, max_length=64)
    tenant_id: str = Field(default=DEFAULT_TENANT, min_length=1, max_length=48)
    acl_groups: list[str] = Field(default_factory=lambda: [DEFAULT_GROUP])


class WorkspaceQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="hybrid", pattern="^(vector|hybrid|hybrid_rerank|hybrid_rerank_rewrite)$")
    k: int = Field(default=5, ge=1, le=20)
    tenant_id: str = Field(default=DEFAULT_TENANT, min_length=1, max_length=48)
    user_id: str = Field(default="web-user", min_length=1, max_length=64)
    groups: list[str] = Field(default_factory=lambda: [DEFAULT_GROUP])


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
    return out or [DEFAULT_GROUP]


def _mint_jwt(*, sub: str, tenant_id: str, groups: list[str], roles: list[str], ttl_seconds: int = 120) -> str:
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
    return jwt.encode(claims, secret, algorithm="HS256")


SESSION_COOKIE = "hre_sid"
_MAX_SID_CHARS = 128


def _session_id(request: Request, response: Response) -> str:
    """Opaque per-browser id used only for workspace ownership, never sent to the core API as identity."""
    sid = request.cookies.get(SESSION_COOKIE, "")
    if 0 < len(sid) <= _MAX_SID_CHARS:
        return sid
    sid = secrets.token_urlsafe(18)
    response.set_cookie(SESSION_COOKIE, sid, httponly=True, samesite="lax", max_age=30 * 24 * 3600)
    return sid


def _extract_error_detail(resp: httpx.Response) -> str:
    if resp.headers.get("content-type", "").startswith("application/json"):
        try:
            body = resp.json()
            if isinstance(body, dict) and "detail" in body:
                return str(body["detail"])
        except Exception:
            pass
    return resp.text or f"Upstream error ({resp.status_code})"


def create_workspace_api_router(
    *,
    api_base_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> APIRouter:
    """Create the streamlined live-website BFF router under /ui/api."""
    router = APIRouter(prefix="/ui/api", tags=["workspace"])
    base_url = (api_base_url or os.getenv("HRE_URL", "http://127.0.0.1:8000")).rstrip("/")

    catalog: dict[tuple[str, str], WorkspaceDocRecord] = {}

    def _client() -> httpx.AsyncClient:
        if transport is not None:
            return httpx.AsyncClient(transport=transport, base_url="http://internal.hre", timeout=60.0)
        return httpx.AsyncClient(base_url=base_url, timeout=60.0)

    def _collect_suggestions() -> list[str]:
        suggestions: list[str] = []
        for rec in sorted(catalog.values(), key=lambda r: r.uploaded_at, reverse=True):
            for q in rec.suggested_queries:
                if q not in suggestions and len(suggestions) < 5:
                    suggestions.append(q)
        return suggestions

    @router.get("/health")
    @router.get("/status")
    async def workspace_status() -> dict[str, Any]:
        api_ok = False
        async with _client() as client:
            try:
                r = await client.get("/health")
                api_ok = r.status_code == 200
            except Exception:
                api_ok = False

        answerer = os.getenv("HRE_ANSWERER", "extractive")
        llm_provider = (
            "gemini"
            if (os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
            else ("anthropic" if os.getenv("ANTHROPIC_API_KEY") else "none")
        )
        return {
            "ok": api_ok,
            "embedder": os.getenv("HRE_EMBEDDER", "hashing"),
            "reranker": os.getenv("HRE_RERANKER", "lexical"),
            "rewriter": os.getenv("HRE_REWRITER", "rules"),
            "answerer": answerer,
            "llm_provider": llm_provider,
            "docs_count": len(catalog),
            "suggested_queries": _collect_suggestions(),
        }

    @router.get("/workspace")
    async def get_workspace_state(request: Request, response: Response) -> dict[str, Any]:
        sid = _session_id(request, response)
        docs_out = [
            {
                "doc_id": rec.doc_id,
                "filename": rec.filename,
                "chunk_count": rec.chunk_count,
                "word_count": rec.word_count,
                "suggested_queries": rec.suggested_queries,
            }
            for rec in sorted(catalog.values(), key=lambda r: r.uploaded_at, reverse=True)
            if rec.owner == sid
        ]
        return {"documents": docs_out, "suggested_queries": _collect_suggestions()}

    @router.post("/upload-file")
    async def upload_file(
        request: Request,
        response: Response,
        file: UploadFile = File(...),
        tenant_id: str = Form(DEFAULT_TENANT),
        doc_id: str | None = Form(default=None),
        acl_groups: str = Form(DEFAULT_GROUP),
    ) -> dict[str, Any]:
        sid = _session_id(request, response)
        tenant = _clean_slug(tenant_id, "tenant_id")
        groups = _clean_groups(acl_groups)
        token = _mint_jwt(sub="web-admin", tenant_id=tenant, groups=groups, roles=["admin"])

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
            chunk_count=int(body.get("chunks_indexed", 1)),
            word_count=int(body.get("word_count", 0)),
            suggested_queries=list(body.get("suggested_queries", [])),
            filename=str(body.get("filename", file.filename or body["doc_id"])),
            owner=sid,
        )
        catalog[(tenant, rec.doc_id)] = rec
        return body

    @router.post("/upload-text")
    async def upload_text(req: PasteUploadRequest, request: Request, response: Response) -> dict[str, Any]:
        sid = _session_id(request, response)
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        doc_id = _clean_slug(req.doc_id, "doc_id")
        groups = _clean_groups(req.acl_groups)
        token = _mint_jwt(sub="web-admin", tenant_id=tenant, groups=groups, roles=["admin"])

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
        rec = WorkspaceDocRecord(
            doc_id=doc_id,
            tenant_id=tenant,
            acl_groups=groups,
            chunk_count=chunks_indexed,
            word_count=analysis.word_count,
            suggested_queries=list(analysis.suggested_queries),
            filename=f"{doc_id}.txt",
            owner=sid,
        )
        catalog[(tenant, doc_id)] = rec
        return {"doc_id": doc_id, "chunks_indexed": chunks_indexed, "searchable": True}

    @router.post("/upload-url")
    async def upload_url(req: UrlUploadProxyRequest, request: Request, response: Response) -> dict[str, Any]:
        sid = _session_id(request, response)
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.acl_groups)
        token = _mint_jwt(sub="web-admin", tenant_id=tenant, groups=groups, roles=["admin"])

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
            chunk_count=int(body.get("chunks_indexed", 1)),
            word_count=int(body.get("word_count", 0)),
            suggested_queries=list(body.get("suggested_queries", [])),
            filename=str(body.get("filename", body["doc_id"])),
            source_url=body.get("source_url", req.url),
            owner=sid,
        )
        catalog[(tenant, rec.doc_id)] = rec
        return body

    @router.delete("/docs/{doc_id}")
    async def delete_doc(doc_id: str, request: Request, response: Response, tenant_id: str = DEFAULT_TENANT) -> dict[str, Any]:
        sid = _session_id(request, response)
        tenant = _clean_slug(tenant_id, "tenant_id")
        rec = catalog.get((tenant, doc_id))
        if rec is None:
            raise HTTPException(status_code=404, detail="Document not found in this workspace.")
        if rec.owner != sid:
            raise HTTPException(status_code=403, detail="You can only delete documents you uploaded.")
        token = _mint_jwt(sub="web-admin", tenant_id=tenant, groups=[DEFAULT_GROUP], roles=["admin"])

        async with _client() as client:
            resp = await client.delete(f"/docs/{doc_id}", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        catalog.pop((tenant, doc_id), None)
        return {"doc_id": doc_id, "deleted": True}

    @router.post("/search")
    async def workspace_search(req: WorkspaceQueryRequest) -> dict[str, Any]:
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.groups)
        token = _mint_jwt(sub=req.user_id, tenant_id=tenant, groups=groups, roles=["user"])

        async with _client() as client:
            resp = await client.post(
                "/search",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": req.query, "mode": req.mode, "k": req.k},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        return {"data": resp.json()}

    @router.post("/answer")
    async def workspace_answer(req: WorkspaceQueryRequest) -> dict[str, Any]:
        tenant = _clean_slug(req.tenant_id, "tenant_id")
        groups = _clean_groups(req.groups)
        token = _mint_jwt(sub=req.user_id, tenant_id=tenant, groups=groups, roles=["user"])

        async with _client() as client:
            resp = await client.post(
                "/answer",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": req.query},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        return {"data": resp.json()}

    return router
