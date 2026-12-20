"""Clean live-website BFF router for Hybrid Retrieval Engine.

Automatically defaults all live website uploads and queries to tenant `default`
and ACL group `public` behind the scenes while signing real JWTs for every backend
call so all core API security invariants stay strictly enforced.
"""

from __future__ import annotations

import hashlib
import hmac
import os
import secrets
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote, urlsplit

import httpx
import jwt
from fastapi import APIRouter, HTTPException, Request, Response
from pydantic import BaseModel, ConfigDict, Field
from starlette.datastructures import UploadFile

from core.config import ALLOWED_JWT_ALGS, MIN_SECRET_BYTES_BY_ALG
from ingest.doc_analyzer import analyze_document_text
from ingest.upload_parser import DEFAULT_MAX_UPLOAD_BYTES, UploadValidationError, slugify_doc_id, slugify_identifier
from security.demo_guard import (
    DEMO_LOCKED_GROUP,
    DEMO_LOCKED_TENANT,
    assert_safe_deployment_mode,
    enforce_demo_tenant_scope,
    is_production_mode,
)
from security.oidc import validate_cookie_csrf

DEFAULT_TENANT = "default"
DEFAULT_GROUP = "public"
SESSION_COOKIE = "hre_sid"
_MAX_SID_CHARS = 160


@dataclass
class WorkspaceDocRecord:
    """In-memory UI catalog entry reflecting live documents uploaded by a browser session."""

    doc_id: str
    tenant_id: str
    acl_groups: list[str]
    chunk_count: int
    word_count: int
    suggested_queries: list[str]
    filename: str
    source_url: str | None = None
    uploaded_at: float = field(default_factory=time.time)
    owner: str = ""  # signed browser session id that uploaded it; only that session may overwrite/delete it


class PasteUploadRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str = Field(min_length=1, max_length=64)
    text: str = Field(min_length=1, max_length=350_000)


class UrlUploadProxyRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=2048)
    doc_id: str | None = Field(default=None, max_length=64)


class WorkspaceQueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: Literal["vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"] = "hybrid"
    k: int = Field(default=5, ge=1, le=20)


def _clean_slug(value: str, field_name: str) -> str:
    try:
        return slugify_identifier(value, max_len=48, field_name=field_name)
    except UploadValidationError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


def _signing_secret() -> str:
    secret = os.getenv("HRE_JWT_SECRET", "")
    alg = os.getenv("HRE_JWT_ALG", "HS256")
    if alg not in ALLOWED_JWT_ALGS:
        raise HTTPException(status_code=500, detail="Unsupported HRE_JWT_ALG configuration.")
    min_bytes = MIN_SECRET_BYTES_BY_ALG[alg]
    if not secret or secret != secret.strip() or len(secret.encode("utf-8")) < min_bytes:
        raise HTTPException(status_code=500, detail=f"HRE_JWT_SECRET ({min_bytes}+ bytes for {alg}) is not configured.")
    return secret


def _mint_jwt(*, sub: str, tenant_id: str, groups: list[str], roles: list[str], ttl_seconds: int = 120) -> str:
    alg = os.getenv("HRE_JWT_ALG", "HS256")
    secret = _signing_secret()
    now = int(time.time())
    claims: dict[str, Any] = {
        "sub": sub,
        "tenant_id": tenant_id,
        "groups": groups,
        "roles": roles,
        "iat": now,
        "exp": now + ttl_seconds,
    }
    return jwt.encode(claims, secret, algorithm=alg)


def _sign_sid(sid: str, secret: str) -> str:
    sig = hmac.new(secret.encode("utf-8"), f"hre_sid:{sid}".encode("utf-8"), hashlib.sha256).hexdigest()
    return f"{sid}.{sig}"


def _verify_signed_sid(cookie_val: str, secret: str) -> str | None:
    if not cookie_val or len(cookie_val) > _MAX_SID_CHARS or "." not in cookie_val:
        return None
    sid, sig = cookie_val.split(".", 1)
    if not sid or not sig or "." in sid or len(sig) != 64 or not sig.isascii():
        return None
    expected = hmac.new(secret.encode("utf-8"), f"hre_sid:{sid}".encode("utf-8"), hashlib.sha256).hexdigest()
    return sid if hmac.compare_digest(sig.encode("ascii"), expected.encode("ascii")) else None


def _is_secure_request(request: Request) -> bool:
    if is_production_mode() or os.getenv("HRE_FORCE_SECURE_COOKIES", "").strip().lower() in {"1", "true", "yes"}:
        return True
    if request.url.scheme == "https":
        return True
    trust_proxy = os.getenv("HRE_TRUST_PROXY_HEADERS", "0").strip().lower() in {"1", "true", "yes"}
    if trust_proxy:
        trusted_cidrs = [c.strip() for c in os.getenv("HRE_TRUSTED_PROXY_CIDRS", "").split(",") if c.strip()]
        if trusted_cidrs:
            from api.prod_middleware import _is_trusted_proxy, _parse_networks

            peer = request.client.host if request.client else ""
            nets = _parse_networks(trusted_cidrs)
            if _is_trusted_proxy(peer, nets):
                proto = request.headers.get("x-forwarded-proto", "").split(",", 1)[0].strip().lower()
                if proto == "https":
                    return True
    return False


def _session_id(request: Request, response: Response) -> str:
    """HMAC-signed opaque per-browser id used only for workspace ownership, never sent to the core API as identity."""
    secret = _signing_secret()
    existing = request.cookies.get(SESSION_COOKIE, "")
    verified = _verify_signed_sid(existing, secret)
    if verified is not None:
        return verified
    sid = secrets.token_urlsafe(18)
    response.set_cookie(
        SESSION_COOKIE,
        _sign_sid(sid, secret),
        httponly=True,
        secure=_is_secure_request(request),
        samesite="lax",
        max_age=30 * 24 * 3600,
        path="/",
    )
    return sid


def _extract_error_detail(resp: httpx.Response) -> str:
    if resp.status_code >= 500:
        return f"Upstream error ({resp.status_code})"
    ctype = resp.headers.get("content-type", "").lower()
    if ctype.startswith("application/json"):
        try:
            body = resp.json()
            if isinstance(body, dict) and "detail" in body:
                return str(body["detail"])
        except Exception:
            pass
    return f"Upstream error ({resp.status_code})"


def _derive_unique_url_doc_id(raw_url: str) -> str:
    name = Path(urlsplit(raw_url).path).stem or "web-doc"
    try:
        base = slugify_doc_id(name)[:48]
    except UploadValidationError:
        base = "web-doc"
    return f"{base}-{secrets.token_hex(4)}"


def _require_csrf(request: Request) -> None:
    if request.method not in {"POST", "PUT", "PATCH", "DELETE"}:
        return
    raw_headers = request.scope.get("headers", ())
    if not validate_cookie_csrf(
        request.method,
        raw_headers,
        scheme=request.url.scheme,
        trusted_origins=(),
    ):
        raise HTTPException(status_code=403, detail="Cross-origin request blocked.")
    if request.headers.get("x-hre-request") != "1":
        raise HTTPException(status_code=403, detail="Missing CSRF request header.")


def create_workspace_api_router(
    *,
    api_base_url: str | None = None,
    transport: httpx.AsyncBaseTransport | None = None,
) -> APIRouter:
    """Create the streamlined live-website BFF router under /ui/api."""
    router = APIRouter(prefix="/ui/api", tags=["workspace"])
    base_url = (api_base_url or os.getenv("HRE_URL", "http://127.0.0.1:8000")).rstrip("/")
    byte_cap = int(os.getenv("HRE_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
    if byte_cap < 1:
        raise ValueError("HRE_MAX_UPLOAD_BYTES must be >= 1")

    catalog: dict[tuple[str, str], WorkspaceDocRecord] = {}
    in_flight: dict[tuple[str, str], str] = {}

    def _client() -> httpx.AsyncClient:
        if transport is not None:
            return httpx.AsyncClient(transport=transport, base_url="http://internal.hre", timeout=60.0, trust_env=False)
        return httpx.AsyncClient(base_url=base_url, timeout=60.0, trust_env=False)

    def _collect_suggestions(owner_sid: str) -> list[str]:
        suggestions: list[str] = []
        for rec in sorted(catalog.values(), key=lambda r: r.uploaded_at, reverse=True):
            if rec.owner != owner_sid:
                continue
            for q in rec.suggested_queries:
                if q not in suggestions and len(suggestions) < 5:
                    suggestions.append(q)
        return suggestions

    def _reserve_doc(tenant: str, doc_id: str, sid: str) -> tuple[str, str]:
        key = (tenant, doc_id)
        existing = catalog.get(key)
        if (existing is not None and existing.owner != sid) or (key in in_flight and in_flight[key] != sid):
            raise HTTPException(status_code=409, detail="Document ID is already owned by another session.")
        in_flight[key] = sid
        return key

    def _release_doc(key: tuple[str, str], sid: str) -> None:
        if in_flight.get(key) == sid:
            in_flight.pop(key, None)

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

        answerer = os.getenv("HRE_ANSWERER", "extractive").strip().lower()
        return {
            "ok": api_ok,
            "answerer": "llm" if answerer == "llm" else "extractive",
            "suggested_queries": [],
        }

    @router.get("/workspace")
    async def get_workspace_state(request: Request, response: Response) -> dict[str, Any]:
        if not assert_safe_deployment_mode():
            raise HTTPException(status_code=403, detail="Demo workspace API is disabled outside demo mode.")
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
        return {"documents": docs_out, "suggested_queries": _collect_suggestions(sid)}

    def _demo_scope_and_mint(*, sub: str, roles: list[str]) -> tuple[str, list[str], str]:
        if not assert_safe_deployment_mode():
            raise HTTPException(status_code=403, detail="Demo workspace API is disabled outside demo mode.")
        try:
            tenant = enforce_demo_tenant_scope(DEMO_LOCKED_TENANT)
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        groups = [DEMO_LOCKED_GROUP]
        return tenant, groups, _mint_jwt(sub=sub, tenant_id=tenant, groups=groups, roles=roles)

    @router.post("/upload-file")
    async def upload_file(request: Request, response: Response) -> dict[str, Any]:
        _require_csrf(request)
        sid = _session_id(request, response)
        tenant, groups, token = _demo_scope_and_mint(sub="web-admin", roles=["admin"])

        form = await request.form()
        extra_fields = sorted(k for k in form.keys() if k not in {"file", "doc_id"})
        if extra_fields:
            raise HTTPException(status_code=422, detail=f"Unexpected form field(s): {', '.join(extra_fields)}")
        file = form.get("file")
        if not isinstance(file, UploadFile):
            raise HTTPException(status_code=422, detail="Missing uploaded file.")
        raw_doc_id = form.get("doc_id")
        doc_id = raw_doc_id if isinstance(raw_doc_id, str) else None

        candidate_raw = doc_id.strip() if doc_id and doc_id.strip() else Path(file.filename or "document").stem
        try:
            candidate_id = slugify_doc_id(candidate_raw)
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        key = _reserve_doc(tenant, candidate_id, sid)
        try:
            raw = await file.read(byte_cap + 1)
            if len(raw) > byte_cap:
                raise HTTPException(status_code=413, detail=f"File exceeds maximum size of {byte_cap} bytes.")

            form_data: dict[str, str] = {"acl_groups": ",".join(groups), "doc_id": candidate_id}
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
        finally:
            _release_doc(key, sid)

    @router.post("/upload-text")
    async def upload_text(req: PasteUploadRequest, request: Request, response: Response) -> dict[str, Any]:
        _require_csrf(request)
        sid = _session_id(request, response)
        tenant, groups, token = _demo_scope_and_mint(sub="web-admin", roles=["admin"])
        doc_id = _clean_slug(req.doc_id, "doc_id")
        key = _reserve_doc(tenant, doc_id, sid)
        try:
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
            chunks_indexed = int(body.get("chunks", body.get("chunks_indexed", body.get("chunk_count", 1))))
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
        finally:
            _release_doc(key, sid)

    @router.post("/upload-url")
    async def upload_url(req: UrlUploadProxyRequest, request: Request, response: Response) -> dict[str, Any]:
        _require_csrf(request)
        sid = _session_id(request, response)
        tenant, groups, token = _demo_scope_and_mint(sub="web-admin", roles=["admin"])
        if req.doc_id and req.doc_id.strip():
            try:
                candidate_id = slugify_doc_id(req.doc_id.strip())
            except UploadValidationError as exc:
                raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        else:
            candidate_id = _derive_unique_url_doc_id(req.url)

        key = _reserve_doc(tenant, candidate_id, sid)
        try:
            async with _client() as client:
                resp = await client.post(
                    "/ingest/url",
                    headers={"Authorization": f"Bearer {token}"},
                    json={
                        "url": req.url,
                        "doc_id": candidate_id,
                        "acl_groups": groups,
                        "acl_users": [],
                    },
                )
            if resp.status_code >= 400:
                raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

            body = resp.json()
            resolved_id = str(body["doc_id"])
            rec = WorkspaceDocRecord(
                doc_id=resolved_id,
                tenant_id=tenant,
                acl_groups=body.get("acl_groups", groups),
                chunk_count=int(body.get("chunks_indexed", 1)),
                word_count=int(body.get("word_count", 0)),
                suggested_queries=list(body.get("suggested_queries", [])),
                filename=str(body.get("filename", resolved_id)),
                source_url=body.get("source_url", req.url),
                owner=sid,
            )
            catalog[(tenant, rec.doc_id)] = rec
            return body
        finally:
            _release_doc(key, sid)

    @router.delete("/docs/{doc_id}")
    async def delete_doc(doc_id: str, request: Request, response: Response) -> dict[str, Any]:
        _require_csrf(request)
        sid = _session_id(request, response)
        tenant, _, token = _demo_scope_and_mint(sub="web-admin", roles=["admin"])
        rec = catalog.get((tenant, doc_id))
        if rec is None:
            raise HTTPException(status_code=404, detail="Document not found in this workspace.")
        if rec.owner != sid:
            raise HTTPException(status_code=403, detail="You can only delete documents you uploaded.")

        safe_id = quote(doc_id, safe="")
        async with _client() as client:
            resp = await client.delete(f"/docs/{safe_id}", headers={"Authorization": f"Bearer {token}"})
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        catalog.pop((tenant, doc_id), None)
        return {"doc_id": doc_id, "deleted": True}

    @router.post("/search")
    async def workspace_search(req: WorkspaceQueryRequest, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        _, _, token = _demo_scope_and_mint(sub="web-user", roles=["user"])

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
    async def workspace_answer(req: WorkspaceQueryRequest, request: Request) -> dict[str, Any]:
        _require_csrf(request)
        _, _, token = _demo_scope_and_mint(sub="web-user", roles=["user"])

        async with _client() as client:
            resp = await client.post(
                "/answer",
                headers={"Authorization": f"Bearer {token}"},
                json={"query": req.query, "mode": req.mode, "k": req.k},
            )
        if resp.status_code >= 400:
            raise HTTPException(status_code=resp.status_code, detail=_extract_error_detail(resp))

        return {"data": resp.json()}

    return router
