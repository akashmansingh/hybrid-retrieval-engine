"""FastAPI router for live multipart file upload, URL ingest, and tenant-scoped listing.

Security invariants preserved:
1. Tenant ID, user ID, groups, and roles come ONLY from the verified JWT.
2. Any attempt to pass identity fields (`tenant_id`, `user_id`, `roles`, `groups`, `sub`)
   in form/JSON payloads is rejected with HTTP 422.
3. Ingest returns only after both dense and BM25 indexes commit (read-your-writes).
4. Document listing is strictly scoped to the caller's verified JWT tenant_id.
"""

from __future__ import annotations

import asyncio
import os
import time
from typing import Any, Callable

from fastapi import APIRouter, Depends, File, Form, HTTPException, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field

from ingest.doc_analyzer import analyze_document_text
from ingest.upload_parser import DEFAULT_MAX_UPLOAD_BYTES, UploadValidationError, parse_uploaded_bytes
from ingest.url_fetcher import fetch_and_parse_url
from retrieval.coordinator import SyncError
from retrieval.store import QuotaExceeded

_MAX_ACL_ITEMS = 1000
_MAX_ACL_ITEM_CHARS = 256


class UrlIngestRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    url: str = Field(min_length=8, max_length=2048)
    doc_id: str | None = Field(default=None, max_length=64)
    acl_groups: list[str] = Field(default_factory=list)
    acl_users: list[str] = Field(default_factory=list)


class UploadIngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    filename: str
    extension: str
    byte_size: int
    page_count: int | None
    char_count: int
    word_count: int
    est_read_minutes: int
    chunks_indexed: int
    acl_groups: list[str]
    acl_users: list[str]
    top_keywords: list[str]
    suggested_queries: list[str]
    excerpt: str
    ingest_ms: float
    source_url: str | None = None
    searchable: bool = True


class DocumentSummary(BaseModel):
    model_config = ConfigDict(extra="forbid")

    doc_id: str
    tenant_id: str
    acl_groups: list[str]
    acl_users: list[str]
    chunk_count: int
    can_read: bool
    source_filename: str | None = None


def _parse_csv_list(raw: str | None, *, lowercase: bool = False, field_name: str = "acl") -> list[str]:
    if not raw:
        return []
    parts = raw.split(",", _MAX_ACL_ITEMS + 2)
    if len(parts) > _MAX_ACL_ITEMS:
        raise HTTPException(status_code=422, detail=f"{field_name} exceeds {_MAX_ACL_ITEMS} entries.")
    out: list[str] = []
    seen: set[str] = set()
    for part in parts:
        cleaned = part.strip().lower() if lowercase else part.strip()
        if not cleaned:
            continue
        if len(cleaned) > _MAX_ACL_ITEM_CHARS or not cleaned.isprintable():
            raise HTTPException(status_code=422, detail=f"Invalid {field_name} entry.")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _validate_acl_list(values: list[str], *, lowercase: bool = False, field_name: str = "acl") -> list[str]:
    if len(values) > _MAX_ACL_ITEMS:
        raise HTTPException(status_code=422, detail=f"{field_name} exceeds {_MAX_ACL_ITEMS} entries.")
    out: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = raw.strip().lower() if lowercase else raw.strip()
        if not cleaned:
            continue
        if len(cleaned) > _MAX_ACL_ITEM_CHARS or not cleaned.isprintable():
            raise HTTPException(status_code=422, detail=f"Invalid {field_name} entry.")
        if cleaned not in seen:
            seen.add(cleaned)
            out.append(cleaned)
    return out


def _is_admin(principal: Any) -> bool:
    roles = getattr(principal, "roles", ()) or ()
    return isinstance(roles, (frozenset, set, list, tuple)) and "admin" in roles


def _can_read(principal: Any, acl_users: set[str], acl_groups: set[str]) -> bool:
    """Empty ACL denies access to everyone (mirrors security/acl.py)."""
    if not acl_users and not acl_groups:
        return False
    user_id = str(getattr(principal, "user_id", "") or "")
    groups = {str(g) for g in (getattr(principal, "groups", ()) or ())}
    return (user_id in acl_users) or bool(groups & acl_groups)


def _extract_chunk_count(result: Any) -> int:
    if isinstance(result, int):
        return result
    if isinstance(result, dict):
        return int(result.get("chunks_indexed", result.get("chunk_count", 0)))
    return int(getattr(result, "chunks_indexed", getattr(result, "chunk_count", 0)))


def create_upload_router(
    *,
    get_principal: Callable[..., Any],
    ingest_document: Callable[..., Any],
    list_tenant_documents: Callable[[str], list[dict[str, Any]]] | None = None,
    max_upload_bytes: int | None = None,
) -> APIRouter:
    """Build an APIRouter wired to the existing auth dependency and ingest pipeline."""
    router = APIRouter(tags=["upload"])
    byte_cap = (
        max_upload_bytes
        if max_upload_bytes is not None
        else int(os.getenv("HRE_MAX_UPLOAD_BYTES", str(DEFAULT_MAX_UPLOAD_BYTES)))
    )

    @router.post("/ingest/file", response_model=UploadIngestResponse)
    async def ingest_file(
        request: Request,
        file: UploadFile = File(...),
        doc_id: str | None = Form(default=None),
        acl_groups: str = Form(default=""),
        acl_users: str = Form(default=""),
        principal: Any = Depends(get_principal),
    ) -> UploadIngestResponse:
        if not _is_admin(principal):
            raise HTTPException(status_code=403, detail="Admin role required to ingest documents.")

        form = await request.form()
        allowed_fields = {"file", "doc_id", "acl_groups", "acl_users"}
        unexpected_fields = set(form.keys()) - allowed_fields
        if unexpected_fields:
            raise HTTPException(
                status_code=422,
                detail=f"Unexpected form fields: {sorted(unexpected_fields)}. Identity comes only from JWT.",
            )

        t0 = time.perf_counter()
        groups_list = _parse_csv_list(acl_groups, lowercase=False, field_name="acl_groups")
        users_list = _parse_csv_list(acl_users, lowercase=False, field_name="acl_users")
        payload = await file.read(byte_cap + 1)
        try:
            parsed = await asyncio.to_thread(
                parse_uploaded_bytes,
                file.filename or "",
                payload,
                doc_id=doc_id,
                content_type=file.content_type,
                max_bytes=byte_cap,
            )
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        analysis = await asyncio.to_thread(analyze_document_text, parsed.text)

        try:
            result = await asyncio.to_thread(
                ingest_document,
                principal,
                doc_id=parsed.doc_id,
                text=parsed.text,
                acl_groups=groups_list,
                acl_users=users_list,
                metadata={
                    "source_filename": parsed.filename,
                    "extension": parsed.extension,
                    "byte_size": parsed.byte_size,
                    "page_count": parsed.page_count,
                },
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (OverflowError, QuotaExceeded) as exc:
            raise HTTPException(status_code=413, detail="Tenant storage quota exceeded.") from exc
        except SyncError as exc:
            raise HTTPException(status_code=503, detail="Storage sync temporarily unavailable.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return UploadIngestResponse(
            doc_id=parsed.doc_id,
            filename=parsed.filename,
            extension=parsed.extension,
            byte_size=parsed.byte_size,
            page_count=parsed.page_count,
            char_count=analysis.char_count,
            word_count=analysis.word_count,
            est_read_minutes=analysis.est_read_minutes,
            chunks_indexed=_extract_chunk_count(result),
            acl_groups=groups_list,
            acl_users=users_list,
            top_keywords=list(analysis.top_keywords),
            suggested_queries=list(analysis.suggested_queries),
            excerpt=analysis.excerpt,
            ingest_ms=elapsed_ms,
            searchable=True,
        )

    @router.post("/ingest/url", response_model=UploadIngestResponse)
    async def ingest_url(
        req: UrlIngestRequest,
        principal: Any = Depends(get_principal),
    ) -> UploadIngestResponse:
        if not _is_admin(principal):
            raise HTTPException(status_code=403, detail="Admin role required to ingest documents.")

        t0 = time.perf_counter()
        groups_list = _validate_acl_list(req.acl_groups, lowercase=False, field_name="acl_groups")
        users_list = _validate_acl_list(req.acl_users, lowercase=False, field_name="acl_users")
        try:
            parsed, final_url = await fetch_and_parse_url(req.url, doc_id=req.doc_id, max_bytes=byte_cap)
        except UploadValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc

        analysis = await asyncio.to_thread(analyze_document_text, parsed.text)

        try:
            result = await asyncio.to_thread(
                ingest_document,
                principal,
                doc_id=parsed.doc_id,
                text=parsed.text,
                acl_groups=groups_list,
                acl_users=users_list,
                metadata={
                    "source_filename": parsed.filename,
                    "source_url": final_url,
                    "extension": parsed.extension,
                    "byte_size": parsed.byte_size,
                    "page_count": parsed.page_count,
                },
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except (OverflowError, QuotaExceeded) as exc:
            raise HTTPException(status_code=413, detail="Tenant storage quota exceeded.") from exc
        except SyncError as exc:
            raise HTTPException(status_code=503, detail="Storage sync temporarily unavailable.") from exc
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return UploadIngestResponse(
            doc_id=parsed.doc_id,
            filename=parsed.filename,
            extension=parsed.extension,
            byte_size=parsed.byte_size,
            page_count=parsed.page_count,
            char_count=analysis.char_count,
            word_count=analysis.word_count,
            est_read_minutes=analysis.est_read_minutes,
            chunks_indexed=_extract_chunk_count(result),
            acl_groups=groups_list,
            acl_users=users_list,
            top_keywords=list(analysis.top_keywords),
            suggested_queries=list(analysis.suggested_queries),
            excerpt=analysis.excerpt,
            ingest_ms=elapsed_ms,
            source_url=final_url,
            searchable=True,
        )

    @router.get("/documents", response_model=list[DocumentSummary])
    async def list_docs(principal: Any = Depends(get_principal)) -> list[DocumentSummary]:
        """List documents strictly within the caller's verified JWT tenant."""
        if list_tenant_documents is None:
            raise HTTPException(status_code=501, detail="Document listing adapter not configured.")

        tenant_id = str(principal.tenant_id)
        is_admin = _is_admin(principal)
        raw_docs = await asyncio.to_thread(list_tenant_documents, tenant_id)

        out: list[DocumentSummary] = []
        for item in raw_docs:
            if str(item.get("tenant_id", tenant_id)) != tenant_id:
                continue
            doc_groups = [str(g) for g in item.get("acl_groups", [])]
            doc_users = [str(u) for u in item.get("acl_users", [])]
            readable = _can_read(principal, set(doc_users), set(doc_groups))
            if not is_admin and not readable:
                continue
            out.append(
                DocumentSummary(
                    doc_id=str(item["doc_id"]),
                    tenant_id=tenant_id,
                    acl_groups=doc_groups,
                    acl_users=doc_users,
                    chunk_count=int(item.get("chunk_count", 0)),
                    can_read=readable,
                    source_filename=item.get("source_filename"),
                )
            )
        return out

    return router
