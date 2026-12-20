"""HTTP API. Identity comes only from the verified JWT; request bodies cannot carry tenant, user or groups.

Run:  uvicorn api.main:create_app --factory --port 8000

Do not add `from __future__ import annotations` here: FastAPI must resolve the `User` and `Admin`
dependency aliases defined inside create_app, and string annotations hide them (auth silently stops working).
"""

from collections import Counter
from contextlib import asynccontextmanager
import os
import threading
from pathlib import Path
from typing import Annotated, Any, AsyncIterator, Literal

import numpy as np

from fastapi import Depends, FastAPI, Header, HTTPException, Path as FastApiPath, Request
from pydantic import BaseModel, ConfigDict, Field

from api.platform_router import create_platform_router
from api.prod_middleware import RequestSizeLimitMiddleware
from api.upload_router import create_upload_router
from core.config import Settings
from core.reliability import RetrievalError
from retrieval.coordinator import SyncError
from retrieval.pipeline import Pipeline, build_pipeline
from retrieval.store import QuotaExceeded
from security.audit import TenantAuditLogger
from security.auth import Identity
from security.oidc import (
    OIDCConfig,
    OIDCVerifier,
    create_oidc_auth_router,
    extract_token_from_headers,
    trusted_origin_from_redirect_uri,
    validate_cookie_csrf,
)

DEFAULT_MAX_BODY_BYTES = 10 * 1024 * 1024

Name = Annotated[str, Field(min_length=1, max_length=256)]


class _Strict(BaseModel):
    """Unknown fields are rejected, so a body can never smuggle in tenant_id, user_id or groups."""

    model_config = ConfigDict(extra="forbid")


class IngestRequest(_Strict):
    doc_id: Name
    text: str = Field(min_length=1, max_length=2_000_000)
    acl_users: list[Name] = Field(default_factory=list, max_length=1000)
    acl_groups: list[Name] = Field(default_factory=list, max_length=1000)


class AclRequest(_Strict):
    acl_users: list[Name] = Field(default_factory=list, max_length=1000)
    acl_groups: list[Name] = Field(default_factory=list, max_length=1000)


class SearchRequest(_Strict):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=10, ge=1, le=1000)
    mode: Literal["vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"] = "hybrid"
    session_id: Name | None = None


class AnswerRequest(_Strict):
    query: str = Field(min_length=1, max_length=2000)
    session_id: Name | None = None
    mode: Literal["vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"] | None = None
    k: int | None = Field(default=None, ge=1, le=1000)


class IngestResponse(BaseModel):
    doc_id: str
    chunks: int


class SearchItem(BaseModel):
    doc_id: str
    chunk_id: str
    score: float
    text: str


class SearchResponse(BaseModel):
    results: list[SearchItem]
    trace: dict[str, Any]


class Citation(BaseModel):
    doc_id: str
    chunk_id: str


class AnswerResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace: dict[str, Any]


def create_app(
    settings: Settings | None = None,
    pipeline: Pipeline | None = None,
    enable_docs: bool | None = None,
    max_body_bytes: int | None = None,
    oidc_verifier: OIDCVerifier | None = None,
    enable_body_limit: bool = True,
) -> FastAPI:
    """Interactive docs are off unless enable_docs is true or HRE_ENABLE_DOCS=1: they are served
    without authentication and describe every endpoint."""
    settings = settings or Settings.from_env()
    pipeline = pipeline or build_pipeline(settings)
    audit_dir = os.environ.get("HRE_AUDIT_DIR", "").strip()
    tenant_audit_logger = TenantAuditLogger(root_dir=Path(audit_dir) if audit_dir else None)
    pipeline.audit_logger = tenant_audit_logger

    def audit(identity: Identity, action: str, **fields: Any) -> None:
        """Route every audit event strictly to the tenant's isolated sink (never shared loggers)."""
        outcome = "error" if action.endswith("_failed") else ("denied" if action.endswith("_refused") else "ok")
        resource_id = str(fields.pop("doc_id")) if "doc_id" in fields and fields["doc_id"] is not None else None
        tenant_audit_logger.log(
            tenant_id=identity.tenant_id,
            user_id=identity.user_id,
            action=action,
            outcome=outcome,
            resource_id=resource_id,
            metadata=fields or None,
        )

    if max_body_bytes is None:
        max_body_bytes = int(os.environ.get("HRE_MAX_REQUEST_BYTES", str(DEFAULT_MAX_BODY_BYTES)))
    verifier = oidc_verifier or OIDCVerifier(
        OIDCConfig.from_env(),
        hs256_secret=settings.jwt_secret,
        hs256_alg=settings.jwt_alg,
    )
    if enable_docs is None:
        enable_docs = os.environ.get("HRE_ENABLE_DOCS") == "1"
    docs = {} if enable_docs else {"docs_url": None, "redoc_url": None, "openapi_url": None}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            pipeline.close()

    app = FastAPI(title="Hybrid Retrieval Engine", version="0.1.0", lifespan=lifespan, **docs)
    app.state.audit_logger = tenant_audit_logger
    if enable_body_limit:
        app.add_middleware(RequestSizeLimitMiddleware, max_bytes=max_body_bytes)

    verifier_cfg = getattr(verifier, "config", None)
    trusted_origins = trusted_origin_from_redirect_uri(verifier_cfg.redirect_uri if verifier_cfg else None)

    def current_identity(
        request: Request,
        authorization: Annotated[str | None, Header()] = None,
    ) -> Identity:
        unauthorized = HTTPException(401, "invalid or missing token", headers={"WWW-Authenticate": "Bearer"})
        raw_headers = request.scope.get("headers", ())
        token, source = extract_token_from_headers(raw_headers)
        if not token:
            raise unauthorized
        if source == "cookie" and not validate_cookie_csrf(
            request.method,
            raw_headers,
            scheme=request.url.scheme,
            trusted_origins=trusted_origins,
        ):
            raise HTTPException(403, "cross-origin request blocked")
        try:
            return verifier.verify(token).to_identity()
        except Exception:
            raise unauthorized from None

    def admin_identity(identity: Annotated[Identity, Depends(current_identity)]) -> Identity:
        if not identity.is_admin:
            raise HTTPException(403, "admin role required")
        return identity

    User = Annotated[Identity, Depends(current_identity)]
    Admin = Annotated[Identity, Depends(admin_identity)]

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    source_filenames: dict[tuple[str, str], str] = {}
    source_filenames_lock = threading.Lock()

    @app.post("/ingest", response_model=IngestResponse)
    def ingest(body: IngestRequest, identity: Admin) -> IngestResponse:
        try:
            chunks = pipeline.store.upsert(identity.tenant_id, body.doc_id, body.text, body.acl_users, body.acl_groups)
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from None
        except QuotaExceeded:
            audit(identity, "ingest_refused", doc_id=body.doc_id, reason="quota")
            raise HTTPException(413, "tenant storage quota exceeded") from None
        except SyncError:
            audit(identity, "ingest_failed", doc_id=body.doc_id, reason="sync_failed")
            raise HTTPException(503, "storage sync temporarily unavailable") from None
        with source_filenames_lock:
            source_filenames.pop((identity.tenant_id, body.doc_id), None)
        audit(identity, "ingest", doc_id=body.doc_id, chunks=chunks)
        return IngestResponse(doc_id=body.doc_id, chunks=chunks)

    @app.put("/docs/{doc_id}/acl")
    def set_acl(doc_id: Annotated[str, FastApiPath(min_length=1, max_length=256)], body: AclRequest, identity: Admin) -> dict[str, str]:
        try:
            updated = pipeline.store.set_acl(identity.tenant_id, doc_id, body.acl_users, body.acl_groups)
        except SyncError:
            audit(identity, "set_acl_failed", doc_id=doc_id, reason="sync_failed")
            raise HTTPException(503, "storage sync temporarily unavailable") from None
        if not updated:
            raise HTTPException(404, "document not found")
        audit(identity, "set_acl", doc_id=doc_id)
        return {"doc_id": doc_id, "status": "updated"}

    @app.delete("/docs/{doc_id}")
    def delete_doc(doc_id: Annotated[str, FastApiPath(min_length=1, max_length=256)], identity: Admin) -> dict[str, Any]:
        try:
            removed = pipeline.store.delete(identity.tenant_id, doc_id)
        except SyncError:
            audit(identity, "delete_failed", doc_id=doc_id, reason="sync_failed")
            raise HTTPException(503, "storage sync temporarily unavailable") from None
        with source_filenames_lock:
            source_filenames.pop((identity.tenant_id, doc_id), None)
        audit(identity, "delete", doc_id=doc_id, removed=removed)
        return {"doc_id": doc_id, "removed": removed}

    def ingest_uploaded(
        principal: Identity,
        *,
        doc_id: str,
        text: str,
        acl_groups: list[str],
        acl_users: list[str],
        metadata: dict[str, Any] | None = None,
    ) -> int:
        chunks = pipeline.store.upsert(
            principal.tenant_id,
            doc_id,
            text,
            acl_users=acl_users,
            acl_groups=acl_groups,
        )
        with source_filenames_lock:
            if metadata and metadata.get("source_filename"):
                source_filenames[(principal.tenant_id, doc_id)] = str(metadata["source_filename"])
            else:
                source_filenames.pop((principal.tenant_id, doc_id), None)
        action = "ingest_url" if (metadata and metadata.get("source_url")) else "ingest_file"
        audit(principal, action, doc_id=doc_id, chunks=chunks)
        return chunks

    def list_tenant_docs(tenant_id: str) -> list[dict[str, Any]]:
        docs = pipeline.store.list_documents(tenant_id)
        with source_filenames_lock:
            for d in docs:
                fname = source_filenames.get((tenant_id, str(d["doc_id"])))
                if fname:
                    d["source_filename"] = fname
        return docs

    app.include_router(
        create_upload_router(
            get_principal=current_identity,
            ingest_document=ingest_uploaded,
            list_tenant_documents=list_tenant_docs,
        )
    )
    def _platform_search(
        principal: Identity,
        *,
        query: str,
        mode: str = "hybrid",
        k: int = 10,
        include_web: bool = False,
        web_k: int = 3,
    ) -> dict[str, Any]:
        if k < 1 or web_k < 1:
            raise ValueError("k and web_k must be >= 1")
        res = pipeline.search(principal, query, mode=mode, k=k, include_web=include_web, web_k=web_k)
        return {
            "results": [
                {"doc_id": h.chunk.doc_id, "chunk_id": h.chunk.chunk_id, "score": h.score, "text": h.chunk.text}
                for h in res.hits[:k]
            ],
            "web_results": [
                {"url": w.url, "title": w.title, "text": w.text, "score": w.score, "source_type": w.source_type}
                for w in res.web_hits[:web_k]
            ],
            "trace": res.trace,
        }

    def _chunks_to_hits(tenant_id: str, chunks: Any) -> list[Any]:
        from retrieval.models import Chunk, Hit

        return [
            Hit(
                Chunk(
                    tenant_id=tenant_id,
                    doc_id=str(c.get("doc_id", "")),
                    chunk_id=str(c.get("chunk_id", "")),
                    text=str(c.get("text", "")),
                    acl_users=frozenset(),
                    acl_groups=frozenset(),
                    vector=np.empty(0, dtype=np.float32),
                    tf=Counter(),
                    length=0,
                    terms=frozenset(),
                ),
                float(c.get("score", 0.0)),
            )
            for c in chunks
            if isinstance(c, dict)
        ]

    def _live_recheck(principal: Identity, chunks: Any) -> list[dict[str, Any]]:
        kept: list[dict[str, Any]] = []
        for c in chunks:
            if not isinstance(c, dict):
                continue
            if c.get("source_type") == "web":
                kept.append(c)
                continue
            hit = _chunks_to_hits(principal.tenant_id, [c])[0]
            if pipeline.store.readable_now(principal, hit.chunk):
                kept.append(c)
        return kept

    def _fallback_answerer(query: str, chunks: Any) -> str:
        return pipeline.fallback_answerer.answer(query, _chunks_to_hits("", chunks)).text

    def _llm_answerer(query: str, chunks: Any) -> str:
        return pipeline.answerer.answer(query, _chunks_to_hits("", chunks)).text

    from retrieval.answer import LLMAnswerer
    from retrieval.llm import GeminiClient

    stream_provider = "extractive"
    stream_model: str | None = None
    if isinstance(pipeline.answerer, LLMAnswerer):
        llm_client = getattr(pipeline.answerer, "_client", None)
        if isinstance(llm_client, GeminiClient):
            stream_provider = "gemini"
            stream_model = llm_client._model
        else:
            stream_provider = "llm_fn"

    from core.memory import PlatformMemoryAdapter

    app.include_router(create_oidc_auth_router(verifier))
    app.include_router(
        create_platform_router(
            get_principal=current_identity,
            search_pipeline=_platform_search,
            fallback_answerer=_fallback_answerer,
            memory_store=PlatformMemoryAdapter(pipeline.memory),
            audit_logger=tenant_audit_logger,
            live_recheck=_live_recheck,
            llm_answer_fn=_llm_answerer if isinstance(pipeline.answerer, LLMAnswerer) else None,
            stream_provider=stream_provider,
            stream_model=stream_model,
        )
    )

    @app.post("/search", response_model=SearchResponse)
    def search(body: SearchRequest, identity: User) -> SearchResponse:
        try:
            result = pipeline.search(identity, body.query, body.mode, body.k, body.session_id)
        except RetrievalError:
            audit(identity, "search_failed", mode=body.mode)
            raise HTTPException(503, "retrieval temporarily unavailable") from None
        audit(identity, "search", mode=body.mode, k=body.k, query_chars=len(body.query), results=len(result.hits))
        items = [SearchItem(doc_id=h.chunk.doc_id, chunk_id=h.chunk.chunk_id, score=h.score, text=h.chunk.text) for h in result.hits]
        return SearchResponse(results=items, trace=result.trace)

    @app.post("/answer", response_model=AnswerResponse)
    def answer(body: AnswerRequest, identity: User) -> AnswerResponse:
        try:
            result = pipeline.answer(identity, body.query, body.session_id, mode=body.mode, k=body.k)
        except RetrievalError:
            audit(identity, "answer_failed")
            raise HTTPException(503, "retrieval temporarily unavailable") from None
        audit(identity, "answer", query_chars=len(body.query), citations=len(result.answer.citations))
        return AnswerResponse(
            answer=result.answer.text,
            citations=[Citation(doc_id=d, chunk_id=c) for d, c in result.answer.citations],
            trace=result.trace,
        )

    return app
