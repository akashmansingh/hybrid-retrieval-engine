"""FastAPI router exposing Live Web Search, SSE Streaming, Connector Syncs, and Memory Search.

Preserves all AGENTS.md invariants:
- Identity (`tenant_id`, `user_id`, `groups`, `roles`) comes ONLY from the verified JWT.
- Connector syncs require the `admin` role and scope all ingested records to `principal.tenant_id`.
- Memory search and clearing are strictly scoped to `(principal.tenant_id, principal.user_id)`.
- Every action writes a metadata-only event to `TenantAuditLogger` (never query/doc text).
"""

from __future__ import annotations

import asyncio
import math
from typing import Any, Callable, Protocol, Sequence

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from core.reliability import RetrievalError
from retrieval.streaming_answer import stream_answer_sse
from security.audit import TenantAuditLogger


class ConnectorSyncRunnerLike(Protocol):
    def sync(self, *, tenant_id: str, connector_name: str, config: dict[str, Any]) -> dict[str, Any]: ...


class ConversationMemoryLike(Protocol):
    def search_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str,
        k: int = 5,
    ) -> Sequence[dict[str, Any]]: ...

    def clear_memory(self, *, tenant_id: str, user_id: str) -> int: ...


class WebAugmentedSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="hybrid", pattern="^(vector|hybrid|hybrid_rerank|hybrid_rerank_rewrite)$")
    k: int = Field(default=5, ge=1, le=20)
    include_web: bool = False
    web_k: int = Field(default=3, ge=1, le=10)


class StreamAnswerRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=2000)
    mode: str = Field(default="hybrid", pattern="^(vector|hybrid|hybrid_rerank|hybrid_rerank_rewrite)$")
    k: int = Field(default=5, ge=1, le=20)
    include_web: bool = False
    web_k: int = Field(default=3, ge=1, le=10)


class ConnectorSyncRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    connector_name: str = Field(min_length=1, max_length=64)
    acl_groups: list[str] = Field(default_factory=list)
    acl_users: list[str] = Field(default_factory=list)
    config: dict[str, Any] = Field(default_factory=dict)


class MemorySearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=1, max_length=1000)
    k: int = Field(default=5, ge=1, le=20)


_IDENTITY_CONFIG_KEYS = frozenset({"tenant_id", "user_id", "roles", "groups", "sub", "acl_groups", "acl_users"})


def _is_admin(principal: Any) -> bool:
    roles = getattr(principal, "roles", ()) or ()
    return isinstance(roles, (frozenset, set, list, tuple)) and "admin" in roles


def _safe_float(value: Any) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return 0.0
    out = float(value)
    return out if math.isfinite(out) else 0.0


def create_platform_router(
    *,
    get_principal: Callable[..., Any],
    search_pipeline: Callable[..., dict[str, Any]],
    fallback_answerer: Callable[[str, Sequence[dict[str, Any]]], str],
    connector_runner: ConnectorSyncRunnerLike | None = None,
    memory_store: ConversationMemoryLike | None = None,
    audit_logger: TenantAuditLogger | None = None,
    live_recheck: Callable[[Any, Sequence[dict[str, Any]]], list[dict[str, Any]]] | None = None,
    llm_answer_fn: Callable[[str, Sequence[dict[str, Any]]], str] | None = None,
    stream_provider: str | None = None,
    stream_model: str | None = None,
) -> APIRouter:
    """Mount `/search/web`, `/answer/stream`, `/connectors/sync`, `/memory/search`, and `DELETE /memory`."""
    router = APIRouter(tags=["platform"])

    def _audit(principal: Any, action: str, outcome: str, resource_id: str | None = None, **meta: Any) -> None:
        if audit_logger is not None:
            audit_logger.log(
                tenant_id=str(principal.tenant_id),
                user_id=str(principal.user_id),
                action=action,
                outcome=outcome,
                resource_id=resource_id,
                metadata=meta,
            )

    @router.post("/search/web")
    async def search_with_web(
        req: WebAugmentedSearchRequest,
        principal: Any = Depends(get_principal),
    ) -> dict[str, Any]:
        """Run tenant-isolated hybrid retrieval with optional Live Web Search (`include_web=True`)."""
        try:
            result = await asyncio.to_thread(
                search_pipeline,
                principal,
                query=req.query,
                mode=req.mode,
                k=req.k,
                include_web=req.include_web,
                web_k=req.web_k,
            )
        except RetrievalError:
            _audit(principal, action="search", outcome="error", mode=req.mode, include_web=req.include_web, k=req.k)
            raise HTTPException(status_code=503, detail="retrieval temporarily unavailable") from None
        _audit(principal, action="search", outcome="ok", mode=req.mode, include_web=req.include_web, k=req.k)
        return result

    @router.post("/answer/stream")
    async def answer_stream(
        req: StreamAnswerRequest,
        principal: Any = Depends(get_principal),
    ) -> StreamingResponse:
        """Stream grounded RAG answers token-by-token over Server-Sent Events (SSE)."""
        try:
            search_result = await asyncio.to_thread(
                search_pipeline,
                principal,
                query=req.query,
                mode=req.mode,
                k=req.k,
                include_web=req.include_web,
                web_k=req.web_k,
            )
        except RetrievalError:
            _audit(
                principal,
                action="answer_stream",
                outcome="error",
                mode=req.mode,
                include_web=req.include_web,
            )
            raise HTTPException(status_code=503, detail="retrieval temporarily unavailable") from None
        raw_chunks = list(search_result.get("results") or search_result.get("chunks") or [])
        chunks = [
            {**ch, "source_type": "document"}
            for ch in raw_chunks
            if isinstance(ch, dict)
        ]
        if req.include_web:
            for idx, web_hit in enumerate(search_result.get("web_results") or []):
                if isinstance(web_hit, dict) and web_hit.get("text"):
                    chunks.append(
                        {
                            "doc_id": f"web:{idx}",
                            "chunk_id": f"web#{idx}",
                            "text": str(web_hit.get("text", "")),
                            "score": _safe_float(web_hit.get("score", 0.0)),
                            "source_type": "web",
                        }
                    )
        _audit(
            principal,
            action="answer_stream",
            outcome="ok",
            mode=req.mode,
            include_web=req.include_web,
            chunk_count=len(chunks),
        )
        recheck_fn = (lambda cs: live_recheck(principal, cs)) if live_recheck is not None else None
        return StreamingResponse(
            stream_answer_sse(
                query=req.query,
                chunks=chunks,
                fallback_answer_fn=fallback_answerer,
                live_recheck=recheck_fn,
                llm_answer_fn=llm_answer_fn,
                stream_provider=stream_provider,
                model=stream_model,
            ),
            media_type="text/event-stream",
            headers={
                "Cache-Control": "no-cache",
                "Connection": "keep-alive",
                "X-Accel-Buffering": "no",
            },
        )

    @router.post("/connectors/sync")
    async def sync_connector(
        req: ConnectorSyncRequest,
        principal: Any = Depends(get_principal),
    ) -> dict[str, Any]:
        """Trigger a database or REST connector sync strictly into `principal.tenant_id`."""
        if not _is_admin(principal):
            _audit(principal, action="connector_sync", outcome="denied", resource_id=req.connector_name)
            raise HTTPException(status_code=403, detail="Admin role required to sync connectors.")
        if connector_runner is None:
            raise HTTPException(status_code=501, detail="ConnectorSyncRunner is not configured.")

        safe_cfg = {k: v for k, v in req.config.items() if k not in _IDENTITY_CONFIG_KEYS}
        sync_cfg = {**safe_cfg, "acl_groups": req.acl_groups, "acl_users": req.acl_users}
        summary = await asyncio.to_thread(
            connector_runner.sync,
            tenant_id=str(principal.tenant_id),
            connector_name=req.connector_name,
            config=sync_cfg,
        )
        _audit(
            principal,
            action="connector_sync",
            outcome="ok",
            resource_id=req.connector_name,
            synced_docs=int(summary.get("docs_synced", 0)),
        )
        return {**summary, "tenant_id": str(principal.tenant_id), "connector": req.connector_name}

    @router.post("/memory/search")
    async def search_memory(
        req: MemorySearchRequest,
        principal: Any = Depends(get_principal),
    ) -> dict[str, Any]:
        """Search conversation memory strictly scoped to `(principal.tenant_id, principal.user_id)`."""
        if memory_store is None:
            raise HTTPException(status_code=501, detail="ConversationMemory is not configured.")
        hits = list(
            await asyncio.to_thread(
                memory_store.search_memory,
                tenant_id=str(principal.tenant_id),
                user_id=str(principal.user_id),
                query=req.query,
                k=req.k,
            )
        )
        _audit(principal, action="memory_search", outcome="ok", hit_count=len(hits))
        return {"results": hits, "count": len(hits)}

    @router.delete("/memory")
    async def clear_memory(
        principal: Any = Depends(get_principal),
        confirm: bool = Query(default=False),
    ) -> dict[str, Any]:
        """Clear the caller's conversation memory inside their verified JWT tenant."""
        if not confirm:
            raise HTTPException(status_code=400, detail="Set confirm=true to clear memory.")
        if memory_store is None:
            raise HTTPException(status_code=501, detail="ConversationMemory is not configured.")
        removed = int(
            await asyncio.to_thread(
                memory_store.clear_memory,
                tenant_id=str(principal.tenant_id),
                user_id=str(principal.user_id),
            )
        )
        _audit(principal, action="memory_clear", outcome="ok", removed_count=removed)
        return {"cleared": removed}

    return router
