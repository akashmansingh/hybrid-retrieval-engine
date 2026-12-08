"""FastAPI router exposing Live Web Search, SSE Streaming, Connector Syncs, and Memory Search.

Preserves all AGENTS.md invariants:
- Identity (`tenant_id`, `user_id`, `groups`, `roles`) comes ONLY from the verified JWT.
- Connector syncs require the `admin` role and scope all ingested records to `principal.tenant_id`.
- Memory search and clearing are strictly scoped to `(principal.tenant_id, principal.user_id)`.
- Every action writes a metadata-only event to `TenantAuditLogger` (never query/doc text).
"""

from __future__ import annotations

from typing import Any, Callable, Protocol, Sequence

from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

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


def _is_admin(principal: Any) -> bool:
    roles = getattr(principal, "roles", ()) or ()
    return "admin" in {str(r).lower() for r in roles}


def create_platform_router(
    *,
    get_principal: Callable[..., Any],
    search_pipeline: Callable[..., dict[str, Any]],
    fallback_answerer: Callable[[str, Sequence[dict[str, Any]]], str],
    connector_runner: ConnectorSyncRunnerLike | None = None,
    memory_store: ConversationMemoryLike | None = None,
    audit_logger: TenantAuditLogger | None = None,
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
        result = search_pipeline(
            principal,
            query=req.query,
            mode=req.mode,
            k=req.k,
            include_web=req.include_web,
            web_k=req.web_k,
        )
        _audit(principal, action="search", outcome="ok", mode=req.mode, include_web=req.include_web, k=req.k)
        return result

    @router.post("/answer/stream")
    async def answer_stream(
        req: StreamAnswerRequest,
        principal: Any = Depends(get_principal),
    ) -> StreamingResponse:
        """Stream grounded RAG answers token-by-token over Server-Sent Events (SSE)."""
        search_result = search_pipeline(
            principal,
            query=req.query,
            mode=req.mode,
            k=req.k,
            include_web=req.include_web,
        )
        chunks = list(search_result.get("results") or search_result.get("chunks") or [])
        _audit(
            principal,
            action="answer_stream",
            outcome="ok",
            mode=req.mode,
            include_web=req.include_web,
            chunk_count=len(chunks),
        )
        return StreamingResponse(
            stream_answer_sse(query=req.query, chunks=chunks, fallback_answer_fn=fallback_answerer),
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

        sync_cfg = {**req.config, "acl_groups": req.acl_groups, "acl_users": req.acl_users}
        summary = connector_runner.sync(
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
        return {"tenant_id": str(principal.tenant_id), "connector": req.connector_name, **summary}

    @router.post("/memory/search")
    async def search_memory(
        req: MemorySearchRequest,
        principal: Any = Depends(get_principal),
    ) -> dict[str, Any]:
        """Search conversation memory strictly scoped to `(principal.tenant_id, principal.user_id)`."""
        if memory_store is None:
            raise HTTPException(status_code=501, detail="ConversationMemory is not configured.")
        hits = list(
            memory_store.search_memory(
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
        confirm: bool = Query(default=True),
    ) -> dict[str, Any]:
        """Clear the caller's conversation memory inside their verified JWT tenant."""
        if not confirm:
            raise HTTPException(status_code=400, detail="Set confirm=true to clear memory.")
        if memory_store is None:
            raise HTTPException(status_code=501, detail="ConversationMemory is not configured.")
        removed = int(
            memory_store.clear_memory(
                tenant_id=str(principal.tenant_id),
                user_id=str(principal.user_id),
            )
        )
        _audit(principal, action="memory_clear", outcome="ok", removed_count=removed)
        return {"cleared": removed}

    return router
