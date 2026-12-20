"""The retrieval pipeline: rewrite, pre-filter, parallel dense and BM25, fusion, rerank, context selection.

Each mode adds exactly one component to the one before it, so the modes are the ablation steps:

    vector                 dense only                                  (A0)
    hybrid                 + BM25 and reciprocal rank fusion           (A1)
    hybrid_rerank          + cross-encoder reranking                   (A2)
    hybrid_rerank_rewrite  + query rewriting                           (A3)

Reliability rules: a failed or slow reranker, rewriter or one retriever degrades the result and is recorded
in the trace. If no retriever works at all the request fails (RetrievalError) rather than guessing.
Empty results are a normal answer, not an error. Nothing here ever falls back to unfiltered data.
"""

from __future__ import annotations

import json
import logging
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from functools import partial
from typing import Any

from core.cache import TTLCache
from core.config import Settings
from core.memory import ConversationMemory
from core.reliability import Outcome, RetrievalError, Trace, call_with_timeout, run_parallel
from core.resilience import SecurityFailClosedError
from retrieval.answer import Answer, Answerer, ExtractiveAnswerer, LLMAnswerer, answer_query
from retrieval.bm25 import bm25_search
from retrieval.context import select_context
from retrieval.coordinator import IndexCoordinator
from retrieval.dense import dense_search
from retrieval.embed import make_embedder
from retrieval.llm import AnthropicClient, DEFAULT_GEMINI_MODEL, GeminiClient, LLMClient, LLMRewriter
from retrieval.models import Chunk, Hit
from retrieval.opensearch_adapter import OpenSearchAdapter
from retrieval.qdrant_adapter import QdrantAdapter
from retrieval.rerank import Reranker, make_reranker, rerank
from retrieval.rewrite import Rewriter, RuleBasedRewriter
from retrieval.rrf import rrf_fuse
from retrieval.store import ChunkStore
from retrieval.text import content_tokens
from retrieval.web import WebHit, WebSearchProvider, make_web_provider
from security.audit import TenantAuditLogger
from security.auth import Identity

MODES = ("vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite")
ANSWER_MODE = "hybrid_rerank_rewrite"
ACL_NOTE = "acl recheck adjusted results"
MAX_VARIANT_CHARS = 300
HISTORY_WINDOW = 5

Scored = list[tuple[Chunk, float]]


@dataclass
class SearchResult:
    hits: list[Hit]
    trace: dict[str, Any]
    web_hits: list[WebHit] = field(default_factory=list)


@dataclass
class AnswerResult:
    answer: Answer
    hits: list[Hit]
    trace: dict[str, Any]


def _valid_variants(query: str, variants: object) -> list[str] | None:
    """Accept a rewriter's output only if it is a short list of non-empty strings. The original stays first."""
    if not isinstance(variants, list) or not variants:
        return None
    if not all(isinstance(v, str) and 0 < len(v.strip()) <= MAX_VARIANT_CHARS for v in variants):
        return None
    out = [query]
    for v in variants:
        v = v.strip()
        if v not in out:
            out.append(v)
    return out[:3]


class Pipeline:
    def __init__(
        self,
        settings: Settings,
        store: ChunkStore | IndexCoordinator,
        reranker: Reranker,
        rewriter: Rewriter,
        fallback_rewriter: Rewriter,
        answerer: Answerer,
        fallback_answerer: Answerer,
        memory: ConversationMemory,
        search_cache: TTLCache,
        rewrite_cache: TTLCache,
        web_provider: WebSearchProvider | None = None,
        audit_logger: TenantAuditLogger | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.reranker = reranker
        self.rewriter = rewriter
        self.fallback_rewriter = fallback_rewriter
        self.answerer = answerer
        self.fallback_answerer = fallback_answerer
        self.memory = memory
        self.search_cache = search_cache
        self.rewrite_cache = rewrite_cache
        self.web_provider = web_provider
        self.audit_logger = audit_logger or TenantAuditLogger()

    # --- public API ----------------------------------------------------------------------------

    def search(
        self,
        identity: Identity,
        query: str,
        mode: str = "hybrid",
        k: int = 10,
        session_id: str | None = None,
        include_web: bool = False,
        web_k: int | None = None,
    ) -> SearchResult:
        if mode not in MODES:
            raise ValueError(f"unknown mode: {mode}")
        if k < 1:
            raise ValueError("k must be at least 1")
        if web_k is not None and web_k < 1:
            raise ValueError("web_k must be at least 1")

        trace = Trace()
        history = self.memory.recent_queries(identity.tenant_id, identity.user_id, session_id) if session_id else []
        variants = self._rewrite(identity, query, history, trace) if mode == "hybrid_rerank_rewrite" else [query]

        hits = self._retrieve_cached(identity, query, variants, mode, k, trace)
        web_limit = web_k if web_k is not None else k
        web_hits = self._search_web(query, web_limit, trace) if include_web and self.web_provider is not None else []

        if not hits and not web_hits:
            trace.note("no_results")
        if session_id:
            self.memory.add(identity.tenant_id, identity.user_id, session_id, query)
        return SearchResult(hits, trace.to_dict(), web_hits=web_hits)

    def _search_web(self, query: str, k: int, trace: Trace) -> list[WebHit]:
        assert self.web_provider is not None
        started = time.perf_counter()
        try:
            web_hits = call_with_timeout(
                lambda: self.web_provider.search(query, k),  # type: ignore[union-attr]
                self.settings.web_search_timeout_s,
                external=True,
            )
        except SecurityFailClosedError:
            raise
        except Exception as exc:  # noqa: BLE001 - web retrieval failure degrades, never fails tenant search
            trace.degraded = True
            trace.add("web", 0, started, "failed")
            trace.note(f"web search failed ({type(exc).__name__})")
            return []
        trace.add("web", len(web_hits), started)
        return list(web_hits)

    def answer(
        self,
        identity: Identity,
        query: str,
        session_id: str | None = None,
        mode: str | None = None,
        k: int | None = None,
    ) -> AnswerResult:
        chosen_mode = mode if mode is not None else ANSWER_MODE
        chosen_k = k if k is not None else self.settings.answer_k
        result = self.search(identity, query, mode=chosen_mode, k=chosen_k, session_id=session_id)
        trace = result.trace

        # Defense in depth: re-check LIVE access immediately before any text reaches the answerer, so a
        # revocation or deletion that happened after retrieval is honoured.
        hits = [h for h in result.hits if self.store.readable_now(identity, h.chunk)]
        if len(hits) != len(result.hits):
            trace["degraded"] = True
            trace["notes"].append(ACL_NOTE)
            self._log_recheck(identity, len(result.hits) - len(hits), "before_answer")

        started = time.perf_counter()
        llm_timeout = max(self.settings.stage_timeout_s, 25.0) if isinstance(self.answerer, LLMAnswerer) else self.settings.stage_timeout_s
        answer = answer_query(self.answerer, self.fallback_answerer, query, hits, llm_timeout)
        status = "degraded" if answer.fallback_used else "ok"
        trace["stages"].append(
            {"name": "generate", "count": len(answer.citations), "ms": round((time.perf_counter() - started) * 1000, 2), "status": status}
        )
        if answer.fallback_used:
            trace["degraded"] = True
            trace["notes"].append("answer model failed; used extractive fallback")
        return AnswerResult(answer, hits, trace)

    # --- rewriting -----------------------------------------------------------------------------

    def _rewrite(self, identity: Identity, query: str, history: Sequence[str], trace: Trace) -> list[str]:
        started = time.perf_counter()
        if isinstance(self.rewriter, LLMRewriter):
            client = getattr(self.rewriter, "_client", None)
            client_name = type(client).__name__ if client is not None else "unknown"
            client_model = str(getattr(client, "_model", self.settings.llm_model))
            rewriter_id = f"{type(self.rewriter).__name__}:{client_name}:{client_model}"
        else:
            rewriter_id = type(self.rewriter).__name__
        key = (identity.scope, query, tuple(history[-HISTORY_WINDOW:]), rewriter_id)
        cached = self.rewrite_cache.get(key)
        if cached is not None:
            trace.add("rewrite", len(cached), started)
            return list(cached)

        status = "ok"
        variants = self._try_rewriter(self.rewriter, query, history)
        if variants is None:
            status = "degraded"
            trace.note("rewriter failed; used rule-based fallback")
            variants = self._try_rewriter(self.fallback_rewriter, query, history)
            if variants is None:
                trace.note("fallback rewriter failed; searching with the original query only")
                variants = [query]
        trace.add("rewrite", len(variants), started, status)
        if status == "ok":
            self.rewrite_cache.put(key, tuple(variants))  # degraded rewrites are not cached, so they retry
        return variants

    def _try_rewriter(self, rewriter: Rewriter, query: str, history: Sequence[str]) -> list[str] | None:
        try:
            raw = call_with_timeout(
                lambda: rewriter.rewrite(query, history),
                self.settings.stage_timeout_s,
                external=isinstance(rewriter, LLMRewriter),
            )
        except SecurityFailClosedError:
            raise
        except Exception:  # noqa: BLE001 - any rewriter failure degrades, never fails the request
            return None
        return _valid_variants(query, raw)

    # --- retrieval -----------------------------------------------------------------------------

    def _retrieve_cached(
        self, identity: Identity, query: str, variants: list[str], mode: str, k: int, trace: Trace
    ) -> list[Hit]:
        version = self.store.version(identity.tenant_id)  # read before the snapshot: a racing write only causes a miss
        key = (identity.scope, version, mode, k, tuple(variants), self._fingerprint())
        cached = self.search_cache.get(key)
        if cached is not None:
            hits, stages, notes = cached
            safe = [h for h in hits if self.store.readable_now(identity, h.chunk)]
            if len(safe) == len(hits):
                trace.stages.extend(dict(s) for s in stages)
                trace.notes.extend(notes)
                trace.note("cache_hit")
                return list(safe)
            # A cached entry that fails the ACL check is never served; fall through and recompute.

        stages_before, notes_before = len(trace.stages), len(trace.notes)
        hits = self._retrieve(identity, query, variants, mode, k, trace)
        if not trace.degraded:
            self.search_cache.put(key, (list(hits), [dict(s) for s in trace.stages[stages_before:]], list(trace.notes[notes_before:])))
        return hits

    def _retrieve(
        self, identity: Identity, query: str, variants: list[str], mode: str, k: int, trace: Trace
    ) -> list[Hit]:
        if isinstance(self.store, IndexCoordinator):
            scored = self._dense_and_bm25_backend(identity, variants, mode, trace)
        else:
            visible = self.store.visible(identity)  # the pre-filter: both retrievers only ever see readable chunks
            scored = self._dense_and_bm25(variants, mode, visible, trace)
        scored = self._acl_recheck(identity, scored, trace, "after_fusion")

        if mode in ("hybrid_rerank", "hybrid_rerank_rewrite"):
            scored = self._rerank(query, scored, trace)
            scored = self._acl_recheck(identity, scored, trace, "after_rerank")  # rerank can take seconds

        return [Hit(c, s) for c, s in select_context(scored, k)]

    def _dense_and_bm25_backend(
        self, identity: Identity, variants: list[str], mode: str, trace: Trace
    ) -> Scored:
        assert isinstance(self.store, IndexCoordinator)
        use_bm25 = mode != "vector"
        tasks = {}
        for i, q in enumerate(variants):
            tasks[f"dense:{i}"] = partial(self._backend_dense, identity, q)
            if use_bm25:
                tasks[f"bm25:{i}"] = partial(self._backend_bm25, identity, q)
        return self._fuse_outcomes(tasks, mode, trace)

    def _backend_dense(self, identity: Identity, query: str) -> Scored:
        assert isinstance(self.store, IndexCoordinator)
        vector = self.store.embedder.embed([query])[0]
        return self.store.search_dense(identity, vector, self.settings.candidate_k)

    def _backend_bm25(self, identity: Identity, query: str) -> Scored:
        assert isinstance(self.store, IndexCoordinator)
        terms = content_tokens(query)[: self.settings.max_query_terms]
        return self.store.search_bm25(identity, terms, self.settings.candidate_k)

    def _dense_and_bm25(self, variants: list[str], mode: str, visible: list[Chunk], trace: Trace) -> Scored:
        use_bm25 = mode != "vector"
        tasks = {}
        for i, q in enumerate(variants):
            tasks[f"dense:{i}"] = partial(self._dense, q, visible)
            if use_bm25:
                tasks[f"bm25:{i}"] = partial(self._bm25, q, visible)
        return self._fuse_outcomes(tasks, mode, trace)

    def _fuse_outcomes(self, tasks: dict[str, Any], mode: str, trace: Trace) -> Scored:
        use_bm25 = mode != "vector"
        outcomes = run_parallel(tasks, self.settings.stage_timeout_s)
        for o in outcomes.values():
            if isinstance(o.error, SecurityFailClosedError):
                raise o.error

        started = time.perf_counter()
        dense_lists = self._record_retriever("dense", outcomes, trace)
        bm25_lists = self._record_retriever("bm25", outcomes, trace) if use_bm25 else []
        if not dense_lists and not bm25_lists:
            errors = [repr(o.error) for o in outcomes.values() if o.error]
            raise RetrievalError(f"every retriever failed: {errors}")

        if mode == "vector":
            return dense_lists[0]

        lists = dense_lists + bm25_lists
        by_id = {c.chunk_id: c for lst in lists for c, _ in lst}
        fused = rrf_fuse([[c.chunk_id for c, _ in lst] for lst in lists], self.settings.rrf_k)
        scored = [(by_id[cid], score) for cid, score in fused]
        trace.add("rrf", len(scored), started)
        return scored

    def _dense(self, query: str, visible: list[Chunk]) -> Scored:
        vector = self.store.embedder.embed([query])[0]
        return dense_search(vector, visible, self.settings.candidate_k)

    def _bm25(self, query: str, visible: list[Chunk]) -> Scored:
        terms = content_tokens(query)[: self.settings.max_query_terms]  # bounds per-query CPU
        return bm25_search(terms, visible, self.settings.candidate_k)

    @staticmethod
    def _record_retriever(kind: str, outcomes: dict[str, Outcome], trace: Trace) -> list[Scored]:
        mine = [o for name, o in outcomes.items() if name.startswith(f"{kind}:")]
        good = [o for o in mine if o.ok]
        status = "ok" if len(good) == len(mine) else ("degraded" if good else "failed")
        unique = {c.chunk_id for o in good for c, _ in o.value}
        trace.add(kind, len(unique), time.perf_counter(), status, ms=max((o.ms for o in mine), default=0.0))
        if status != "ok":
            trace.note(f"{kind}: {len(mine) - len(good)} of {len(mine)} queries failed")
        return [o.value for o in good]

    def _acl_recheck(self, identity: Identity, scored: Scored, trace: Trace, where: str) -> Scored:
        """Defense in depth: drop anything the identity cannot read right now, even if a retriever returned it.

        The client-facing note is deliberately generic: how many chunks were hidden is information about
        documents the caller may not read. Details go to the server-side security log.
        """
        kept = [(c, s) for c, s in scored if self.store.readable_now(identity, c)]
        if len(kept) != len(scored):
            trace.degraded = True
            if ACL_NOTE not in trace.notes:
                trace.note(ACL_NOTE)
            self._log_recheck(identity, len(scored) - len(kept), where)
        return kept

    def _log_recheck(self, identity: Identity, dropped: int, where: str) -> None:
        self.audit_logger.log(
            tenant_id=identity.tenant_id,
            user_id=identity.user_id,
            action="acl_recheck_dropped",
            outcome="degraded",
            metadata={"dropped": dropped, "where": where},
        )

    def _rerank(self, query: str, scored: Scored, trace: Trace) -> Scored:
        started = time.perf_counter()
        pool = scored[: self.settings.rerank_n]
        try:
            reranked = call_with_timeout(
                lambda: rerank(self.reranker, query, scored, self.settings.rerank_n), self.settings.stage_timeout_s
            )
        except SecurityFailClosedError:
            raise
        except Exception as exc:  # noqa: BLE001 - timeouts, model errors and malformed scores all degrade
            trace.add("rerank", len(pool), started, "failed")
            trace.note(f"reranker failed ({type(exc).__name__}); kept fused order")
            return pool
        trace.add("rerank", len(reranked), started)
        return reranked

    def close(self) -> None:
        for resource in (self.store, self.memory, getattr(self.answerer, "_client", None), getattr(self.rewriter, "_client", None)):
            closer = getattr(resource, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001 - best-effort shutdown cleanup
                    pass

    def _fingerprint(self) -> tuple[Any, ...]:
        s = self.settings
        return (s.candidate_k, s.max_query_terms, s.rerank_n, s.rrf_k, self.reranker.name, self.store.embedder.name)


def build_pipeline(settings: Settings) -> Pipeline:
    embedder = make_embedder(settings)
    if settings.store_backend == "memory":
        store: ChunkStore | IndexCoordinator = ChunkStore(
            embedder, settings.chunk_words, settings.chunk_overlap, settings.max_chunks_per_tenant
        )
    elif settings.store_backend == "dual":
        qdrant = QdrantAdapter(settings.qdrant_url, settings.qdrant_collection, timeout_s=settings.stage_timeout_s)
        opensearch = OpenSearchAdapter(
            settings.opensearch_url, settings.opensearch_index, timeout_s=settings.stage_timeout_s
        )
        try:
            qdrant.ensure_collection(embedder.dim)
            opensearch.ensure_index()
            store = IndexCoordinator(
                embedder,
                qdrant,
                opensearch,
                settings.chunk_words,
                settings.chunk_overlap,
                settings.max_chunks_per_tenant,
                db_path=settings.coordinator_db_path,
            )
        except Exception:
            qdrant.close()
            opensearch.close()
            raise
    else:
        raise ValueError(f"unknown store_backend: {settings.store_backend}")

    rules, extractive = RuleBasedRewriter(), ExtractiveAnswerer()
    if settings.rewriter not in ("rules", "llm"):
        raise ValueError(f"unknown rewriter: {settings.rewriter}")
    if settings.answerer not in ("extractive", "llm"):
        raise ValueError(f"unknown answerer: {settings.answerer}")

    client: LLMClient | None = None
    if "llm" in (settings.rewriter, settings.answerer):
        llm_model = settings.llm_model.strip()
        if llm_model.startswith("gemini-"):
            client = GeminiClient(llm_model)
        elif os.environ.get("ANTHROPIC_API_KEY"):
            client = AnthropicClient(llm_model)
        elif os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"):
            client = GeminiClient(DEFAULT_GEMINI_MODEL)
        else:
            client = AnthropicClient(llm_model)
    rewriter: Rewriter = LLMRewriter(client) if settings.rewriter == "llm" and client else rules
    answerer: Answerer = LLMAnswerer(client) if settings.answerer == "llm" and client else extractive

    web_provider = make_web_provider(
        settings.web_search_url,
        api_key=os.environ.get("HRE_WEB_SEARCH_API_KEY"),
        timeout_s=settings.web_search_timeout_s,
        max_bytes=settings.web_search_max_bytes,
        fetch_pages=settings.web_fetch_pages,
    )

    return Pipeline(
        settings=settings,
        store=store,
        reranker=make_reranker(settings),
        rewriter=rewriter,
        fallback_rewriter=rules,
        answerer=answerer,
        fallback_answerer=extractive,
        memory=ConversationMemory(max_turns=settings.memory_turns),
        search_cache=TTLCache(settings.cache_size, settings.cache_ttl_s),
        rewrite_cache=TTLCache(settings.cache_size, settings.cache_ttl_s),
        web_provider=web_provider,
    )
