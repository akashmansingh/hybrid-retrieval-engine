"""Runtime settings, read from environment variables. Secrets never live in code."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from typing import Any


ALLOWED_JWT_ALGS = frozenset({"HS256", "HS384", "HS512"})
MIN_SECRET_CHARS = 32


@dataclass(frozen=True)
class Settings:
    jwt_secret: str = field(repr=False)  # never printed, so tracebacks and logs cannot leak it
    jwt_alg: str = "HS256"
    embedder: str = "hashing"  # hashing | sentence-transformers
    embedder_model: str = "BAAI/bge-base-en-v1.5"
    reranker: str = "lexical"  # lexical | cross-encoder
    reranker_model: str = "BAAI/bge-reranker-base"
    rewriter: str = "rules"  # rules | llm
    answerer: str = "extractive"  # extractive | llm
    llm_model: str = "claude-sonnet-5-5"
    candidate_k: int = 50
    max_query_terms: int = 32
    max_chunks_per_tenant: int = 200_000
    rerank_n: int = 30
    answer_k: int = 5
    rrf_k: int = 60
    chunk_words: int = 120
    chunk_overlap: int = 20
    cache_ttl_s: float = 60.0
    cache_size: int = 1024
    stage_timeout_s: float = 10.0
    memory_turns: int = 10
    web_search_url: str | None = None
    web_search_timeout_s: float = 5.0
    web_search_max_bytes: int = 1_000_000
    web_fetch_pages: bool = True
    store_backend: str = "memory"  # memory | dual
    qdrant_url: str = "http://localhost:6333"
    qdrant_collection: str = "hre_chunks"
    opensearch_url: str = "http://localhost:9200"
    opensearch_index: str = "hre_chunks"
    coordinator_db_path: str | None = None

    def __post_init__(self) -> None:
        if self.jwt_alg not in ALLOWED_JWT_ALGS:
            raise ValueError(f"jwt_alg must be one of {sorted(ALLOWED_JWT_ALGS)}, got {self.jwt_alg!r}")
        positive_ints = {
            "candidate_k": self.candidate_k,
            "max_query_terms": self.max_query_terms,
            "max_chunks_per_tenant": self.max_chunks_per_tenant,
            "rerank_n": self.rerank_n,
            "answer_k": self.answer_k,
            "rrf_k": self.rrf_k,
            "chunk_words": self.chunk_words,
            "web_search_max_bytes": self.web_search_max_bytes,
        }
        for name, val in positive_ints.items():
            if val < 1:
                raise ValueError(f"{name} must be >= 1, got {val!r}")
        if self.chunk_overlap < 0 or self.chunk_overlap >= self.chunk_words:
            raise ValueError(f"chunk_overlap must be in [0, chunk_words), got {self.chunk_overlap!r}")
        if self.cache_size < 0:
            raise ValueError(f"cache_size must be >= 0, got {self.cache_size!r}")
        if self.memory_turns < 0:
            raise ValueError(f"memory_turns must be >= 0, got {self.memory_turns!r}")
        positive_floats = {
            "cache_ttl_s": self.cache_ttl_s,
            "stage_timeout_s": self.stage_timeout_s,
            "web_search_timeout_s": self.web_search_timeout_s,
        }
        for name, val in positive_floats.items():
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{name} must be finite and > 0, got {val!r}")

    @classmethod
    def from_env(cls) -> "Settings":
        secret = os.environ.get("HRE_JWT_SECRET", "")
        if not secret or not secret.strip():
            raise RuntimeError("HRE_JWT_SECRET must be set; refusing to start without it")
        if secret != secret.strip():
            raise RuntimeError("HRE_JWT_SECRET must not have leading or trailing whitespace")
        if len(secret) < MIN_SECRET_CHARS:
            raise RuntimeError(f"HRE_JWT_SECRET must be at least {MIN_SECRET_CHARS} characters")
        values: dict[str, Any] = {"jwt_secret": secret}
        casts: dict[str, type] = {
            "jwt_alg": str,
            "embedder": str,
            "embedder_model": str,
            "reranker": str,
            "reranker_model": str,
            "rewriter": str,
            "answerer": str,
            "llm_model": str,
            "candidate_k": int,
            "max_query_terms": int,
            "max_chunks_per_tenant": int,
            "rerank_n": int,
            "answer_k": int,
            "rrf_k": int,
            "chunk_words": int,
            "chunk_overlap": int,
            "cache_ttl_s": float,
            "cache_size": int,
            "stage_timeout_s": float,
            "memory_turns": int,
            "web_search_url": str,
            "web_search_timeout_s": float,
            "web_search_max_bytes": int,
            "store_backend": str,
            "qdrant_url": str,
            "qdrant_collection": str,
            "opensearch_url": str,
            "opensearch_index": str,
            "coordinator_db_path": str,
        }
        for name, cast in casts.items():
            raw = os.environ.get(f"HRE_{name.upper()}")
            if raw is not None:
                if name in {"coordinator_db_path", "web_search_url"}:
                    stripped = raw.strip()
                    values[name] = stripped if stripped else None
                else:
                    values[name] = cast(raw)
        raw_fetch_pages = os.environ.get("HRE_WEB_FETCH_PAGES")
        if raw_fetch_pages is not None:
            values["web_fetch_pages"] = raw_fetch_pages.lower() in {"1", "true", "yes"}
        return cls(**values)

    def with_(self, **changes: Any) -> "Settings":
        return replace(self, **changes)
