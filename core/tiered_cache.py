"""Two-tier LRU + TTL cache enforcing strict tenant + ACL + store-version isolation.

Tier 1 (QueryEmbeddingCache):
- Caches query text -> normalized float32 embedding vector.
- Contains zero tenant documents or answers; safe across queries while avoiding
  repeated neural forward passes on identical/normalized queries.

Tier 2 (ScopedRetrievalCache):
- Keyed strictly by `(tenant_id, user_id, frozenset(groups), store_version, mode, k, extra_flags, query_hash)`.
- Any ingest, delete, or ACL update bumps `store_version` for that tenant, giving
  instant O(1) read-your-writes invalidation with ZERO stale ACL leaks.
- Exposes real hit/miss counters for telemetry and ablation reporting.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from typing import Any, Callable, Generic, TypeVar

T = TypeVar("T")
_WS_RE = re.compile(r"\s+")


def normalize_cache_query(query: str) -> str:
    """Canonicalize whitespace and casing so trivial formatting diffs hit cache."""
    return _WS_RE.sub(" ", query.strip().lower())


def hash_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class CacheStats:
    hits: int
    misses: int
    evictions: int
    size: int
    capacity: int

    @property
    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return round(self.hits / total, 4) if total else 0.0


class TTLLRUCache(Generic[T]):
    """Thread-safe bounded LRU cache with per-entry TTL expiration."""

    def __init__(
        self,
        *,
        max_size: int = 2048,
        ttl_seconds: float = 300.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_size <= 0:
            raise ValueError("max_size must be positive.")
        if not math.isfinite(ttl_seconds) or ttl_seconds <= 0.0:
            raise ValueError("ttl_seconds must be finite and positive.")
        self._max_size = max_size
        self._ttl = ttl_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._data: OrderedDict[str, tuple[float, T]] = OrderedDict()
        self._hits = 0
        self._misses = 0
        self._evictions = 0

    def get(self, key: str) -> T | None:
        now = self._clock()
        with self._lock:
            entry = self._data.get(key)
            if entry is None:
                self._misses += 1
                return None
            expires_at, value = entry
            if expires_at < now:
                del self._data[key]
                self._misses += 1
                return None
            self._data.move_to_end(key)
            self._hits += 1
            return value

    def set(self, key: str, value: T) -> None:
        expires_at = self._clock() + self._ttl
        with self._lock:
            if key in self._data:
                self._data[key] = (expires_at, value)
                self._data.move_to_end(key)
                return
            while len(self._data) >= self._max_size:
                self._data.popitem(last=False)
                self._evictions += 1
            self._data[key] = (expires_at, value)

    def clear(self) -> None:
        with self._lock:
            self._data.clear()

    def stats(self) -> CacheStats:
        with self._lock:
            return CacheStats(
                hits=self._hits,
                misses=self._misses,
                evictions=self._evictions,
                size=len(self._data),
                capacity=self._max_size,
            )


class ScopedRetrievalCache:
    """Tenant + ACL + store-version isolated cache for search & answer responses."""

    def __init__(self, *, max_size: int = 4096, ttl_seconds: float = 300.0) -> None:
        self._cache: TTLLRUCache[Any] = TTLLRUCache(max_size=max_size, ttl_seconds=ttl_seconds)

    @staticmethod
    def build_key(
        *,
        tenant_id: str,
        user_id: str,
        groups: frozenset[str] | tuple[str, ...] | list[str] | set[str],
        store_version: int,
        mode: str,
        k: int,
        query: str,
        extra: str = "",
        model_id: str = "",
    ) -> str:
        """Build a collision-free cache key encoding full authorization scope and model fingerprint."""
        sorted_groups = sorted({str(g) for g in groups})
        norm_q = normalize_cache_query(query)
        raw = json.dumps(
            ["v2", tenant_id, user_id, sorted_groups, int(store_version), mode, int(k), extra, model_id, norm_q],
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hash_text(raw)

    def get(
        self,
        *,
        tenant_id: str,
        user_id: str,
        groups: frozenset[str] | tuple[str, ...] | list[str] | set[str],
        store_version: int,
        mode: str,
        k: int,
        query: str,
        extra: str = "",
        model_id: str = "",
    ) -> Any | None:
        key = self.build_key(
            tenant_id=tenant_id,
            user_id=user_id,
            groups=groups,
            store_version=store_version,
            mode=mode,
            k=k,
            query=query,
            extra=extra,
            model_id=model_id,
        )
        return self._cache.get(key)

    def set(
        self,
        *,
        tenant_id: str,
        user_id: str,
        groups: frozenset[str] | tuple[str, ...] | list[str] | set[str],
        store_version: int,
        mode: str,
        k: int,
        query: str,
        value: Any,
        extra: str = "",
        model_id: str = "",
    ) -> None:
        key = self.build_key(
            tenant_id=tenant_id,
            user_id=user_id,
            groups=groups,
            store_version=store_version,
            mode=mode,
            k=k,
            query=query,
            extra=extra,
            model_id=model_id,
        )
        self._cache.set(key, value)

    def stats(self) -> CacheStats:
        return self._cache.stats()


class QueryEmbeddingCache:
    """L1 cache for query text -> normalized float32 embedding vectors."""

    def __init__(self, *, max_size: int = 8192, ttl_seconds: float = 1800.0) -> None:
        self._cache: TTLLRUCache[Any] = TTLLRUCache(max_size=max_size, ttl_seconds=ttl_seconds)

    def get_or_compute(self, model_id: str, query: str, compute_fn: Callable[[str], Any]) -> Any:
        key = hash_text(json.dumps([model_id, normalize_cache_query(query)], separators=(",", ":"), ensure_ascii=False))
        cached = self._cache.get(key)
        if cached is not None:
            return cached.copy() if hasattr(cached, "copy") else cached
        vec = compute_fn(query)
        stored = vec.copy() if hasattr(vec, "copy") else vec
        self._cache.set(key, stored)
        return stored.copy() if hasattr(stored, "copy") else stored

    def stats(self) -> CacheStats:
        return self._cache.stats()
