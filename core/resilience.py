"""Production reliability primitives: circuit breaker, bounded retries, and fail-closed guards.

Design principles (aligned with AGENTS.md & docs/security-review.md):
- Optional quality stages (cross-encoder reranker, LLM rewriter, LLM answerer, web search)
  are wrapped with a per-component CircuitBreaker and timeout budget so transient failures
  degrade cleanly to hybrid/extractive results with structured trace notes.
- Security and core retrieval failures (auth, ACL check, store corruption) NEVER degrade
  open: `SecurityFailClosedError` always propagates to return 401/403/503.
"""

from __future__ import annotations

import asyncio
import math
import random
import threading
import time
from dataclasses import dataclass
from typing import Any, Awaitable, Callable, TypeVar

T = TypeVar("T")


class SecurityFailClosedError(RuntimeError):
    """Raised on security/ACL/core retrieval failures that must NEVER degrade open."""


class CircuitOpenError(RuntimeError):
    """Raised when an optional downstream stage's circuit breaker is open."""


@dataclass(frozen=True, slots=True)
class CircuitSnapshot:
    name: str
    state: str  # "closed" | "open" | "half_open"
    failure_count: int
    opened_until: float | None


class CircuitBreaker:
    """Thread-safe consecutive-failure circuit breaker for optional pipeline stages."""

    def __init__(
        self,
        name: str,
        *,
        failure_threshold: int = 3,
        recovery_timeout_s: float = 30.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if isinstance(failure_threshold, bool) or failure_threshold < 1:
            raise ValueError("failure_threshold must be an integer >= 1")
        if isinstance(recovery_timeout_s, bool) or not math.isfinite(recovery_timeout_s) or recovery_timeout_s < 0.0:
            raise ValueError("recovery_timeout_s must be finite and >= 0")
        self.name = name
        self.failure_threshold = failure_threshold
        self.recovery_timeout_s = recovery_timeout_s
        self._clock = clock
        self._lock = threading.Lock()
        self._failures = 0
        self._opened_until: float | None = None
        self._half_open_in_flight = False
        self._epoch = 0

    def _allow_with_epoch(self) -> tuple[bool, int]:
        now = self._clock()
        with self._lock:
            if self._opened_until is None:
                return True, self._epoch
            if now >= self._opened_until:
                if self._half_open_in_flight:
                    return False, self._epoch
                self._half_open_in_flight = True
                self._epoch += 1
                return True, self._epoch  # single half-open probe
            return False, self._epoch

    def allow_request(self) -> bool:
        allowed, _ = self._allow_with_epoch()
        return allowed

    def _release_probe(self, epoch: int) -> None:
        with self._lock:
            if epoch == self._epoch and self._half_open_in_flight:
                self._half_open_in_flight = False

    def record_success(self, *, epoch: int | None = None) -> None:
        with self._lock:
            if epoch is not None and epoch != self._epoch:
                return
            self._failures = 0
            self._opened_until = None
            self._half_open_in_flight = False
            self._epoch += 1

    def record_failure(self, *, epoch: int | None = None) -> None:
        now = self._clock()
        with self._lock:
            if epoch is not None and epoch != self._epoch:
                return
            self._half_open_in_flight = False
            self._failures += 1
            if self._failures >= self.failure_threshold:
                self._opened_until = now + self.recovery_timeout_s
                self._epoch += 1

    def snapshot(self) -> CircuitSnapshot:
        now = self._clock()
        with self._lock:
            if self._opened_until is None:
                state = "closed"
            elif now < self._opened_until:
                state = "open"
            else:
                state = "half_open"
            return CircuitSnapshot(
                name=self.name,
                state=state,
                failure_count=self._failures,
                opened_until=self._opened_until,
            )

    def run_sync(self, fn: Callable[[], T], *, fallback: Callable[[Exception], T]) -> tuple[T, str | None]:
        """Run an optional sync stage; never catches SecurityFailClosedError and always releases half-open probes."""
        allowed, epoch = self._allow_with_epoch()
        if not allowed:
            exc = CircuitOpenError(f"Circuit '{self.name}' is open; skipping stage.")
            return fallback(exc), f"{self.name}:circuit_open"
        settled = False
        try:
            result = fn()
        except SecurityFailClosedError:
            raise
        except Exception as exc:
            self.record_failure(epoch=epoch)
            settled = True
            return fallback(exc), f"{self.name}:degraded({exc.__class__.__name__})"
        else:
            self.record_success(epoch=epoch)
            settled = True
            return result, None
        finally:
            if not settled:
                self._release_probe(epoch)


async def retry_async_with_backoff(
    fn: Callable[[], Awaitable[T]],
    *,
    max_attempts: int = 3,
    base_delay_s: float = 0.25,
    max_delay_s: float = 3.0,
    retryable: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError, OSError),
) -> T:
    """Retry transient async I/O operations with capped exponential backoff + jitter."""
    if max_attempts < 1:
        raise ValueError("max_attempts must be >= 1")

    last_exc: BaseException | None = None
    for attempt in range(1, max_attempts + 1):
        try:
            return await fn()
        except SecurityFailClosedError:
            raise
        except retryable as exc:
            last_exc = exc
            if attempt >= max_attempts:
                break
            delay = min(max_delay_s, base_delay_s * (2 ** (attempt - 1)))
            jitter = random.uniform(0.0, delay * 0.25)
            await asyncio.sleep(delay + jitter)

    assert last_exc is not None
    raise last_exc


def verify_dual_index_consistency(
    *,
    dense_chunk_ids: set[str],
    bm25_chunk_ids: set[str],
) -> tuple[bool, dict[str, Any]]:
    """Verify dense and BM25 stores contain the exact same chunk IDs (AGENTS.md Invariant 8)."""
    only_dense = sorted(dense_chunk_ids - bm25_chunk_ids)
    only_bm25 = sorted(bm25_chunk_ids - dense_chunk_ids)
    consistent = (not only_dense) and (not only_bm25)
    return consistent, {
        "consistent": consistent,
        "dense_count": len(dense_chunk_ids),
        "bm25_count": len(bm25_chunk_ids),
        "only_in_dense": only_dense[:20],
        "only_in_bm25": only_bm25[:20],
    }
