"""Reliability primitives: timeouts, retries with backoff, and a request trace that records degradation."""

from __future__ import annotations

import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Any, TypeVar

T = TypeVar("T")


class StageTimeout(Exception):
    """A pipeline stage did not finish in time."""


class RetrievalError(Exception):
    """Retrieval cannot produce any result (for example, every source failed). Callers fail closed."""


_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="guard")


def call_with_timeout(fn: Callable[[], T], timeout_s: float) -> T:
    future = _EXECUTOR.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeout as exc:
        future.cancel()
        raise StageTimeout(f"stage exceeded {timeout_s}s") from exc


def retry(
    fn: Callable[[], T],
    attempts: int = 3,
    base_delay_s: float = 0.2,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn up to `attempts` times with exponential backoff; re-raise the last error."""
    for attempt in range(attempts):
        try:
            return fn()
        except retry_on:
            if attempt == attempts - 1:
                raise
            sleep(base_delay_s * (2**attempt))
    raise AssertionError("unreachable")  # attempts must be >= 1


@dataclass
class Trace:
    """What happened during one request. `status` is ok, degraded (fallback used) or failed."""

    stages: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    notes: list[str] = field(default_factory=list)

    def add(self, name: str, count: int, started: float, status: str = "ok") -> None:
        self.stages.append(
            {"name": name, "count": int(count), "ms": round((time.perf_counter() - started) * 1000, 2), "status": status}
        )
        if status != "ok":
            self.degraded = True

    def note(self, text: str) -> None:
        self.notes.append(text)

    def to_dict(self) -> dict[str, Any]:
        return {"stages": list(self.stages), "degraded": self.degraded, "notes": list(self.notes)}
