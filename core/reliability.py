"""Reliability primitives: timeouts, retries with backoff, and a request trace that records degradation."""

from __future__ import annotations

import atexit
import time
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor, wait
from concurrent.futures import TimeoutError as FuturesTimeout
from dataclasses import dataclass, field
from typing import Any, TypeVar

from core.resilience import SecurityFailClosedError

T = TypeVar("T")


class StageTimeout(Exception):
    """A pipeline stage did not finish in time."""


class RetrievalError(Exception):
    """Retrieval cannot produce any result (for example, every source failed). Callers fail closed."""


_EXECUTOR = ThreadPoolExecutor(max_workers=16, thread_name_prefix="guard")
_EXTERNAL_EXECUTOR = ThreadPoolExecutor(max_workers=8, thread_name_prefix="ext-guard")
atexit.register(_EXECUTOR.shutdown, wait=False, cancel_futures=True)
atexit.register(_EXTERNAL_EXECUTOR.shutdown, wait=False, cancel_futures=True)


def call_with_timeout(fn: Callable[[], T], timeout_s: float, *, external: bool = False) -> T:
    pool = _EXTERNAL_EXECUTOR if external else _EXECUTOR
    future = pool.submit(fn)
    try:
        return future.result(timeout=timeout_s)
    except FuturesTimeout as exc:
        future.cancel()
        raise StageTimeout(f"stage exceeded {timeout_s}s") from exc


@dataclass
class Outcome:
    """Result of one parallel task: either a value or the error that stopped it."""

    value: Any = None
    error: BaseException | None = None
    ms: float = 0.0

    @property
    def ok(self) -> bool:
        return self.error is None


def run_parallel(tasks: Mapping[str, Callable[[], Any]], timeout_s: float) -> dict[str, Outcome]:
    """Run tasks concurrently under one shared deadline. Never raises: failures come back as Outcomes.

    A task that misses the deadline is reported as StageTimeout. Python cannot kill a running thread, so
    it may keep running in the background until it finishes; its result is discarded.
    """

    def timed(fn: Callable[[], Any]) -> Callable[[], tuple[Any, float]]:
        def inner() -> tuple[Any, float]:
            t0 = time.perf_counter()
            value = fn()
            return value, (time.perf_counter() - t0) * 1000

        return inner

    futures = {name: _EXECUTOR.submit(timed(fn)) for name, fn in tasks.items()}
    _, pending = wait(list(futures.values()), timeout=timeout_s)
    outcomes: dict[str, Outcome] = {}
    for name, future in futures.items():
        if future in pending:
            future.cancel()
            outcomes[name] = Outcome(error=StageTimeout(f"{name} exceeded {timeout_s}s"))
            continue
        error = future.exception()
        if error is not None:
            outcomes[name] = Outcome(error=error)
        else:
            value, ms = future.result()
            outcomes[name] = Outcome(value=value, ms=round(ms, 2))
    return outcomes


def retry(
    fn: Callable[[], T],
    attempts: int = 3,
    base_delay_s: float = 0.2,
    retry_on: tuple[type[BaseException], ...] = (Exception,),
    sleep: Callable[[float], None] = time.sleep,
) -> T:
    """Call fn up to `attempts` times with exponential backoff; re-raise the last error."""
    if attempts < 1:
        raise ValueError("attempts must be >= 1")
    for attempt in range(attempts):
        try:
            return fn()
        except SecurityFailClosedError:
            raise
        except retry_on:
            if attempt == attempts - 1:
                raise
            sleep(base_delay_s * (2**attempt))
    raise RuntimeError("unreachable")


@dataclass
class Trace:
    """What happened during one request. `status` is ok, degraded (fallback used) or failed."""

    stages: list[dict[str, Any]] = field(default_factory=list)
    degraded: bool = False
    notes: list[str] = field(default_factory=list)

    def add(self, name: str, count: int, started: float, status: str = "ok", ms: float | None = None) -> None:
        """Record a stage. `ms` overrides the wall time since `started` (used for parallel tasks)."""
        elapsed = ms if ms is not None else round((time.perf_counter() - started) * 1000, 2)
        self.stages.append({"name": name, "count": int(count), "ms": elapsed, "status": status})
        if status != "ok":
            self.degraded = True

    def note(self, text: str) -> None:
        self.notes.append(text)

    def to_dict(self) -> dict[str, Any]:
        return {"stages": list(self.stages), "degraded": self.degraded, "notes": list(self.notes)}
