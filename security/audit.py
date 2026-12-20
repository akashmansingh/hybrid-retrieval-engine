"""Per-tenant isolated JSONL audit log sinks (docs/security-review.md hardening).

Invariants:
- Strictly one isolated sink per tenant_id (never mixes tenants in a shared log).
- Never logs query text, document content, chunk text, prompts, or secrets.
- Sanitizes tenant_id against path traversal and case-insensitive FS collisions.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Protocol

_SAFE_TENANT_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SAFE_DIRECT_RE: Final[re.Pattern[str]] = re.compile(r"\A[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_SLUG_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9-]+")
_WIN_RESERVED_NAMES: Final[frozenset[str]] = frozenset(
    {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
)
_ALLOWED_META_KEYS: Final[frozenset[str]] = frozenset(
    {
        "mode",
        "k",
        "web_k",
        "include_web",
        "query_chars",
        "chunks",
        "chunk_count",
        "results",
        "hit_count",
        "synced_docs",
        "removed",
        "removed_count",
        "citations",
        "citation_count",
        "dropped",
        "where",
        "reason",
        "status",
        "source_id",
    }
)
_MAX_RESOURCE_ID_LEN: Final[int] = 256
_MAX_META_STR_LEN: Final[int] = 128


class AuditSink(Protocol):
    def write(self, record: Mapping[str, Any]) -> None: ...


def _sanitize_meta_scalar(value: Any) -> tuple[bool, Any]:
    if value is None or isinstance(value, (bool, int)):
        return True, value
    if isinstance(value, float):
        return (True, value) if math.isfinite(value) else (False, None)
    if isinstance(value, str):
        return True, value[:_MAX_META_STR_LEN]
    return False, None


@dataclass(frozen=True, slots=True)
class AuditEvent:
    ts: float
    tenant_id: str
    user_id: str
    action: str
    outcome: str
    resource_id: str | None = None
    metadata: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        safe_meta: dict[str, Any] = {}
        if self.metadata:
            for k, v in self.metadata.items():
                if k not in _ALLOWED_META_KEYS:
                    continue
                ok, cleaned = _sanitize_meta_scalar(v)
                if ok:
                    safe_meta[k] = cleaned
                elif isinstance(v, (list, tuple)):
                    items: list[Any] = []
                    for x in v[:32]:
                        x_ok, x_cleaned = _sanitize_meta_scalar(x)
                        if x_ok:
                            items.append(x_cleaned)
                    safe_meta[k] = items
        res_id = self.resource_id[:_MAX_RESOURCE_ID_LEN] if self.resource_id is not None else None
        return {
            "ts": round(self.ts, 6),
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "action": self.action,
            "outcome": self.outcome,
            "resource_id": res_id,
            "metadata": safe_meta,
        }


def validate_tenant_slug(tenant_id: str) -> str:
    if not tenant_id or ".." in tenant_id or "/" in tenant_id or "\\" in tenant_id or tenant_id.endswith("."):
        raise ValueError("Invalid tenant_id for audit sink.")
    if not _SAFE_TENANT_RE.match(tenant_id):
        raise ValueError(f"Tenant ID {tenant_id!r} contains disallowed characters.")
    if tenant_id.split(".", 1)[0].lower() in _WIN_RESERVED_NAMES:
        raise ValueError(f"Tenant ID {tenant_id!r} uses a reserved name.")
    return tenant_id


def tenant_sink_key(tenant_id: str) -> str:
    """Return a filesystem-safe, logger-safe, collision-resistant key for any valid JWT tenant_id."""
    if not tenant_id or not tenant_id.isprintable() or tenant_id != tenant_id.strip() or len(tenant_id) > 256:
        raise ValueError("Invalid tenant_id for audit sink.")
    # Direct keys use only [a-z0-9-] (no '_', no '.') and exclude Windows reserved names, so the
    # direct namespace is strictly disjoint from hashed '<prefix>__<32-hex>' keys and dot hierarchies.
    if len(tenant_id) <= 40 and _SAFE_DIRECT_RE.match(tenant_id) and tenant_id not in _WIN_RESERVED_NAMES:
        return tenant_id
    digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:32]
    prefix = _SLUG_STRIP_RE.sub("-", tenant_id.lower()).strip("-")[:24] or "tenant"
    return f"{prefix}__{digest}"


class TenantFileAuditSink:
    """Append-only JSONL file sink dedicated to one tenant."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: Mapping[str, Any]) -> None:
        data = (json.dumps(record, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode("utf-8")
        with self._lock:
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_NOFOLLOW", 0)
            fd = os.open(str(self.path), flags, 0o600)
            try:
                view = memoryview(data)
                written = 0
                while written < len(data):
                    n = os.write(fd, view[written:])
                    if n <= 0:
                        raise OSError("short write to audit log")
                    written += n
            finally:
                os.close(fd)


class InMemoryTenantAuditSink:
    """Thread-safe bounded in-memory per-tenant sink."""

    def __init__(self, *, max_records: int = 1000) -> None:
        if max_records < 1:
            raise ValueError("max_records must be >= 1")
        self._lock = threading.Lock()
        self.records: deque[dict[str, Any]] = deque(maxlen=max_records)

    def write(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            self.records.append(dict(record))


class TenantAuditLogger:
    """Routes every audit record strictly to its tenant-specific sink (bounded LRU)."""

    def __init__(
        self,
        root_dir: Path | None = None,
        *,
        sink_factory: Callable[[str], AuditSink] | None = None,
        max_sinks: int = 1024,
    ) -> None:
        if max_sinks < 1:
            raise ValueError("max_sinks must be >= 1")
        self._root_dir = root_dir
        self._sink_factory = sink_factory
        self._max_sinks = max_sinks
        self._lock = threading.Lock()
        self._sinks: OrderedDict[str, AuditSink] = OrderedDict()

    def _get_sink(self, tenant_id: str) -> AuditSink:
        sink_key = tenant_sink_key(tenant_id)
        with self._lock:
            sink = self._sinks.get(sink_key)
            if sink is not None:
                self._sinks.move_to_end(sink_key)
                return sink
            if self._sink_factory is not None:
                sink = self._sink_factory(sink_key)
            elif self._root_dir is not None:
                target = (self._root_dir / sink_key / "audit.jsonl").resolve()
                root_resolved = self._root_dir.resolve()
                if root_resolved not in target.parents:
                    raise ValueError("Resolved audit path escaped audit root directory.")
                sink = TenantFileAuditSink(target)
            else:
                sink = InMemoryTenantAuditSink()
            self._sinks[sink_key] = sink
            while len(self._sinks) > self._max_sinks:
                self._sinks.popitem(last=False)
            return sink

    def log(
        self,
        *,
        tenant_id: str,
        user_id: str,
        action: str,
        outcome: str,
        resource_id: str | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        event = AuditEvent(
            ts=time.time(),
            tenant_id=tenant_id,
            user_id=user_id,
            action=action,
            outcome=outcome,
            resource_id=resource_id,
            metadata=metadata,
        )
        payload = event.to_dict()
        self._get_sink(tenant_id).write(payload)
        return payload

    def sink_for(self, tenant_id: str) -> AuditSink:
        return self._get_sink(tenant_id)
