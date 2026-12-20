"""Per-tenant isolated JSONL audit log sinks (docs/security-review.md hardening).

Invariants:
- Strictly one isolated sink per tenant_id (never mixes tenants in a shared log).
- Never logs query text, document content, chunk text, prompts, or secrets.
- Sanitizes tenant_id against path traversal and case-insensitive FS collisions.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Protocol

_SAFE_TENANT_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9][A-Za-z0-9_.-]{0,63}\Z")
_SLUG_STRIP_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9_.-]+")
_FORBIDDEN_META_SUBSTRINGS: Final[tuple[str, ...]] = (
    "query",
    "text",
    "content",
    "chunk",
    "document",
    "answer",
    "prompt",
    "token",
    "authorization",
    "password",
    "secret",
    "api_key",
    "apikey",
    "jwt",
    "bearer",
    "cookie",
)
_SAFE_META_ALLOWLIST: Final[frozenset[str]] = frozenset(
    {
        "query_chars",
        "chunk_count",
        "hit_count",
        "synced_docs",
        "removed_count",
        "citation_count",
    }
)


class AuditSink(Protocol):
    def write(self, record: Mapping[str, Any]) -> None: ...


def _is_forbidden_meta_key(key: str) -> bool:
    low = key.lower()
    if low in _SAFE_META_ALLOWLIST:
        return False
    return any(sub in low for sub in _FORBIDDEN_META_SUBSTRINGS)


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
                if _is_forbidden_meta_key(k):
                    continue
                if isinstance(v, (str, int, float, bool)) or v is None:
                    safe_meta[k] = v
                elif isinstance(v, (list, tuple)):
                    safe_meta[k] = [x for x in v if isinstance(x, (str, int, float, bool))][:32]
        return {
            "ts": round(self.ts, 6),
            "tenant_id": self.tenant_id,
            "user_id": self.user_id,
            "action": self.action,
            "outcome": self.outcome,
            "resource_id": self.resource_id,
            "metadata": safe_meta,
        }


def validate_tenant_slug(tenant_id: str) -> str:
    if not tenant_id or ".." in tenant_id or "/" in tenant_id or "\\" in tenant_id:
        raise ValueError("Invalid tenant_id for audit sink.")
    if not _SAFE_TENANT_RE.match(tenant_id):
        raise ValueError(f"Tenant ID {tenant_id!r} contains disallowed characters.")
    return tenant_id


def tenant_sink_key(tenant_id: str) -> str:
    """Return a filesystem-safe, collision-resistant key for any valid JWT tenant_id (1-256 printable chars)."""
    if not tenant_id or not tenant_id.isprintable() or tenant_id != tenant_id.strip() or len(tenant_id) > 256:
        raise ValueError("Invalid tenant_id for audit sink.")
    if _SAFE_TENANT_RE.match(tenant_id) and ".." not in tenant_id and tenant_id == tenant_id.lower():
        return tenant_id
    digest = hashlib.sha256(tenant_id.encode("utf-8")).hexdigest()[:12]
    prefix = _SLUG_STRIP_RE.sub("-", tenant_id.lower()).strip(".-_")[:40] or "tenant"
    return f"{prefix}__{digest}"


class TenantFileAuditSink:
    """Append-only JSONL file sink dedicated to one tenant."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        with self._lock:
            flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
            fd = os.open(str(self.path), flags, 0o600)
            try:
                os.write(fd, line.encode("utf-8"))
            finally:
                os.close(fd)


class InMemoryTenantAuditSink:
    """Thread-safe in-memory per-tenant sink for unit tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []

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
