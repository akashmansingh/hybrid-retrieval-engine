"""Per-tenant isolated JSONL audit log sinks (docs/security-review.md hardening).

Invariants:
- Strictly one isolated sink per tenant_id (never mixes tenants in a shared log).
- Never logs query text, document content, chunk text, prompts, or secrets.
- Sanitizes tenant_id against path traversal before opening file sinks.
"""

from __future__ import annotations

import json
import re
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Final, Mapping, Protocol

_SAFE_TENANT_RE: Final[re.Pattern[str]] = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
_FORBIDDEN_META_KEYS: Final[frozenset[str]] = frozenset(
    {
        "query",
        "text",
        "content",
        "chunk",
        "chunks",
        "document",
        "answer",
        "prompt",
        "token",
        "authorization",
        "password",
        "secret",
    }
)


class AuditSink(Protocol):
    def write(self, record: Mapping[str, Any]) -> None: ...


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
                if k.lower() in _FORBIDDEN_META_KEYS:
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


class TenantFileAuditSink:
    """Append-only JSONL file sink dedicated to one tenant."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def write(self, record: Mapping[str, Any]) -> None:
        line = json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n"
        with self._lock:
            with self.path.open("a", encoding="utf-8") as fh:
                fh.write(line)


class InMemoryTenantAuditSink:
    """Thread-safe in-memory per-tenant sink for unit tests."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.records: list[dict[str, Any]] = []

    def write(self, record: Mapping[str, Any]) -> None:
        with self._lock:
            self.records.append(dict(record))


class TenantAuditLogger:
    """Routes every audit record strictly to its tenant-specific sink."""

    def __init__(
        self,
        root_dir: Path | None = None,
        *,
        sink_factory: Callable[[str], AuditSink] | None = None,
    ) -> None:
        self._root_dir = root_dir
        self._sink_factory = sink_factory
        self._lock = threading.Lock()
        self._sinks: dict[str, AuditSink] = {}

    def _get_sink(self, tenant_id: str) -> AuditSink:
        safe_tenant = validate_tenant_slug(tenant_id)
        with self._lock:
            sink = self._sinks.get(safe_tenant)
            if sink is not None:
                return sink
            if self._sink_factory is not None:
                sink = self._sink_factory(safe_tenant)
            elif self._root_dir is not None:
                target = (self._root_dir / safe_tenant / "audit.jsonl").resolve()
                root_resolved = self._root_dir.resolve()
                if root_resolved not in target.parents:
                    raise ValueError("Resolved audit path escaped audit root directory.")
                sink = TenantFileAuditSink(target)
            else:
                sink = InMemoryTenantAuditSink()
            self._sinks[safe_tenant] = sink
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
        safe_tenant = validate_tenant_slug(tenant_id)
        event = AuditEvent(
            ts=time.time(),
            tenant_id=safe_tenant,
            user_id=user_id,
            action=action,
            outcome=outcome,
            resource_id=resource_id,
            metadata=metadata,
        )
        payload = event.to_dict()
        self._get_sink(safe_tenant).write(payload)
        return payload

    def sink_for(self, tenant_id: str) -> AuditSink:
        return self._get_sink(tenant_id)
