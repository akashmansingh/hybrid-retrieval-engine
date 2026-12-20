"""Independent ingestion connectors producing a canonical document format.

Supports incremental sync, change tracking via content hashes and cursors, source-specific permission
mapping (failing closed on unmapped roles), deletion tombstones, and persistent ingestion job state.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx

from security.ssrf import EgressPolicy, Resolver, safe_fetch


def compute_content_hash(title: str, text: str, acl_users: Iterable[str], acl_groups: Iterable[str]) -> str:
    payload = json.dumps(
        {
            "title": title,
            "text": text,
            "acl_users": sorted(acl_users),
            "acl_groups": sorted(acl_groups),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class CanonicalDocument:
    source_id: str
    doc_id: str
    tenant_id: str
    title: str
    text: str
    acl_users: frozenset[str]
    acl_groups: frozenset[str]
    updated_at: str
    content_hash: str
    deleted: bool = False
    metadata: dict[str, Any] = field(default_factory=dict)


class PermissionMapper:
    """Maps source-system users and groups/roles to HRE ACLs. Unmapped principals fail closed by default."""

    def __init__(
        self,
        user_map: Mapping[str, str] | None = None,
        group_map: Mapping[str, str] | None = None,
        allow_direct_users: bool = False,
    ) -> None:
        self._user_map = dict(user_map or {})
        self._group_map = dict(group_map or {})
        self._allow_direct_users = allow_direct_users

    def map_permissions(
        self, users: Iterable[str], source_groups: Iterable[str]
    ) -> tuple[frozenset[str], frozenset[str]]:
        mapped_users: set[str] = set()
        for u in users:
            u_clean = u.strip()
            if not u_clean:
                continue
            if u_clean in self._user_map:
                mapped_users.add(self._user_map[u_clean])
            elif self._allow_direct_users:
                mapped_users.add(u_clean)

        mapped_groups: set[str] = set()
        for g in source_groups:
            g_clean = g.strip()
            if g_clean in self._group_map:
                mapped_groups.add(self._group_map[g_clean])
        return frozenset(mapped_users), frozenset(mapped_groups)


class Connector(Protocol):
    source_id: str

    def fetch_changes(self, since_cursor: str | None) -> tuple[list[CanonicalDocument], str | None]: ...


class TargetStore(Protocol):
    def upsert(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        acl_users: Iterable[str] = (),
        acl_groups: Iterable[str] = (),
    ) -> int: ...

    def delete(self, tenant_id: str, doc_id: str) -> bool: ...


class SyncStateStore:
    """SQLite-backed persistent state for cursors, document hashes, tombstones, and sync jobs."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = str(db_path)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS cursors (source_id TEXT PRIMARY KEY, cursor TEXT, updated_at REAL)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS doc_state ("
            "source_id TEXT, tenant_id TEXT, doc_id TEXT, content_hash TEXT, deleted INTEGER, updated_at REAL, "
            "PRIMARY KEY (source_id, tenant_id, doc_id))"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS sync_jobs ("
            "id INTEGER PRIMARY KEY AUTOINCREMENT, source_id TEXT, status TEXT, upserted INTEGER, deleted INTEGER, skipped INTEGER, error TEXT, finished_at REAL)"
        )
        self._conn.commit()

    def cursor(self, source_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT cursor FROM cursors WHERE source_id = ?", (source_id,)).fetchone()
        return str(row[0]) if row and row[0] is not None else None

    def set_cursor(self, source_id: str, cursor: str | None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO cursors (source_id, cursor, updated_at) VALUES (?, ?, ?) "
                "ON CONFLICT(source_id) DO UPDATE SET cursor = excluded.cursor, updated_at = excluded.updated_at",
                (source_id, cursor, time.time()),
            )
            self._conn.commit()

    def doc_hash(self, source_id: str, tenant_id: str, doc_id: str) -> str | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT content_hash, deleted FROM doc_state WHERE source_id = ? AND tenant_id = ? AND doc_id = ?",
                (source_id, tenant_id, doc_id),
            ).fetchone()
        if not row or row[1]:
            return None
        return str(row[0])

    def is_tombstoned(self, source_id: str, tenant_id: str, doc_id: str) -> bool:
        with self._lock:
            row = self._conn.execute(
                "SELECT deleted FROM doc_state WHERE source_id = ? AND tenant_id = ? AND doc_id = ?",
                (source_id, tenant_id, doc_id),
            ).fetchone()
        return bool(row and row[0])

    def mark_upserted(self, doc: CanonicalDocument) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO doc_state (source_id, tenant_id, doc_id, content_hash, deleted, updated_at) VALUES (?, ?, ?, ?, 0, ?) "
                "ON CONFLICT(source_id, tenant_id, doc_id) DO UPDATE SET content_hash = excluded.content_hash, deleted = 0, updated_at = excluded.updated_at",
                (doc.source_id, doc.tenant_id, doc.doc_id, doc.content_hash, time.time()),
            )
            self._conn.commit()

    def mark_tombstone(self, doc: CanonicalDocument) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO doc_state (source_id, tenant_id, doc_id, content_hash, deleted, updated_at) VALUES (?, ?, ?, ?, 1, ?) "
                "ON CONFLICT(source_id, tenant_id, doc_id) DO UPDATE SET content_hash = excluded.content_hash, deleted = 1, updated_at = excluded.updated_at",
                (doc.source_id, doc.tenant_id, doc.doc_id, doc.content_hash, time.time()),
            )
            self._conn.commit()

    def record_job(self, source_id: str, status: str, upserted: int, deleted: int, skipped: int, error: str | None = None) -> None:
        with self._lock:
            self._conn.execute(
                "INSERT INTO sync_jobs (source_id, status, upserted, deleted, skipped, error, finished_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
                (source_id, status, upserted, deleted, skipped, error, time.time()),
            )
            self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()


class SQLiteConnector:
    """Database connector reading incremental changes `(id, tenant_id, title, body, users, groups, updated_at, deleted)`."""

    def __init__(
        self,
        source_id: str,
        db_path: str | Path,
        query: str,
        permission_mapper: PermissionMapper | None = None,
    ) -> None:
        self.source_id = source_id
        self.db_path = str(db_path)
        self.query = query
        self.mapper = permission_mapper or PermissionMapper()

    def fetch_changes(self, since_cursor: str | None) -> tuple[list[CanonicalDocument], str | None]:
        cursor_val = since_cursor or ""
        with contextlib.closing(sqlite3.connect(self.db_path)) as conn:
            rows = conn.execute(self.query, (cursor_val,)).fetchall()
        docs: list[CanonicalDocument] = []
        latest_cursor = since_cursor
        for row in rows:
            doc_id, tenant_id, title, body, raw_users, raw_groups, updated_at, deleted = row
            users = [u for u in str(raw_users or "").split(",") if u.strip()]
            groups = [g for g in str(raw_groups or "").split(",") if g.strip()]
            acl_users, acl_groups = self.mapper.map_permissions(users, groups)
            title_s, body_s = str(title or ""), str(body or "")
            full_text = f"{title_s}\n{body_s}".strip() if title_s else body_s
            cur_s = str(updated_at)
            docs.append(
                CanonicalDocument(
                    source_id=self.source_id,
                    doc_id=str(doc_id),
                    tenant_id=str(tenant_id),
                    title=title_s,
                    text=full_text,
                    acl_users=acl_users,
                    acl_groups=acl_groups,
                    updated_at=cur_s,
                    content_hash=compute_content_hash(title_s, full_text, acl_users, acl_groups),
                    deleted=bool(deleted),
                )
            )
            if latest_cursor is None or cur_s > latest_cursor:
                latest_cursor = cur_s
        return docs, latest_cursor


class RestApiConnector:
    """SSRF-safe REST API connector emitting canonical documents with incremental cursoring."""

    def __init__(
        self,
        source_id: str,
        endpoint: str,
        permission_mapper: PermissionMapper | None = None,
        api_key: str | None = None,
        policy: EgressPolicy | None = None,
        resolver: Resolver | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.source_id = source_id
        self.endpoint = endpoint
        self.mapper = permission_mapper or PermissionMapper()
        self._api_key = api_key
        self._policy = policy or EgressPolicy()
        self._resolver = resolver
        self._transport = transport

    def fetch_changes(self, since_cursor: str | None) -> tuple[list[CanonicalDocument], str | None]:
        params = {"cursor": since_cursor} if since_cursor else {}
        sep = "&" if "?" in self.endpoint else "?"
        url = f"{self.endpoint}{sep}{urlencode(params)}" if params else self.endpoint
        headers = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        resp = safe_fetch(
            url,
            policy=self._policy,
            resolver=self._resolver,
            transport=self._transport,
            headers=headers,
        )
        try:
            payload = json.loads(resp.body.decode("utf-8"))
        except ValueError as exc:
            raise ValueError("connector returned invalid JSON") from exc
        if not isinstance(payload, dict):
            raise ValueError("connector payload must be a JSON object")
        items = payload.get("items", [])
        if not isinstance(items, list):
            raise ValueError("connector payload 'items' must be a list")
        next_cursor = payload.get("next_cursor", since_cursor)
        docs: list[CanonicalDocument] = []
        for item in items:
            if not isinstance(item, dict) or "id" not in item or "tenant_id" not in item:
                raise ValueError("connector item must be an object with 'id' and 'tenant_id'")
            raw_users = item.get("users") or ()
            raw_groups = item.get("groups") or ()
            if isinstance(raw_users, str) or isinstance(raw_groups, str):
                raise ValueError("connector item 'users' and 'groups' must be lists, not strings")
            acl_users, acl_groups = self.mapper.map_permissions(raw_users, raw_groups)
            title_s = str(item.get("title") or "")
            body_s = str(item.get("text") or "")
            full_text = f"{title_s}\n{body_s}".strip() if title_s else body_s
            docs.append(
                CanonicalDocument(
                    source_id=self.source_id,
                    doc_id=str(item["id"]),
                    tenant_id=str(item["tenant_id"]),
                    title=title_s,
                    text=full_text,
                    acl_users=acl_users,
                    acl_groups=acl_groups,
                    updated_at=str(item.get("updated_at") or ""),
                    content_hash=compute_content_hash(title_s, full_text, acl_users, acl_groups),
                    deleted=bool(item.get("deleted", False)),
                )
            )
        return docs, (str(next_cursor) if next_cursor is not None else None)


@dataclass(frozen=True)
class SyncResult:
    source_id: str
    upserted: int
    deleted: int
    skipped: int
    cursor: str | None


class ConnectorSyncRunner:
    """Runs incremental sync from a `Connector` into a store while maintaining persistent job state."""

    def __init__(
        self,
        store: TargetStore,
        state: SyncStateStore,
        allowed_tenants: frozenset[str] | None = None,
    ) -> None:
        self.store = store
        self.state = state
        self.allowed_tenants = allowed_tenants

    def sync(self, connector: Connector) -> SyncResult:
        since = self.state.cursor(connector.source_id)
        upserted = deleted = skipped = 0
        try:
            docs, next_cursor = connector.fetch_changes(since)
            for doc in docs:
                if self.allowed_tenants is not None and doc.tenant_id not in self.allowed_tenants:
                    raise ValueError(f"disallowed tenant_id {doc.tenant_id!r} from connector {connector.source_id!r}")
                if doc.deleted or not doc.text.strip():
                    self.store.delete(doc.tenant_id, doc.doc_id)
                    self.state.mark_tombstone(doc)
                    deleted += 1
                    continue
                prev_hash = self.state.doc_hash(doc.source_id, doc.tenant_id, doc.doc_id)
                if prev_hash == doc.content_hash:
                    skipped += 1
                    continue
                self.store.upsert(
                    doc.tenant_id,
                    doc.doc_id,
                    doc.text,
                    acl_users=doc.acl_users,
                    acl_groups=doc.acl_groups,
                )
                self.state.mark_upserted(doc)
                upserted += 1
            if next_cursor is not None:
                self.state.set_cursor(connector.source_id, next_cursor)
            self.state.record_job(connector.source_id, "ok", upserted, deleted, skipped)
            return SyncResult(connector.source_id, upserted, deleted, skipped, next_cursor)
        except Exception as exc:
            self.state.record_job(connector.source_id, "failed", upserted, deleted, skipped, str(exc))
            raise


class PlatformConnectorRunnerAdapter:
    """Adapts registered `Connector` instances + `ConnectorSyncRunner` to `platform_router`."""

    def __init__(self, runner: ConnectorSyncRunner, connectors: Mapping[str, Connector]) -> None:
        self._runner = runner
        self._connectors = dict(connectors)

    def sync(self, *, tenant_id: str, connector_name: str, config: dict[str, Any]) -> dict[str, Any]:
        connector = self._connectors.get(connector_name)
        if connector is None:
            raise ValueError(f"Unknown connector: {connector_name!r}")
        if self._runner.allowed_tenants is not None and tenant_id not in self._runner.allowed_tenants:
            raise PermissionError(f"Tenant {tenant_id!r} is not allowed to sync connector {connector_name!r}")
        scoped_runner = ConnectorSyncRunner(
            self._runner.store,
            self._runner.state,
            allowed_tenants=frozenset({tenant_id}),
        )
        res = scoped_runner.sync(connector)
        return {
            "status": "ok",
            "source_id": res.source_id,
            "docs_synced": res.upserted,
            "docs_deleted": res.deleted,
            "docs_skipped": res.skipped,
            "cursor": res.cursor,
        }
