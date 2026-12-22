"""Conversation memory, keyed by (tenant, user, session) so it can never cross tenants or users.

Capacity is limited per tenant, so one tenant creating many sessions can only evict its own history, never
another tenant's. A separate cap on the number of tenants bounds total memory. Supports an explicit
retention policy, optional SQLite persistence, and dedicated owner-scoped memory retrieval kept strictly
separate from the document knowledge base.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from security.auth import Identity

_WORD_RE = re.compile(r"[a-z0-9]+")


def _terms(text: str) -> set[str]:
    return set(_WORD_RE.findall(text.lower()))


@dataclass(frozen=True)
class MemoryHit:
    tenant_id: str
    user_id: str
    session_id: str
    text: str
    score: float
    updated_at: float


@dataclass
class _Session:
    queries: list[str] = field(default_factory=list)
    summary: str = ""
    updated_at: float = 0.0


class ConversationMemory:
    """Keeps the last `max_turns` queries verbatim; older ones are folded into a short summary string."""

    def __init__(
        self,
        max_turns: int = 10,
        summary_chars: int = 300,
        max_sessions_per_tenant: int = 1_000,
        max_tenants: int = 10_000,
        retention_s: float | None = None,
        db_path: str | Path | None = None,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._max_turns, self._summary_chars = max_turns, summary_chars
        self._max_sessions_per_tenant, self._max_tenants = max_sessions_per_tenant, max_tenants
        self._retention_s = retention_s
        self._clock = clock
        self._tenants: OrderedDict[str, OrderedDict[tuple[str, str], _Session]] = OrderedDict()
        self._lock = threading.Lock()
        self._last_purge_at = 0.0
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._conn.execute(
                "CREATE TABLE IF NOT EXISTS memory_sessions ("
                "tenant_id TEXT, user_id TEXT, session_id TEXT, queries_json TEXT, summary TEXT, updated_at REAL, "
                "PRIMARY KEY (tenant_id, user_id, session_id))"
            )
            self._conn.commit()
            self._load_from_db()

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def _load_from_db(self) -> None:
        assert self._conn is not None
        now = self._clock()
        rows = self._conn.execute(
            "SELECT tenant_id, user_id, session_id, queries_json, summary, updated_at FROM memory_sessions ORDER BY updated_at ASC"
        ).fetchall()
        for tenant_id, user_id, session_id, q_json, summary, updated_at in rows:
            session = _Session(
                queries=list(json.loads(q_json)),
                summary=str(summary),
                updated_at=float(updated_at),
            )
            if self._is_expired(session, now):
                self._delete_persisted(str(tenant_id), str(user_id), str(session_id))
                continue
            sessions = self._tenants.setdefault(str(tenant_id), OrderedDict())
            self._tenants.move_to_end(str(tenant_id))
            sessions[(str(user_id), str(session_id))] = session
            while len(sessions) > self._max_sessions_per_tenant:
                sessions.popitem(last=False)
            while len(self._tenants) > self._max_tenants:
                self._tenants.popitem(last=False)

    def _persist_session(self, tenant_id: str, user_id: str, session_id: str, session: _Session) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            "INSERT INTO memory_sessions (tenant_id, user_id, session_id, queries_json, summary, updated_at) "
            "VALUES (?, ?, ?, ?, ?, ?) "
            "ON CONFLICT(tenant_id, user_id, session_id) DO UPDATE SET "
            "queries_json = excluded.queries_json, summary = excluded.summary, updated_at = excluded.updated_at",
            (tenant_id, user_id, session_id, json.dumps(session.queries), session.summary, session.updated_at),
        )
        self._conn.commit()

    def _delete_persisted(self, tenant_id: str, user_id: str, session_id: str) -> None:
        if self._conn is None:
            return
        self._conn.execute(
            "DELETE FROM memory_sessions WHERE tenant_id = ? AND user_id = ? AND session_id = ?",
            (tenant_id, user_id, session_id),
        )
        self._conn.commit()

    def _is_expired(self, session: _Session, now: float) -> bool:
        return self._retention_s is not None and (now - session.updated_at) > self._retention_s

    def _purge_expired_locked(self, now: float) -> int:
        if self._retention_s is None:
            return 0
        removed = 0
        for tenant_id in list(self._tenants):
            sessions = self._tenants[tenant_id]
            for key in list(sessions):
                if self._is_expired(sessions[key], now):
                    sessions.pop(key)
                    self._delete_persisted(tenant_id, key[0], key[1])
                    removed += 1
            if not sessions:
                self._tenants.pop(tenant_id)
        return removed

    def purge_expired(self) -> int:
        if self._retention_s is None:
            return 0
        now = self._clock()
        with self._lock:
            return self._purge_expired_locked(now)

    def add(self, tenant_id: str, user_id: str, session_id: str, query: str) -> None:
        now = self._clock()
        with self._lock:
            if self._retention_s is not None and (now - self._last_purge_at) >= 30.0:
                self._purge_expired_locked(now)
                self._last_purge_at = now
            sessions = self._tenants.setdefault(tenant_id, OrderedDict())
            self._tenants.move_to_end(tenant_id)
            key = (user_id, session_id)
            session = sessions.setdefault(key, _Session())
            sessions.move_to_end(key)
            session.queries.append(query)
            session.updated_at = now
            while len(session.queries) > self._max_turns:
                dropped = session.queries.pop(0)
                if self._max_turns == 0 or self._summary_chars <= 0:
                    session.summary = ""
                else:
                    session.summary = f"{session.summary} | {dropped}".strip(" |")[-self._summary_chars :]
            self._persist_session(tenant_id, user_id, session_id, session)
            while len(sessions) > self._max_sessions_per_tenant:
                sessions.popitem(last=False)
            while len(self._tenants) > self._max_tenants:
                self._tenants.popitem(last=False)

    def clear_memory(self, *, tenant_id: str, user_id: str) -> int:
        """Delete all conversation memory belonging to `(tenant_id, user_id)` from RAM and SQLite."""
        removed = 0
        with self._lock:
            sessions = self._tenants.get(tenant_id)
            if sessions is not None:
                keys = [k for k in sessions if k[0] == user_id]
                for k in keys:
                    sessions.pop(k, None)
                    removed += 1
                if not sessions:
                    self._tenants.pop(tenant_id, None)
            if self._conn is not None:
                cur = self._conn.execute(
                    "DELETE FROM memory_sessions WHERE tenant_id = ? AND user_id = ?",
                    (tenant_id, user_id),
                )
                self._conn.commit()
                removed = max(removed, cur.rowcount if cur.rowcount and cur.rowcount > 0 else 0)
        return removed

    def recent_queries(self, tenant_id: str, user_id: str, session_id: str) -> list[str]:
        now = self._clock()
        with self._lock:
            sessions = self._tenants.get(tenant_id)
            session = sessions.get((user_id, session_id)) if sessions is not None else None
            if session is None or self._is_expired(session, now):
                return []
            return list(session.queries)

    def summary(self, tenant_id: str, user_id: str, session_id: str) -> str:
        now = self._clock()
        with self._lock:
            sessions = self._tenants.get(tenant_id)
            session = sessions.get((user_id, session_id)) if sessions is not None else None
            if session is None or self._is_expired(session, now):
                return ""
            return session.summary

    def search_memory(
        self,
        identity: Identity,
        query: str,
        session_id: str | None = None,
        k: int = 5,
    ) -> list[MemoryHit]:
        """Retrieve relevant conversation turns strictly within the caller's (tenant_id, user_id) scope."""
        q_terms = _terms(query)
        if not q_terms or k <= 0:
            return []
        now = self._clock()
        hits: list[MemoryHit] = []
        with self._lock:
            sessions = self._tenants.get(identity.tenant_id)
            if sessions is None:
                return []
            for (uid, sid), session in sessions.items():
                if uid != identity.user_id:
                    continue
                if session_id is not None and sid != session_id:
                    continue
                if self._is_expired(session, now):
                    continue
                for idx, turn in enumerate(session.queries):
                    t_terms = _terms(turn)
                    overlap = len(q_terms & t_terms)
                    if overlap == 0:
                        continue
                    lexical = overlap / len(q_terms)
                    recency = 0.1 * ((idx + 1) / max(len(session.queries), 1))
                    hits.append(
                        MemoryHit(
                            tenant_id=identity.tenant_id,
                            user_id=identity.user_id,
                            session_id=sid,
                            text=turn,
                            score=lexical + recency,
                            updated_at=session.updated_at,
                        )
                    )
        hits.sort(key=lambda h: (-h.score, -h.updated_at, h.session_id))
        return hits[:k]


class PlatformMemoryAdapter:
    """Adapts `ConversationMemory` to `api.platform_router.ConversationMemoryLike`."""

    def __init__(self, memory: ConversationMemory) -> None:
        self._memory = memory

    def search_memory(
        self,
        *,
        tenant_id: str,
        user_id: str,
        query: str,
        k: int = 5,
    ) -> list[dict[str, object]]:
        from security.auth import Identity

        ident = Identity(tenant_id=tenant_id, user_id=user_id)
        return [
            {
                "tenant_id": h.tenant_id,
                "user_id": h.user_id,
                "session_id": h.session_id,
                "text": h.text,
                "score": h.score,
                "updated_at": h.updated_at,
            }
            for h in self._memory.search_memory(ident, query, k=k)
        ]

    def clear_memory(self, *, tenant_id: str, user_id: str) -> int:
        return self._memory.clear_memory(tenant_id=tenant_id, user_id=user_id)
