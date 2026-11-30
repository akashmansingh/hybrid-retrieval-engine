"""Conversation memory, keyed by (tenant, user, session) so it can never cross tenants or users.

Capacity is limited per tenant, so one tenant creating many sessions can only evict its own history, never
another tenant's. A separate cap on the number of tenants bounds total memory.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, field


@dataclass
class _Session:
    queries: list[str] = field(default_factory=list)
    summary: str = ""


class ConversationMemory:
    """Keeps the last `max_turns` queries verbatim; older ones are folded into a short summary string."""

    def __init__(
        self,
        max_turns: int = 10,
        summary_chars: int = 300,
        max_sessions_per_tenant: int = 1_000,
        max_tenants: int = 10_000,
    ) -> None:
        self._max_turns, self._summary_chars = max_turns, summary_chars
        self._max_sessions_per_tenant, self._max_tenants = max_sessions_per_tenant, max_tenants
        self._tenants: OrderedDict[str, OrderedDict[tuple[str, str], _Session]] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, tenant_id: str, user_id: str, session_id: str, query: str) -> None:
        with self._lock:
            sessions = self._tenants.setdefault(tenant_id, OrderedDict())
            self._tenants.move_to_end(tenant_id)
            key = (user_id, session_id)
            session = sessions.setdefault(key, _Session())
            sessions.move_to_end(key)
            session.queries.append(query)
            while len(session.queries) > self._max_turns:
                dropped = session.queries.pop(0)
                session.summary = f"{session.summary} | {dropped}".strip(" |")[-self._summary_chars :]
            while len(sessions) > self._max_sessions_per_tenant:
                sessions.popitem(last=False)
            while len(self._tenants) > self._max_tenants:
                self._tenants.popitem(last=False)

    def recent_queries(self, tenant_id: str, user_id: str, session_id: str) -> list[str]:
        with self._lock:
            session = self._tenants.get(tenant_id, {}).get((user_id, session_id))
            return list(session.queries) if session else []

    def summary(self, tenant_id: str, user_id: str, session_id: str) -> str:
        with self._lock:
            session = self._tenants.get(tenant_id, {}).get((user_id, session_id))
            return session.summary if session else ""
