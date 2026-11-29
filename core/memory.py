"""Conversation memory, keyed by (tenant, user, session) so it can never cross tenants or users."""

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

    def __init__(self, max_turns: int = 10, summary_chars: int = 300, max_sessions: int = 10_000) -> None:
        self._max_turns, self._summary_chars, self._max_sessions = max_turns, summary_chars, max_sessions
        self._sessions: OrderedDict[tuple[str, str, str], _Session] = OrderedDict()
        self._lock = threading.Lock()

    def add(self, tenant_id: str, user_id: str, session_id: str, query: str) -> None:
        key = (tenant_id, user_id, session_id)
        with self._lock:
            session = self._sessions.setdefault(key, _Session())
            self._sessions.move_to_end(key)
            session.queries.append(query)
            while len(session.queries) > self._max_turns:
                dropped = session.queries.pop(0)
                session.summary = f"{session.summary} | {dropped}".strip(" |")[-self._summary_chars :]
            while len(self._sessions) > self._max_sessions:
                self._sessions.popitem(last=False)

    def recent_queries(self, tenant_id: str, user_id: str, session_id: str) -> list[str]:
        with self._lock:
            session = self._sessions.get((tenant_id, user_id, session_id))
            return list(session.queries) if session else []

    def summary(self, tenant_id: str, user_id: str, session_id: str) -> str:
        with self._lock:
            session = self._sessions.get((tenant_id, user_id, session_id))
            return session.summary if session else ""
