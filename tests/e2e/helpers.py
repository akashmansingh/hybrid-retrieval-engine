"""Helpers for the TenantRAG end-to-end suite (black-box, HTTP only)."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt

BASE_URL = os.getenv("TENANTRAG_URL", "http://localhost:8000")
JWT_SECRET = os.getenv("TENANTRAG_JWT_SECRET", "dev-test-secret-at-least-32-bytes-long")
JWT_ALG = "HS256"
REQUIRED = os.getenv("TENANTRAG_E2E_REQUIRED") == "1"
LLM_ENABLED = os.getenv("TENANTRAG_E2E_LLM", "1") == "1"

MODES = ["vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"]
RUN_ID = uuid.uuid4().hex[:8]


def make_token(
    tenant: str | None,
    user: str,
    groups: list[str] | None = None,
    roles: list[str] | None = None,
    ttl: int = 3600,
    secret: str = JWT_SECRET,
) -> str:
    claims: dict[str, Any] = {
        "sub": user,
        "groups": groups or [],
        "roles": roles or ["user"],
        "exp": int(time.time()) + ttl,
    }
    if tenant is not None:
        claims["tenant_id"] = tenant
    return jwt.encode(claims, secret, algorithm=JWT_ALG)


def canary() -> str:
    """Unique alphanumeric token. No hyphens so BM25 tokenizers cannot split it."""
    return "zqx" + uuid.uuid4().hex[:14]


def new_tenant(label: str = "t") -> str:
    return f"{label}{RUN_ID}{uuid.uuid4().hex[:6]}"


def memo(c: str) -> str:
    """A natural-sounding document body containing a canary token."""
    return f"Internal memo about vendor onboarding and the escalation path {c} for urgent cases."


@dataclass
class Tenant:
    """A fresh tenant with admin and ordinary user tokens."""

    id: str
    users: dict[str, list[str]] = field(default_factory=dict)

    def admin(self) -> str:
        return make_token(self.id, "admin", roles=["admin"])

    def user(self, name: str, groups: list[str] | None = None) -> str:
        self.users[name] = groups or []
        return make_token(self.id, name, groups=groups or [], roles=["user"])

    def doc(self, name: str) -> str:
        """Tenant-prefixed doc id, so leaks are visible by id alone."""
        return f"{self.id}-{name}"


@dataclass
class Api:
    client: httpx.Client

    @staticmethod
    def _h(token: str | None) -> dict[str, str]:
        return {"Authorization": f"Bearer {token}"} if token else {}

    def ingest(
        self,
        token: str | None,
        doc_id: str,
        text: str,
        acl_users: list[str] | None = None,
        acl_groups: list[str] | None = None,
    ) -> httpx.Response:
        body = {
            "doc_id": doc_id,
            "text": text,
            "acl_users": acl_users or [],
            "acl_groups": acl_groups or [],
        }
        return self.client.post("/ingest", json=body, headers=self._h(token))

    def set_acl(
        self,
        token: str,
        doc_id: str,
        acl_users: list[str] | None = None,
        acl_groups: list[str] | None = None,
    ) -> httpx.Response:
        body = {"acl_users": acl_users or [], "acl_groups": acl_groups or []}
        return self.client.put(f"/docs/{doc_id}/acl", json=body, headers=self._h(token))

    def delete(self, token: str, doc_id: str) -> httpx.Response:
        return self.client.delete(f"/docs/{doc_id}", headers=self._h(token))

    def search(
        self,
        token: str | None,
        query: str,
        mode: str = "hybrid",
        k: int = 10,
        extra: dict[str, Any] | None = None,
        headers: dict[str, str] | None = None,
    ) -> httpx.Response:
        body: dict[str, Any] = {"query": query, "mode": mode, "k": k}
        body.update(extra or {})
        merged = {**self._h(token), **(headers or {})}
        return self.client.post("/search", json=body, headers=merged)

    def answer(self, token: str | None, query: str) -> httpx.Response:
        return self.client.post("/answer", json={"query": query}, headers=self._h(token))

    def ingest_ok(self, *args: Any, **kwargs: Any) -> None:
        r = self.ingest(*args, **kwargs)
        assert r.status_code in (200, 201), f"ingest failed: {r.status_code} {r.text}"


def doc_ids(resp: httpx.Response) -> list[str]:
    assert resp.status_code == 200, f"search failed: {resp.status_code} {resp.text}"
    return [r["doc_id"] for r in resp.json()["results"]]


def result_text(resp: httpx.Response) -> str:
    """All doc ids and text returned by /search, joined, for leak assertions."""
    assert resp.status_code == 200, f"search failed: {resp.status_code} {resp.text}"
    return " ".join(f"{r['doc_id']} {r['text']}" for r in resp.json()["results"])
