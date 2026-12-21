"""Qdrant dense vector storage and pre-filtered similarity search adapter."""

from __future__ import annotations

import json
import math
import uuid
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import httpx
import numpy as np

from retrieval.models import Chunk
from retrieval.text import tokenize
from security.auth import Identity


def point_id_for(tenant_id: str, chunk_id: str) -> str:
    """Deterministic UUIDv5 point id scoped by tenant and chunk without delimiter collisions."""
    key = json.dumps([tenant_id, chunk_id], separators=(",", ":"))
    return str(uuid.uuid5(uuid.NAMESPACE_URL, key))


def acl_filter_payload(identity: Identity) -> dict[str, Any]:
    """Push tenant and ACL restrictions directly into Qdrant's payload filter."""
    should: list[dict[str, Any]] = [{"key": "acl_users", "match": {"any": [identity.user_id]}}]
    if identity.groups:
        should.append({"key": "acl_groups", "match": {"any": sorted(identity.groups)}})
    return {
        "must": [
            {"key": "tenant_id", "match": {"value": identity.tenant_id}},
            {"should": should},
        ]
    }


def _doc_filter(tenant_id: str, doc_id: str) -> dict[str, Any]:
    return {
        "must": [
            {"key": "tenant_id", "match": {"value": tenant_id}},
            {"key": "doc_id", "match": {"value": doc_id}},
        ]
    }


class QdrantAdapter:
    """HTTP/REST adapter for Qdrant with payload indexes and pre-filtered vector search."""

    def __init__(
        self,
        base_url: str,
        collection: str = "hre_chunks",
        timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
        hnsw_ef: int | None = None,
        exact: bool = False,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.collection = collection
        self._search_params: dict[str, Any] = {}
        if hnsw_ef is not None:
            self._search_params["hnsw_ef"] = hnsw_ef
        if exact:
            self._search_params["exact"] = True
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport)

    def ensure_collection(self, vector_dim: int, create_indexes: bool = True) -> None:
        """Create the collection and, unless `create_indexes` is False, its payload indexes.

        Skipping the indexes exists only for the selectivity study's no-index arm; serving always indexes.
        """
        resp = self._client.put(
            f"/collections/{self.collection}",
            json={"vectors": {"size": vector_dim, "distance": "Cosine"}},
        )
        if resp.status_code == 409:
            info = self._client.get(f"/collections/{self.collection}")
            info.raise_for_status()
            vectors = (
                ((info.json().get("result") or {}).get("config") or {})
                .get("params", {})
                .get("vectors", {})
            )
            existing_size = vectors.get("size")
            existing_dist = str(vectors.get("distance", ""))
            if existing_size != vector_dim or existing_dist.lower() != "cosine":
                raise RuntimeError(
                    f"Qdrant collection {self.collection!r} mismatch: "
                    f"expected size={vector_dim}/Cosine, got size={existing_size}/{existing_dist}"
                )
        elif resp.status_code not in (200, 201):
            resp.raise_for_status()
        if not create_indexes:
            return
        schemas: dict[str, Any] = {
            "tenant_id": {"type": "keyword", "is_tenant": True},  # co-locates a tenant's points (Qdrant >= 1.11)
            "doc_id": "keyword",
            "acl_users": "keyword",
            "acl_groups": "keyword",
        }
        for field_name, field_schema in schemas.items():
            idx_resp = self._client.put(
                f"/collections/{self.collection}/index",
                params={"wait": "true"},
                json={"field_name": field_name, "field_schema": field_schema},
            )
            idx_resp.raise_for_status()

    def server_version(self) -> str:
        """The Qdrant server version, recorded in run logs so results name the engine they came from."""
        resp = self._client.get("/")
        resp.raise_for_status()
        return str(resp.json()["version"])

    def upsert_chunks(self, chunks: Sequence[Chunk], batch_size: int = 256) -> None:
        if not chunks:
            return
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            points = [
                {
                    "id": point_id_for(c.tenant_id, c.chunk_id),
                    "vector": [float(v) for v in c.vector],
                    "payload": {
                        "tenant_id": c.tenant_id,
                        "doc_id": c.doc_id,
                        "chunk_id": c.chunk_id,
                        "text": c.text,
                        "acl_users": sorted(c.acl_users),
                        "acl_groups": sorted(c.acl_groups),
                    },
                }
                for c in batch
            ]
            resp = self._client.put(
                f"/collections/{self.collection}/points",
                params={"wait": "true"},
                json={"points": points},
            )
            resp.raise_for_status()

    def delete_doc(self, tenant_id: str, doc_id: str) -> None:
        resp = self._client.post(
            f"/collections/{self.collection}/points/delete",
            params={"wait": "true"},
            json={"filter": _doc_filter(tenant_id, doc_id)},
        )
        resp.raise_for_status()

    def set_acl(
        self,
        tenant_id: str,
        doc_id: str,
        acl_users: Iterable[str],
        acl_groups: Iterable[str],
    ) -> None:
        resp = self._client.post(
            f"/collections/{self.collection}/points/payload",
            params={"wait": "true"},
            json={
                "payload": {
                    "acl_users": sorted(acl_users),
                    "acl_groups": sorted(acl_groups),
                },
                "filter": _doc_filter(tenant_id, doc_id),
            },
        )
        resp.raise_for_status()

    def search(self, identity: Identity, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        if k <= 0:
            return []
        body: dict[str, Any] = {
            "vector": [float(v) for v in query_vec],
            "limit": k,
            "with_payload": True,
            "filter": acl_filter_payload(identity),
            "score_threshold": 0.0,
        }
        if self._search_params:
            body["params"] = dict(self._search_params)
        resp = self._client.post(f"/collections/{self.collection}/points/search", json=body)
        resp.raise_for_status()
        results = resp.json().get("result") or []
        hits: list[tuple[Chunk, float]] = []
        for item in results:
            score = float(item.get("score", 0.0))
            if not math.isfinite(score) or score <= 0.0:
                continue
            p = item.get("payload") or {}
            text = str(p["text"])
            tokens = tokenize(text)
            chunk = Chunk(
                tenant_id=str(p["tenant_id"]),
                doc_id=str(p["doc_id"]),
                chunk_id=str(p["chunk_id"]),
                text=text,
                acl_users=frozenset(p.get("acl_users") or ()),
                acl_groups=frozenset(p.get("acl_groups") or ()),
                vector=np.empty(0, dtype=np.float32),
                tf=Counter(tokens),
                length=len(tokens),
                terms=frozenset(tokens),
            )
            hits.append((chunk, score))
        return hits

    def close(self) -> None:
        self._client.close()
