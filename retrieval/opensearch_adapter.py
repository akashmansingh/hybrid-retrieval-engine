"""OpenSearch lexical indexing (bulk API) and pre-filtered BM25 retrieval adapter."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Sequence
from typing import Any

import httpx
import numpy as np

from retrieval.models import Chunk
from retrieval.text import tokenize
from security.auth import Identity


def doc_key(tenant_id: str, chunk_id: str) -> str:
    payload = json.dumps([tenant_id, chunk_id]).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def acl_bool_filter(identity: Identity) -> dict[str, Any]:
    """Push tenant and ACL restrictions directly into OpenSearch's bool filter."""
    should: list[dict[str, Any]] = [{"terms": {"acl_users": [identity.user_id]}}]
    if identity.groups:
        should.append({"terms": {"acl_groups": sorted(identity.groups)}})
    return {
        "bool": {
            "filter": [
                {"term": {"tenant_id": identity.tenant_id}},
                {"bool": {"should": should, "minimum_should_match": 1}},
            ]
        }
    }


def _doc_query(tenant_id: str, doc_id: str) -> dict[str, Any]:
    return {
        "bool": {
            "filter": [
                {"term": {"tenant_id": tenant_id}},
                {"term": {"doc_id": doc_id}},
            ]
        }
    }


def _check_by_query_response(body: dict[str, Any], op: str) -> None:
    if body.get("timed_out"):
        raise RuntimeError(f"OpenSearch {op} timed out")
    shards = body.get("_shards")
    if isinstance(shards, dict) and int(shards.get("failed", 0) or 0) > 0:
        raise RuntimeError(f"OpenSearch {op} reported shard failures: {shards.get('failed')}")
    if body.get("failures"):
        raise RuntimeError(f"OpenSearch {op} reported failures: {body['failures'][:3]}")
    if body.get("version_conflicts", 0) > 0:
        raise RuntimeError(f"OpenSearch {op} reported version conflicts: {body['version_conflicts']}")


class OpenSearchAdapter:
    """HTTP/REST adapter for OpenSearch using the bulk API and pre-filtered BM25 search."""

    def __init__(
        self,
        base_url: str,
        index: str = "hre_chunks",
        timeout_s: float = 10.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.index = index
        self._client = httpx.Client(base_url=self.base_url, timeout=timeout_s, transport=transport)

    def _verify_existing_mapping(self) -> None:
        resp = self._client.get(f"/{self.index}/_mapping")
        resp.raise_for_status()
        body = resp.json()
        index_meta = body.get(self.index) if isinstance(body, dict) else None
        props = ((index_meta or {}).get("mappings") or {}).get("properties") or {}
        for field in ("tenant_id", "doc_id", "acl_users", "acl_groups"):
            field_type = (props.get(field) or {}).get("type") if isinstance(props.get(field), dict) else None
            if field_type != "keyword":
                raise RuntimeError(
                    f"OpenSearch index {self.index!r} mapping mismatch: field {field!r} must be 'keyword', got {field_type!r}"
                )

    def ensure_index(self) -> None:
        head = self._client.head(f"/{self.index}")
        if head.status_code == 200:
            self._verify_existing_mapping()
            return
        resp = self._client.put(
            f"/{self.index}",
            json={
                "mappings": {
                    "properties": {
                        "tenant_id": {"type": "keyword"},
                        "doc_id": {"type": "keyword"},
                        "chunk_id": {"type": "keyword"},
                        "text": {"type": "text"},
                        "acl_users": {"type": "keyword"},
                        "acl_groups": {"type": "keyword"},
                    }
                }
            },
        )
        if resp.status_code == 400:
            err_type = ""
            try:
                err_obj = resp.json().get("error")
                err_type = str(err_obj.get("type", "")) if isinstance(err_obj, dict) else ""
            except ValueError:
                err_type = ""
            if err_type != "resource_already_exists_exception":
                raise RuntimeError(f"OpenSearch index creation failed with HTTP 400 ({err_type or 'unknown'})")
        elif resp.status_code not in (200, 201):
            resp.raise_for_status()

    def upsert_chunks(self, chunks: Sequence[Chunk], batch_size: int = 256) -> None:
        if not chunks:
            return
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            lines: list[str] = []
            for c in batch:
                lines.append(json.dumps({"index": {"_index": self.index, "_id": doc_key(c.tenant_id, c.chunk_id)}}))
                lines.append(
                    json.dumps(
                        {
                            "tenant_id": c.tenant_id,
                            "doc_id": c.doc_id,
                            "chunk_id": c.chunk_id,
                            "text": c.text,
                            "acl_users": sorted(c.acl_users),
                            "acl_groups": sorted(c.acl_groups),
                        }
                    )
                )
            payload = "\n".join(lines) + "\n"
            resp = self._client.post(
                "/_bulk",
                params={"refresh": "wait_for"},
                content=payload.encode("utf-8"),
                headers={"content-type": "application/x-ndjson"},
            )
            resp.raise_for_status()
            body = resp.json()
            if body.get("errors"):
                raise RuntimeError(f"OpenSearch bulk indexing reported errors: {body.get('items', [])[:3]}")

    def delete_doc(self, tenant_id: str, doc_id: str) -> None:
        resp = self._client.post(
            f"/{self.index}/_delete_by_query",
            params={"refresh": "true"},
            json={"query": _doc_query(tenant_id, doc_id)},
        )
        if resp.status_code != 404:
            resp.raise_for_status()
            _check_by_query_response(resp.json(), "delete_by_query")

    def set_acl(
        self,
        tenant_id: str,
        doc_id: str,
        acl_users: Iterable[str],
        acl_groups: Iterable[str],
    ) -> None:
        resp = self._client.post(
            f"/{self.index}/_update_by_query",
            params={"refresh": "true", "conflicts": "proceed"},
            json={
                "query": _doc_query(tenant_id, doc_id),
                "script": {
                    "source": "ctx._source.acl_users = params.users; ctx._source.acl_groups = params.groups;",
                    "lang": "painless",
                    "params": {"users": sorted(acl_users), "groups": sorted(acl_groups)},
                },
            },
        )
        if resp.status_code >= 400:
            detail = resp.text.strip()
            raise RuntimeError(
                f"OpenSearch update_by_query failed with HTTP {resp.status_code}"
                + (f": {detail}" if detail else "")
            )
        _check_by_query_response(resp.json(), "update_by_query")

    def search(self, identity: Identity, query_terms: Sequence[str], k: int) -> list[tuple[Chunk, float]]:
        if not query_terms or k <= 0:
            return []
        query_text = " ".join(query_terms)
        resp = self._client.post(
            f"/{self.index}/_search",
            json={
                "size": k,
                "query": {
                    "bool": {
                        "must": [{"match": {"text": {"query": query_text}}}],
                        "filter": [acl_bool_filter(identity)],
                    }
                },
            },
        )
        resp.raise_for_status()
        body = resp.json()
        if body.get("timed_out"):
            raise RuntimeError("OpenSearch search timed out")
        shards = body.get("_shards")
        if isinstance(shards, dict) and int(shards.get("failed", 0) or 0) > 0:
            raise RuntimeError(f"OpenSearch search reported shard failures: {shards.get('failed')}")
        raw_hits = (body.get("hits") or {}).get("hits") or []
        out: list[tuple[Chunk, float]] = []
        for item in raw_hits:
            score = float(item.get("_score") or 0.0)
            if not math.isfinite(score) or score <= 0.0:
                continue
            src = item.get("_source") or {}
            text = str(src["text"])
            tokens = tokenize(text)
            chunk = Chunk(
                tenant_id=str(src["tenant_id"]),
                doc_id=str(src["doc_id"]),
                chunk_id=str(src["chunk_id"]),
                text=text,
                acl_users=frozenset(src.get("acl_users") or ()),
                acl_groups=frozenset(src.get("acl_groups") or ()),
                vector=np.empty(0, dtype=np.float32),
                tf=Counter(tokens),
                length=len(tokens),
                terms=frozenset(tokens),
            )
            out.append((chunk, score))
        return out

    def close(self) -> None:
        self._client.close()
