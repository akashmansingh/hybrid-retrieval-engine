"""In-memory chunk store, partitioned by tenant. Swappable for Qdrant/OpenSearch later (stage 14)."""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable
from dataclasses import replace

from ingest.chunker import chunk_text
from retrieval.embed import Embedder
from retrieval.fast_store_adapter import FastTenantStore, StoredChunkRecord
from retrieval.models import Chunk
from retrieval.text import tokenize
from security.acl import can_read
from security.auth import Identity
from security.filters import pre_filter


class QuotaExceeded(Exception):
    """A tenant tried to store more chunks than its quota allows."""


class ChunkStore:
    def __init__(
        self,
        embedder: Embedder,
        chunk_words: int = 120,
        chunk_overlap: int = 20,
        max_chunks_per_tenant: int | None = None,
    ) -> None:
        self.embedder = embedder
        self._max_chunks = max_chunks_per_tenant
        self._chunk_words = chunk_words
        self._chunk_overlap = chunk_overlap
        self._tenants: dict[str, dict[str, list[Chunk]]] = {}
        self._fast_stores: dict[str, FastTenantStore] = {}
        self._versions: dict[str, int] = {}
        self._counts: dict[str, int] = {}  # chunks per tenant, kept in step with _tenants under the lock
        self._lock = threading.RLock()

    def upsert(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        acl_users: Iterable[str] = (),
        acl_groups: Iterable[str] = (),
    ) -> int:
        """Replace a document completely. Visible to searches as soon as this returns."""
        pieces = chunk_text(text, self._chunk_words, self._chunk_overlap)
        if not pieces:
            raise ValueError("document has no text")
        self._check_quota(tenant_id, doc_id, len(pieces))  # cheap early refusal, before paying for embeddings
        vectors = self.embedder.embed(pieces)  # slow part runs outside the lock
        users, groups = frozenset(acl_users), frozenset(acl_groups)
        chunks = []
        for i, (piece, vec) in enumerate(zip(pieces, vectors)):
            tokens = tokenize(piece)
            chunks.append(
                Chunk(
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    chunk_id=f"{doc_id}#{i}",
                    text=piece,
                    acl_users=users,
                    acl_groups=groups,
                    vector=vec,
                    tf=Counter(tokens),
                    length=len(tokens),
                    terms=frozenset(tokens),
                )
            )
        with self._lock:
            self._check_quota(tenant_id, doc_id, len(chunks))  # authoritative check at commit time
            docs = self._tenants.setdefault(tenant_id, {})
            self._counts[tenant_id] = self._counts.get(tenant_id, 0) - len(docs.get(doc_id, ())) + len(chunks)
            docs[doc_id] = chunks
            fast = self._fast_stores.setdefault(tenant_id, FastTenantStore(tenant_id))
            fast.upsert_document(
                doc_id,
                [
                    StoredChunkRecord(
                        chunk_id=c.chunk_id,
                        doc_id=c.doc_id,
                        tenant_id=c.tenant_id,
                        text=c.text,
                        embedding=c.vector,
                        acl_users=c.acl_users,
                        acl_groups=c.acl_groups,
                    )
                    for c in chunks
                ],
            )
            self._bump(tenant_id)
        return len(chunks)

    def _check_quota(self, tenant_id: str, doc_id: str, new_chunks: int) -> None:
        if self._max_chunks is None:
            return
        with self._lock:
            replaced = len(self._tenants.get(tenant_id, {}).get(doc_id, ()))
            total_after = self._counts.get(tenant_id, 0) - replaced + new_chunks
        if total_after > self._max_chunks:
            raise QuotaExceeded(f"tenant storage quota of {self._max_chunks} chunks exceeded")

    def delete(self, tenant_id: str, doc_id: str) -> bool:
        with self._lock:
            removed = self._tenants.get(tenant_id, {}).pop(doc_id, None)
            if removed is not None:
                self._counts[tenant_id] -= len(removed)
                if tenant_id in self._fast_stores:
                    self._fast_stores[tenant_id].delete_document(doc_id)
                self._bump(tenant_id)
            return removed is not None

    def set_acl(
        self, tenant_id: str, doc_id: str, acl_users: Iterable[str], acl_groups: Iterable[str]
    ) -> bool:
        users, groups = frozenset(acl_users), frozenset(acl_groups)
        with self._lock:
            chunks = self._tenants.get(tenant_id, {}).get(doc_id)
            if chunks is None:
                return False
            self._tenants[tenant_id][doc_id] = [
                replace(c, acl_users=users, acl_groups=groups) for c in chunks
            ]
            if tenant_id in self._fast_stores:
                self._fast_stores[tenant_id].update_document_acl(doc_id, acl_users=users, acl_groups=groups)
            self._bump(tenant_id)
            return True

    def readable_now(self, identity: Identity, chunk: Chunk) -> bool:
        """Is this exact chunk still stored, unchanged, and readable by the identity right now?

        Unlike `visible`, this reads live state rather than a snapshot, so a revocation, deletion or
        re-ingest that happened after retrieval started is honoured. It is the check to use immediately
        before returning results or handing text to a model.
        """
        with self._lock:
            stored = self._tenants.get(chunk.tenant_id, {}).get(chunk.doc_id, ())
            live = next((c for c in stored if c.chunk_id == chunk.chunk_id), None)
        return (
            live is not None
            and live.text == chunk.text
            and can_read(identity, live.tenant_id, live.acl_users, live.acl_groups)
        )

    def chunk_count(self, tenant_id: str) -> int:
        with self._lock:
            return self._counts.get(tenant_id, 0)

    def version(self, tenant_id: str) -> int:
        with self._lock:
            return self._versions.get(tenant_id, 0)

    def list_documents(self, tenant_id: str) -> list[dict[str, object]]:
        with self._lock:
            docs = self._tenants.get(tenant_id, {})
            out: list[dict[str, object]] = []
            for doc_id in sorted(docs):
                chunks = docs[doc_id]
                if not chunks:
                    continue
                first = chunks[0]
                out.append(
                    {
                        "doc_id": doc_id,
                        "acl_groups": sorted(first.acl_groups),
                        "acl_users": sorted(first.acl_users),
                        "chunk_count": len(chunks),
                    }
                )
            return out

    def visible(self, identity: Identity) -> list[Chunk]:
        """The pre-filter: this tenant's chunks that this identity may read, in a stable order."""
        with self._lock:
            docs = self._tenants.get(identity.tenant_id, {})
            snapshot = [c for doc_id in sorted(docs) for c in docs[doc_id]]
        return pre_filter(identity, snapshot)

    def _bump(self, tenant_id: str) -> None:
        self._versions[tenant_id] = self._versions.get(tenant_id, 0) + 1
