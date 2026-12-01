"""Dual-index coordinator for Qdrant (dense) and OpenSearch (lexical) backends.

Treats dual indexing as a consistency problem:
- Tracks per-document versions and dual-write job state.
- Does not declare a document searchable until both indexes are verified.
- Keeps failed jobs retryable via `retry_pending()`.
- Fails closed on permission revocations and deletions while updates propagate.
"""

from __future__ import annotations

import threading
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import Protocol

import numpy as np

from ingest.chunker import chunk_text
from retrieval.embed import Embedder
from retrieval.models import Chunk
from retrieval.store import QuotaExceeded
from retrieval.text import tokenize
from security.acl import can_read
from security.auth import Identity


class SyncError(Exception):
    """Raised when a dual-write operation could not be verified across both indexes."""


class VectorBackend(Protocol):
    def upsert_chunks(self, chunks: Sequence[Chunk]) -> None: ...
    def delete_doc(self, tenant_id: str, doc_id: str) -> None: ...
    def set_acl(self, tenant_id: str, doc_id: str, acl_users: Iterable[str], acl_groups: Iterable[str]) -> None: ...
    def search(self, identity: Identity, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]: ...


class LexicalBackend(Protocol):
    def upsert_chunks(self, chunks: Sequence[Chunk]) -> None: ...
    def delete_doc(self, tenant_id: str, doc_id: str) -> None: ...
    def set_acl(self, tenant_id: str, doc_id: str, acl_users: Iterable[str], acl_groups: Iterable[str]) -> None: ...
    def search(self, identity: Identity, query_terms: Sequence[str], k: int) -> list[tuple[Chunk, float]]: ...


@dataclass
class SyncJob:
    op: str  # "upsert" | "delete" | "set_acl"
    tenant_id: str
    doc_id: str
    version: int
    chunks: tuple[Chunk, ...] = ()
    acl_users: frozenset[str] = frozenset()
    acl_groups: frozenset[str] = frozenset()
    vector_ok: bool = False
    lexical_ok: bool = False
    attempts: int = 0
    last_error: str | None = None

    @property
    def verified(self) -> bool:
        return self.vector_ok and self.lexical_ok


@dataclass
class _DocState:
    tenant_id: str
    doc_id: str
    version: int = 0
    verified_version: int = 0
    acl_users: frozenset[str] = frozenset()
    acl_groups: frozenset[str] = frozenset()
    chunk_ids: frozenset[str] = frozenset()
    deleted: bool = False
    revoked_pending: bool = False


class IndexCoordinator:
    """Coordinates dual writes, version tracking, verification, retries, and fail-closed ACLs."""

    def __init__(
        self,
        embedder: Embedder,
        vector_backend: VectorBackend,
        lexical_backend: LexicalBackend,
        chunk_words: int = 120,
        chunk_overlap: int = 20,
        max_chunks_per_tenant: int | None = None,
    ) -> None:
        self.embedder = embedder
        self.vector_backend = vector_backend
        self.lexical_backend = lexical_backend
        self._chunk_words = chunk_words
        self._chunk_overlap = chunk_overlap
        self._max_chunks = max_chunks_per_tenant
        self._docs: dict[tuple[str, str], _DocState] = {}
        self._tenant_versions: dict[str, int] = {}
        self._counts: dict[str, int] = {}
        self._pending: list[SyncJob] = []
        self._lock = threading.RLock()

    def upsert(
        self,
        tenant_id: str,
        doc_id: str,
        text: str,
        acl_users: Iterable[str] = (),
        acl_groups: Iterable[str] = (),
    ) -> int:
        pieces = chunk_text(text, self._chunk_words, self._chunk_overlap)
        if not pieces:
            raise ValueError("document has no text")
        self._check_quota(tenant_id, doc_id, len(pieces))
        vectors = self.embedder.embed(pieces)
        users, groups = frozenset(acl_users), frozenset(acl_groups)
        chunks = tuple(
            Chunk(
                tenant_id=tenant_id,
                doc_id=doc_id,
                chunk_id=f"{doc_id}#{i}",
                text=piece,
                acl_users=users,
                acl_groups=groups,
                vector=vec,
                tf=Counter(tokens := tokenize(piece)),
                length=len(tokens),
                terms=frozenset(tokens),
            )
            for i, (piece, vec) in enumerate(zip(pieces, vectors))
        )

        with self._lock:
            self._check_quota(tenant_id, doc_id, len(chunks))
            key = (tenant_id, doc_id)
            prev = self._docs.get(key)
            prev_count = len(prev.chunk_ids) if prev and not prev.deleted else 0
            version = (prev.version if prev else 0) + 1
            self._docs[key] = _DocState(
                tenant_id=tenant_id,
                doc_id=doc_id,
                version=version,
                verified_version=0,
                acl_users=users,
                acl_groups=groups,
                chunk_ids=frozenset(c.chunk_id for c in chunks),
                deleted=False,
                revoked_pending=False,
            )
            self._counts[tenant_id] = self._counts.get(tenant_id, 0) - prev_count + len(chunks)
            self._bump(tenant_id)
            job = SyncJob(op="upsert", tenant_id=tenant_id, doc_id=doc_id, version=version, chunks=chunks)

        self._run_or_queue(job)
        return len(chunks)

    def delete(self, tenant_id: str, doc_id: str) -> bool:
        with self._lock:
            state = self._docs.get((tenant_id, doc_id))
            if state is None or state.deleted:
                return False
            version = state.version + 1
            self._counts[tenant_id] = max(0, self._counts.get(tenant_id, 0) - len(state.chunk_ids))
            state.version = version
            state.deleted = True
            state.revoked_pending = True
            self._bump(tenant_id)
            job = SyncJob(op="delete", tenant_id=tenant_id, doc_id=doc_id, version=version)

        self._run_or_queue(job)
        return True

    def set_acl(
        self,
        tenant_id: str,
        doc_id: str,
        acl_users: Iterable[str],
        acl_groups: Iterable[str],
    ) -> bool:
        users, groups = frozenset(acl_users), frozenset(acl_groups)
        with self._lock:
            state = self._docs.get((tenant_id, doc_id))
            if state is None or state.deleted:
                return False
            version = state.version + 1
            state.version = version
            state.acl_users = users
            state.acl_groups = groups
            state.revoked_pending = True  # fail closed immediately while update propagates
            self._bump(tenant_id)
            job = SyncJob(
                op="set_acl",
                tenant_id=tenant_id,
                doc_id=doc_id,
                version=version,
                acl_users=users,
                acl_groups=groups,
            )

        self._run_or_queue(job)
        return True

    def _run_or_queue(self, job: SyncJob) -> None:
        self._execute_job(job)
        if not job.verified:
            with self._lock:
                self._pending.append(job)
            raise SyncError(f"{job.op} failed for {job.tenant_id}/{job.doc_id}: {job.last_error}")

    def _execute_job(self, job: SyncJob) -> None:
        job.attempts += 1
        errors: list[str] = []
        if not job.vector_ok:
            try:
                if job.op == "upsert":
                    self.vector_backend.upsert_chunks(job.chunks)
                elif job.op == "delete":
                    self.vector_backend.delete_doc(job.tenant_id, job.doc_id)
                elif job.op == "set_acl":
                    self.vector_backend.set_acl(job.tenant_id, job.doc_id, job.acl_users, job.acl_groups)
                job.vector_ok = True
            except Exception as exc:  # noqa: BLE001 - retryable backend failure
                errors.append(f"vector:{exc}")

        if not job.lexical_ok:
            try:
                if job.op == "upsert":
                    self.lexical_backend.upsert_chunks(job.chunks)
                elif job.op == "delete":
                    self.lexical_backend.delete_doc(job.tenant_id, job.doc_id)
                elif job.op == "set_acl":
                    self.lexical_backend.set_acl(job.tenant_id, job.doc_id, job.acl_users, job.acl_groups)
                job.lexical_ok = True
            except Exception as exc:  # noqa: BLE001 - retryable backend failure
                errors.append(f"lexical:{exc}")

        job.last_error = "; ".join(errors) if errors else None
        if job.verified:
            with self._lock:
                state = self._docs.get((job.tenant_id, job.doc_id))
                if state is not None and state.version == job.version:
                    state.verified_version = job.version
                    state.revoked_pending = False
                    if job.op == "delete":
                        state.chunk_ids = frozenset()
                self._bump(job.tenant_id)

    def retry_pending(self) -> int:
        """Retry all unverified dual-write jobs. Returns the number of jobs verified in this pass."""
        with self._lock:
            jobs = list(self._pending)
        completed = 0
        still_pending: list[SyncJob] = []
        for job in jobs:
            self._execute_job(job)
            if job.verified:
                completed += 1
            else:
                still_pending.append(job)
        with self._lock:
            self._pending = still_pending
        return completed

    def pending_jobs(self) -> list[SyncJob]:
        with self._lock:
            return list(self._pending)

    def readable_now(self, identity: Identity, chunk: Chunk) -> bool:
        with self._lock:
            state = self._docs.get((chunk.tenant_id, chunk.doc_id))
            if state is None or state.deleted or state.revoked_pending:
                return False
            if state.verified_version != state.version:
                return False
            if chunk.chunk_id not in state.chunk_ids:
                return False
            return can_read(identity, state.tenant_id, state.acl_users, state.acl_groups)

    def search_dense(self, identity: Identity, query_vec: np.ndarray, k: int) -> list[tuple[Chunk, float]]:
        raw = self.vector_backend.search(identity, query_vec, k)
        return [(c, s) for c, s in raw if self.readable_now(identity, c)]

    def search_bm25(self, identity: Identity, query_terms: Sequence[str], k: int) -> list[tuple[Chunk, float]]:
        raw = self.lexical_backend.search(identity, query_terms, k)
        return [(c, s) for c, s in raw if self.readable_now(identity, c)]

    def chunk_count(self, tenant_id: str) -> int:
        with self._lock:
            return self._counts.get(tenant_id, 0)

    def version(self, tenant_id: str) -> int:
        with self._lock:
            return self._tenant_versions.get(tenant_id, 0)

    def _check_quota(self, tenant_id: str, doc_id: str, new_chunks: int) -> None:
        if self._max_chunks is None:
            return
        with self._lock:
            prev = self._docs.get((tenant_id, doc_id))
            replaced = len(prev.chunk_ids) if prev and not prev.deleted else 0
            total_after = self._counts.get(tenant_id, 0) - replaced + new_chunks
        if total_after > self._max_chunks:
            raise QuotaExceeded(f"tenant storage quota of {self._max_chunks} chunks exceeded")

    def _bump(self, tenant_id: str) -> None:
        self._tenant_versions[tenant_id] = self._tenant_versions.get(tenant_id, 0) + 1
