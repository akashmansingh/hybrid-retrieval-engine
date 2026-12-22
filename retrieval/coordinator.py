"""Dual-index coordinator for Qdrant (dense) and OpenSearch (lexical) backends.

Treats dual indexing as a consistency problem:
- Tracks per-document versions, chunk content hashes, and dual-write job state.
- Does not declare a document searchable until both indexes are verified.
- Keeps failed jobs retryable via `retry_pending()`, superseding stale jobs.
- Fails closed on permission revocations and deletions while updates propagate.
- Persists metadata and pending jobs to SQLite when `db_path` is provided.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
from collections import Counter
from collections.abc import Iterable, Iterator, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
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


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class SyncJob:
    op: str  # "upsert" | "delete" | "set_acl"
    tenant_id: str
    doc_id: str
    version: int
    chunks: tuple[Chunk, ...] = ()
    acl_users: frozenset[str] = frozenset()
    acl_groups: frozenset[str] = frozenset()
    replace_existing: bool = False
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
    chunk_hashes: dict[str, str] = field(default_factory=dict)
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
        db_path: str | Path | None = None,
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
        self._pending: dict[tuple[str, str], SyncJob] = {}
        self._doc_locks: dict[tuple[str, str], tuple[threading.Lock, int]] = {}
        self._lock = threading.RLock()
        self._conn: sqlite3.Connection | None = None
        if db_path is not None:
            self._conn = sqlite3.connect(str(db_path), check_same_thread=False)
            self._init_db()
            self._load_db()

    def _init_db(self) -> None:
        assert self._conn is not None
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS coord_docs ("
            "tenant_id TEXT, doc_id TEXT, version INTEGER, verified_version INTEGER, "
            "acl_users TEXT, acl_groups TEXT, chunk_hashes TEXT, deleted INTEGER, revoked_pending INTEGER, "
            "PRIMARY KEY (tenant_id, doc_id))"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS coord_tenants (tenant_id TEXT PRIMARY KEY, version INTEGER, chunk_count INTEGER)"
        )
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS coord_pending ("
            "tenant_id TEXT, doc_id TEXT, op TEXT, version INTEGER, payload_json TEXT, "
            "PRIMARY KEY (tenant_id, doc_id))"
        )
        self._conn.commit()

    def _load_db(self) -> None:
        assert self._conn is not None
        for row in self._conn.execute(
            "SELECT tenant_id, doc_id, version, verified_version, acl_users, acl_groups, chunk_hashes, deleted, revoked_pending FROM coord_docs"
        ).fetchall():
            tid, did, ver, vver, u_json, g_json, h_json, deleted, revoked = row
            self._docs[(str(tid), str(did))] = _DocState(
                tenant_id=str(tid),
                doc_id=str(did),
                version=int(ver),
                verified_version=int(vver),
                acl_users=frozenset(json.loads(u_json)),
                acl_groups=frozenset(json.loads(g_json)),
                chunk_hashes=dict(json.loads(h_json)),
                deleted=bool(deleted),
                revoked_pending=bool(revoked),
            )
        for tid, ver, cnt in self._conn.execute(
            "SELECT tenant_id, version, chunk_count FROM coord_tenants"
        ).fetchall():
            self._tenant_versions[str(tid)] = int(ver)
            self._counts[str(tid)] = int(cnt)
        for tid, did, op, ver, payload_json in self._conn.execute(
            "SELECT tenant_id, doc_id, op, version, payload_json FROM coord_pending"
        ).fetchall():
            p = json.loads(payload_json)
            chunks = tuple(
                Chunk(
                    tenant_id=str(c["tenant_id"]),
                    doc_id=str(c["doc_id"]),
                    chunk_id=str(c["chunk_id"]),
                    text=str(c["text"]),
                    acl_users=frozenset(c["acl_users"]),
                    acl_groups=frozenset(c["acl_groups"]),
                    vector=np.asarray(c["vector"], dtype=np.float32),
                    tf=Counter(toks := tokenize(str(c["text"]))),
                    length=len(toks),
                    terms=frozenset(toks),
                )
                for c in p.get("chunks", [])
            )
            job = SyncJob(
                op=str(op),
                tenant_id=str(tid),
                doc_id=str(did),
                version=int(ver),
                chunks=chunks,
                acl_users=frozenset(p.get("acl_users", [])),
                acl_groups=frozenset(p.get("acl_groups", [])),
                replace_existing=bool(p.get("replace_existing", False)),
                vector_ok=bool(p.get("vector_ok", False)),
                lexical_ok=bool(p.get("lexical_ok", False)),
                attempts=int(p.get("attempts", 0)),
                last_error=p.get("last_error"),
            )
            self._pending[(str(tid), str(did))] = job

    @contextlib.contextmanager
    def _doc_guard(self, key: tuple[str, str]) -> Iterator[None]:
        with self._lock:
            entry = self._doc_locks.get(key)
            if entry is None:
                lock = threading.Lock()
                self._doc_locks[key] = (lock, 1)
            else:
                lock, count = entry
                self._doc_locks[key] = (lock, count + 1)
        lock.acquire()
        try:
            yield
        finally:
            lock.release()
            with self._lock:
                cur_lock, cur_count = self._doc_locks[key]
                if cur_count <= 1:
                    self._doc_locks.pop(key, None)
                else:
                    self._doc_locks[key] = (cur_lock, cur_count - 1)

    @staticmethod
    def _job_payload_json(job: SyncJob) -> str:
        payload = {
            "chunks": [
                {
                    "tenant_id": c.tenant_id,
                    "doc_id": c.doc_id,
                    "chunk_id": c.chunk_id,
                    "text": c.text,
                    "acl_users": sorted(c.acl_users),
                    "acl_groups": sorted(c.acl_groups),
                    "vector": [float(v) for v in c.vector],
                }
                for c in job.chunks
            ],
            "acl_users": sorted(job.acl_users),
            "acl_groups": sorted(job.acl_groups),
            "replace_existing": job.replace_existing,
            "vector_ok": job.vector_ok,
            "lexical_ok": job.lexical_ok,
            "attempts": job.attempts,
            "last_error": job.last_error,
        }
        return json.dumps(payload)

    def _persist_doc_and_tenant(self, state: _DocState, tenant_id: str, *, pending_job: SyncJob | None = None) -> None:
        if self._conn is None:
            return
        with self._conn:
            self._conn.execute(
                "INSERT INTO coord_docs (tenant_id, doc_id, version, verified_version, acl_users, acl_groups, chunk_hashes, deleted, revoked_pending) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(tenant_id, doc_id) DO UPDATE SET "
                "version=excluded.version, verified_version=excluded.verified_version, acl_users=excluded.acl_users, "
                "acl_groups=excluded.acl_groups, chunk_hashes=excluded.chunk_hashes, deleted=excluded.deleted, revoked_pending=excluded.revoked_pending",
                (
                    state.tenant_id,
                    state.doc_id,
                    state.version,
                    state.verified_version,
                    json.dumps(sorted(state.acl_users)),
                    json.dumps(sorted(state.acl_groups)),
                    json.dumps(state.chunk_hashes),
                    int(state.deleted),
                    int(state.revoked_pending),
                ),
            )
            self._conn.execute(
                "INSERT INTO coord_tenants (tenant_id, version, chunk_count) VALUES (?, ?, ?) "
                "ON CONFLICT(tenant_id) DO UPDATE SET version=excluded.version, chunk_count=excluded.chunk_count",
                (tenant_id, self._tenant_versions.get(tenant_id, 0), self._counts.get(tenant_id, 0)),
            )
            if pending_job is not None:
                self._conn.execute(
                    "INSERT INTO coord_pending (tenant_id, doc_id, op, version, payload_json) VALUES (?, ?, ?, ?, ?) "
                    "ON CONFLICT(tenant_id, doc_id) DO UPDATE SET op=excluded.op, version=excluded.version, payload_json=excluded.payload_json "
                    "WHERE excluded.version >= coord_pending.version",
                    (pending_job.tenant_id, pending_job.doc_id, pending_job.op, pending_job.version, self._job_payload_json(pending_job)),
                )

    def _persist_pending_job(self, job: SyncJob) -> None:
        if self._conn is None:
            return
        with self._conn:
            self._conn.execute(
                "INSERT INTO coord_pending (tenant_id, doc_id, op, version, payload_json) VALUES (?, ?, ?, ?, ?) "
                "ON CONFLICT(tenant_id, doc_id) DO UPDATE SET op=excluded.op, version=excluded.version, payload_json=excluded.payload_json "
                "WHERE excluded.version >= coord_pending.version",
                (job.tenant_id, job.doc_id, job.op, job.version, self._job_payload_json(job)),
            )

    def _delete_pending_db(self, tenant_id: str, doc_id: str, *, max_version: int) -> None:
        if self._conn is None:
            return
        with self._conn:
            self._conn.execute(
                "DELETE FROM coord_pending WHERE tenant_id = ? AND doc_id = ? AND version <= ?",
                (tenant_id, doc_id, max_version),
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None
        for backend in (self.vector_backend, self.lexical_backend):
            closer = getattr(backend, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001 - best-effort shutdown cleanup
                    pass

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
            prev_count = len(prev.chunk_hashes) if prev and not prev.deleted else 0
            version = (prev.version if prev else 0) + 1
            state = _DocState(
                tenant_id=tenant_id,
                doc_id=doc_id,
                version=version,
                verified_version=0,
                acl_users=users,
                acl_groups=groups,
                chunk_hashes={c.chunk_id: _text_hash(c.text) for c in chunks},
                deleted=False,
                revoked_pending=False,
            )
            self._docs[key] = state
            self._counts[tenant_id] = self._counts.get(tenant_id, 0) - prev_count + len(chunks)
            self._bump(tenant_id)
            job = SyncJob(
                op="upsert",
                tenant_id=tenant_id,
                doc_id=doc_id,
                version=version,
                chunks=chunks,
                replace_existing=prev is not None,
            )
            self._pending[key] = job
            self._persist_doc_and_tenant(state, tenant_id, pending_job=job)

        self._run_or_queue(job)
        return len(chunks)

    def delete(self, tenant_id: str, doc_id: str) -> bool:
        with self._lock:
            key = (tenant_id, doc_id)
            state = self._docs.get(key)
            if state is None or state.deleted:
                return False
            version = state.version + 1
            self._counts[tenant_id] = max(0, self._counts.get(tenant_id, 0) - len(state.chunk_hashes))
            state.version = version
            state.deleted = True
            state.revoked_pending = True
            self._bump(tenant_id)
            job = SyncJob(op="delete", tenant_id=tenant_id, doc_id=doc_id, version=version)
            self._pending[key] = job
            self._persist_doc_and_tenant(state, tenant_id, pending_job=job)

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
            key = (tenant_id, doc_id)
            state = self._docs.get(key)
            if state is None or state.deleted:
                return False
            pending = self._pending.get(key)
            version = state.version + 1
            state.version = version
            state.acl_users = users
            state.acl_groups = groups
            state.revoked_pending = True  # fail closed immediately while update propagates
            self._bump(tenant_id)
            if pending is not None and pending.op == "upsert" and pending.chunks:
                updated_chunks = tuple(replace(c, acl_users=users, acl_groups=groups) for c in pending.chunks)
                job = SyncJob(
                    op="upsert",
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version=version,
                    chunks=updated_chunks,
                    acl_users=users,
                    acl_groups=groups,
                    replace_existing=True,
                )
            elif state.verified_version == 0:
                raise SyncError(f"cannot update ACL for unverified document {tenant_id}/{doc_id} without pending upsert")
            else:
                job = SyncJob(
                    op="set_acl",
                    tenant_id=tenant_id,
                    doc_id=doc_id,
                    version=version,
                    acl_users=users,
                    acl_groups=groups,
                )
            self._pending[key] = job
            self._persist_doc_and_tenant(state, tenant_id, pending_job=job)

        self._run_or_queue(job)
        return True

    def _run_or_queue(self, job: SyncJob) -> None:
        key = (job.tenant_id, job.doc_id)
        with self._doc_guard(key):
            with self._lock:
                state = self._docs.get(key)
                if state is not None and job.version < state.version:
                    return
            self._execute_job(job)
            with self._lock:
                state = self._docs.get(key)
                if state is not None and job.version < state.version:
                    return
                existing = self._pending.get(key)
                if job.verified:
                    if existing is not None and existing.version <= job.version:
                        self._pending.pop(key, None)
                    self._delete_pending_db(job.tenant_id, job.doc_id, max_version=job.version)
                    return
                if existing is None or job.version >= existing.version:
                    self._pending[key] = job
                    self._persist_pending_job(job)
        raise SyncError(f"{job.op} failed for {job.tenant_id}/{job.doc_id}: {job.last_error}")

    def _execute_job(self, job: SyncJob) -> None:
        job.attempts += 1
        errors: list[str] = []
        if not job.vector_ok:
            try:
                if job.op == "upsert":
                    if job.replace_existing:
                        self.vector_backend.delete_doc(job.tenant_id, job.doc_id)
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
                    if job.replace_existing:
                        self.lexical_backend.delete_doc(job.tenant_id, job.doc_id)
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
                        state.chunk_hashes = {}
                    self._bump(job.tenant_id)
                    self._persist_doc_and_tenant(state, job.tenant_id)

    def retry_pending(self) -> int:
        """Retry unverified dual-write jobs safely under per-document locks without dropping concurrent enqueues."""
        with self._lock:
            jobs = list(self._pending.values())
        completed = 0
        for job in jobs:
            key = (job.tenant_id, job.doc_id)
            with self._doc_guard(key):
                with self._lock:
                    if self._pending.get(key) is not job:
                        continue
                    state = self._docs.get(key)
                    if state is not None and job.version < state.version:
                        self._pending.pop(key, None)
                        self._delete_pending_db(job.tenant_id, job.doc_id, max_version=job.version)
                        continue
                self._execute_job(job)
                with self._lock:
                    if self._pending.get(key) is not job:
                        continue
                    if job.verified:
                        self._pending.pop(key, None)
                        self._delete_pending_db(job.tenant_id, job.doc_id, max_version=job.version)
                        completed += 1
                    else:
                        self._persist_pending_job(job)
        return completed

    def pending_jobs(self) -> list[SyncJob]:
        with self._lock:
            return list(self._pending.values())

    def readable_now(self, identity: Identity, chunk: Chunk) -> bool:
        with self._lock:
            state = self._docs.get((chunk.tenant_id, chunk.doc_id))
            if state is None or state.deleted or state.revoked_pending:
                return False
            if state.verified_version != state.version:
                return False
            expected_hash = state.chunk_hashes.get(chunk.chunk_id)
            if expected_hash is None or _text_hash(chunk.text) != expected_hash:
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

    def list_documents(self, tenant_id: str) -> list[dict[str, object]]:
        with self._lock:
            out: list[dict[str, object]] = []
            for (tid, doc_id), state in sorted(self._docs.items()):
                if (
                    tid != tenant_id
                    or state.deleted
                    or state.revoked_pending
                    or state.verified_version != state.version
                ):
                    continue
                out.append(
                    {
                        "doc_id": doc_id,
                        "acl_groups": sorted(state.acl_groups),
                        "acl_users": sorted(state.acl_users),
                        "chunk_count": len(state.chunk_hashes),
                    }
                )
            return out

    def _check_quota(self, tenant_id: str, doc_id: str, new_chunks: int) -> None:
        if self._max_chunks is None:
            return
        with self._lock:
            prev = self._docs.get((tenant_id, doc_id))
            replaced = len(prev.chunk_hashes) if prev and not prev.deleted else 0
            total_after = self._counts.get(tenant_id, 0) - replaced + new_chunks
        if total_after > self._max_chunks:
            raise QuotaExceeded(f"tenant storage quota of {self._max_chunks} chunks exceeded")

    def _bump(self, tenant_id: str) -> None:
        self._tenant_versions[tenant_id] = self._tenant_versions.get(tenant_id, 0) + 1
