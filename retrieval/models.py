"""Plain data types shared across retrieval."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True, eq=False)
class Chunk:
    tenant_id: str
    doc_id: str
    chunk_id: str
    text: str
    acl_users: frozenset[str]
    acl_groups: frozenset[str]
    vector: np.ndarray
    tf: Counter[str]
    length: int
    terms: frozenset[str]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
