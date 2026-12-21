"""Selectivity study: what does filtered vector search cost as the readable set shrinks?

The world has one tenant. Documents get a random global order. At selectivity level f, a query's identity may read
the first round(f * N) documents of that order plus the documents relevant to that query, so relevant documents
are always readable and recall differences come from the search strategy, not from permissions removing answers.

The prefixes are nested, so a single collection serves every level. Documents carry few groups: one per level
whose prefix contains them, and `rel:<qid>` for each query they are relevant to.

`permitted` reads the ground-truth sets, not the group metadata, so a mistake in assigning groups cannot hide
itself in the leak check. The readable set is uncorrelated with the query (a random prefix), which is the standard
filtered-ANN setting. A filter correlated with the query would be harder and is not covered here.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from eval.datasets import Dataset
from security.auth import Identity

OUTSIDER_GROUP = "nobody"
INTRUDER_TENANT = "other"


def level_group(level: float) -> str:
    return f"sel{level * 100:g}"


def rel_group(qid: str) -> str:
    return f"rel:{qid}"


@dataclass(frozen=True)
class SelectivityWorld:
    tenant: str
    levels: tuple[float, ...]
    n_docs: int
    rank: dict[str, int]  # doc id -> position in the global random order
    prefix_size: dict[float, int]  # level -> number of documents in its prefix
    relevant: dict[str, frozenset[str]]  # query id -> documents relevant to it
    groups_of_doc: dict[str, frozenset[str]]

    def prefix_docs(self, level: float) -> frozenset[str]:
        limit = self.prefix_size[level]
        return frozenset(d for d, r in self.rank.items() if r < limit)

    def identity(self, level: float, qid: str) -> Identity:
        return Identity(self.tenant, f"user-{qid}", frozenset({level_group(level), rel_group(qid)}))

    def intruder(self, level: float, qid: str) -> Identity:
        """Holds the right groups but belongs to another tenant."""
        return Identity(INTRUDER_TENANT, f"intruder-{qid}", frozenset({level_group(level), rel_group(qid)}))

    def outsider(self) -> Identity:
        """Same tenant, holds no group any document carries."""
        return Identity(self.tenant, "outsider", frozenset({OUTSIDER_GROUP}))

    def permitted(self, level: float, qid: str, doc_id: str) -> bool:
        return self.rank[doc_id] < self.prefix_size[level] or doc_id in self.relevant[qid]

    def selectivity(self, level: float, qid: str) -> float:
        extra = sum(self.rank[d] >= self.prefix_size[level] for d in self.relevant[qid])
        return (self.prefix_size[level] + extra) / self.n_docs


def build_selectivity_world(
    dataset: Dataset, levels: Sequence[float], seed: int = 13, tenant: str = "sel"
) -> SelectivityWorld:
    if not levels or any(not 0 < f <= 1 for f in levels):
        raise ValueError("levels must be fractions in (0, 1]")
    doc_ids = sorted(dataset.docs)
    n = len(doc_ids)
    order = np.random.default_rng(seed).permutation(n)
    rank = {doc_ids[int(i)]: pos for pos, i in enumerate(order)}
    prefix_size = {f: max(1, round(f * n)) for f in levels}
    relevant = {
        qid: frozenset(d for d, gain in gains.items() if gain > 0 and d in dataset.docs)
        for qid, gains in dataset.qrels.items()
    }

    groups: dict[str, set[str]] = {d: set() for d in doc_ids}
    for doc_id in doc_ids:
        for f in levels:
            if rank[doc_id] < prefix_size[f]:
                groups[doc_id].add(level_group(f))
    for qid, docs in relevant.items():
        for doc_id in docs:
            groups[doc_id].add(rel_group(qid))

    return SelectivityWorld(
        tenant=tenant,
        levels=tuple(levels),
        n_docs=n,
        rank=rank,
        prefix_size=prefix_size,
        relevant=relevant,
        groups_of_doc={d: frozenset(g) for d, g in groups.items()},
    )
