"""A synthetic multi-tenant world for evaluating the permission layer (ablation step A4).

Every document is assigned to one tenant and to a non-empty set of groups. Every query is asked by a user of
the tenant that owns its relevant document, holding a group that may read it. For each query there are also
two adversaries: an "intruder", a user of a different tenant who holds every group (tests tenant isolation),
and an "outsider", a user of the same tenant who holds no group (tests document ACLs inside a tenant).

`permitted` is a deliberately independent re-implementation of the access rule (it reads the ground-truth
assignment, not the pipeline's chunk metadata), so a bug in the pipeline cannot hide itself in the leak check.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eval.datasets import Dataset
from security.auth import Identity


@dataclass(frozen=True)
class TenantWorld:
    tenant_of_doc: dict[str, str]
    groups_of_doc: dict[str, frozenset[str]]
    query_identity: dict[str, Identity]
    intruder_identity: dict[str, Identity]
    outsider_identity: dict[str, Identity]
    qrels: dict[str, dict[str, float]]  # relevant docs the asking user is actually allowed to read

    def permitted(self, identity: Identity, doc_id: str) -> bool:
        return (
            self.tenant_of_doc.get(doc_id) == identity.tenant_id
            and bool(self.groups_of_doc.get(doc_id, frozenset()) & identity.groups)
        )


def build_tenant_world(dataset: Dataset, n_tenants: int = 3, n_groups: int = 4, seed: int = 0) -> TenantWorld:
    if n_tenants < 2 or n_groups < 1:
        raise ValueError("need at least 2 tenants and 1 group")
    rng = np.random.default_rng(seed)
    groups = [f"g{i}" for i in range(n_groups)]

    tenant_of_doc: dict[str, str] = {}
    groups_of_doc: dict[str, frozenset[str]] = {}
    for doc_id in sorted(dataset.docs):
        tenant_of_doc[doc_id] = f"tenant-{int(rng.integers(n_tenants))}"
        mask = rng.random(n_groups) < 0.5
        if not mask.any():
            mask[int(rng.integers(n_groups))] = True
        groups_of_doc[doc_id] = frozenset(g for g, on in zip(groups, mask) if on)

    query_identity: dict[str, Identity] = {}
    intruder_identity: dict[str, Identity] = {}
    outsider_identity: dict[str, Identity] = {}
    for qid in sorted(dataset.queries):
        rel_docs = sorted(dataset.qrels.get(qid, {}))
        if not rel_docs:
            raise ValueError(f"query {qid!r} has no relevant documents in qrels")
        anchor = rel_docs[0]
        tenant = tenant_of_doc[anchor]
        held = {sorted(groups_of_doc[anchor])[int(rng.integers(len(groups_of_doc[anchor])))]}
        if rng.random() < 0.3:
            held.add(groups[int(rng.integers(n_groups))])
        query_identity[qid] = Identity(tenant, f"user-{qid}", frozenset(held))
        other = f"tenant-{(int(tenant.split('-')[1]) + 1) % n_tenants}"
        intruder_identity[qid] = Identity(other, f"intruder-{qid}", frozenset(groups))
        outsider_identity[qid] = Identity(tenant, f"outsider-{qid}", frozenset())

    world = TenantWorld(tenant_of_doc, groups_of_doc, query_identity, intruder_identity, outsider_identity, {})
    qrels = {
        qid: {d: g for d, g in dataset.qrels[qid].items() if world.permitted(query_identity[qid], d)}
        for qid in dataset.queries
    }
    return TenantWorld(tenant_of_doc, groups_of_doc, query_identity, intruder_identity, outsider_identity, qrels)
