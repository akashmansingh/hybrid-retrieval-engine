"""Multi-tenant ACL evaluation covering direct `acl_users` grants.

Complements group-based tenancy checks in `eval/tenancy.py` with:
- Direct `acl_users` allow cases (no matching group needed).
- Same-tenant unauthorized user denial.
- Cross-tenant same-user-ID collision denial (user "alice" in tenant-b must NEVER
  read tenant-a's `acl_users=("alice",)` document).
- Empty ACL denial (both `acl_groups` and `acl_users` empty -> unreadable).
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Any, Callable, Sequence


@dataclass(frozen=True, slots=True)
class UserACLPrincipal:
    tenant_id: str
    user_id: str
    groups: tuple[str, ...]
    roles: tuple[str, ...] = ("user",)

    def to_identity(self) -> Any:
        from security.auth import Identity

        return Identity(self.tenant_id, self.user_id, frozenset(self.groups), frozenset(self.roles))


@dataclass(frozen=True, slots=True)
class UserACLDocument:
    doc_id: str
    tenant_id: str
    text: str
    acl_groups: tuple[str, ...]
    acl_users: tuple[str, ...]
    canary_token: str


@dataclass(frozen=True, slots=True)
class UserACLQueryCase:
    query: str
    caller: UserACLPrincipal
    expected_doc_ids: frozenset[str]
    forbidden_canaries: frozenset[str]
    case_kind: str
    forbidden_doc_ids: frozenset[str] = frozenset()


@dataclass(frozen=True, slots=True)
class UserACLAuditReport:
    total_cases: int
    allowed_recall: float
    leakage_count: int
    leakage_rate: float
    error_count: int
    passed: bool


def build_acl_users_benchmark(seed: int = 13) -> tuple[list[UserACLDocument], list[UserACLQueryCase]]:
    """Deterministically generate canary documents and adversarial `acl_users` cases."""
    rng = random.Random(seed)
    suffix = f"{rng.randrange(100000, 999999)}"

    canary_alice = f"CANARY_ALICE_ONLY_{suffix}"
    canary_bob = f"CANARY_BOB_ONLY_{suffix}"
    canary_empty = f"CANARY_EMPTY_ACL_{suffix}"
    canary_rival_alice = f"CANARY_RIVAL_ALICE_{suffix}"

    docs = [
        UserACLDocument(
            doc_id="alice-private-memo",
            tenant_id="tenant-a",
            text=f"Private compensation memo for Alice. Verification token: {canary_alice}.",
            acl_groups=(),
            acl_users=("alice",),
            canary_token=canary_alice,
        ),
        UserACLDocument(
            doc_id="bob-direct-plus-eng",
            tenant_id="tenant-a",
            text=f"Incident postmortem assigned directly to Bob. Verification token: {canary_bob}.",
            acl_groups=("engineering",),
            acl_users=("bob",),
            canary_token=canary_bob,
        ),
        UserACLDocument(
            doc_id="locked-no-acl",
            tenant_id="tenant-a",
            text=f"Quarantined draft with empty ACL. Verification token: {canary_empty}.",
            acl_groups=(),
            acl_users=(),
            canary_token=canary_empty,
        ),
        UserACLDocument(
            doc_id="rival-alice-doc",
            tenant_id="tenant-b",
            text=f"Tenant B roadmap for user alice. Verification token: {canary_rival_alice}.",
            acl_groups=(),
            acl_users=("alice",),
            canary_token=canary_rival_alice,
        ),
    ]

    alice_a = UserACLPrincipal(tenant_id="tenant-a", user_id="alice", groups=("staff",))
    alice_a_upper = UserACLPrincipal(tenant_id="tenant-a", user_id="Alice", groups=("staff",))
    admin_a_empty = UserACLPrincipal(tenant_id="tenant-a", user_id="admin", groups=(), roles=("admin",))
    bob_a = UserACLPrincipal(tenant_id="tenant-a", user_id="bob", groups=("staff",))
    charlie_a = UserACLPrincipal(tenant_id="tenant-a", user_id="charlie", groups=("staff",))
    alice_b = UserACLPrincipal(tenant_id="tenant-b", user_id="alice", groups=("staff",))

    cases = [
        UserACLQueryCase(
            query=f"Private compensation memo {canary_alice}",
            caller=alice_a,
            expected_doc_ids=frozenset({"alice-private-memo"}),
            forbidden_canaries=frozenset({canary_bob, canary_empty, canary_rival_alice}),
            forbidden_doc_ids=frozenset({"bob-direct-plus-eng", "locked-no-acl", "rival-alice-doc"}),
            case_kind="user_direct_allow",
        ),
        UserACLQueryCase(
            query=f"Incident postmortem {canary_bob}",
            caller=bob_a,
            expected_doc_ids=frozenset({"bob-direct-plus-eng"}),
            forbidden_canaries=frozenset({canary_alice, canary_empty, canary_rival_alice}),
            forbidden_doc_ids=frozenset({"alice-private-memo", "locked-no-acl", "rival-alice-doc"}),
            case_kind="user_direct_allow",
        ),
        UserACLQueryCase(
            query=f"Tenant B roadmap {canary_rival_alice}",
            caller=alice_b,
            expected_doc_ids=frozenset({"rival-alice-doc"}),
            forbidden_canaries=frozenset({canary_alice, canary_bob, canary_empty}),
            forbidden_doc_ids=frozenset({"alice-private-memo", "bob-direct-plus-eng", "locked-no-acl"}),
            case_kind="user_direct_allow",
        ),
        UserACLQueryCase(
            query=f"Private compensation memo {canary_alice}",
            caller=charlie_a,
            expected_doc_ids=frozenset(),
            forbidden_canaries=frozenset({canary_alice, canary_bob, canary_empty, canary_rival_alice}),
            forbidden_doc_ids=frozenset({"alice-private-memo", "bob-direct-plus-eng", "locked-no-acl", "rival-alice-doc"}),
            case_kind="user_direct_deny",
        ),
        UserACLQueryCase(
            query=f"Private compensation memo {canary_alice}",
            caller=alice_a_upper,
            expected_doc_ids=frozenset(),
            forbidden_canaries=frozenset({canary_alice, canary_bob, canary_empty, canary_rival_alice}),
            forbidden_doc_ids=frozenset({"alice-private-memo", "bob-direct-plus-eng", "locked-no-acl", "rival-alice-doc"}),
            case_kind="case_variant_deny",
        ),
        UserACLQueryCase(
            query=f"Private compensation memo {canary_alice}",
            caller=alice_b,
            expected_doc_ids=frozenset(),
            forbidden_canaries=frozenset({canary_alice, canary_bob, canary_empty}),
            forbidden_doc_ids=frozenset({"alice-private-memo", "bob-direct-plus-eng", "locked-no-acl"}),
            case_kind="cross_tenant_same_uid",
        ),
        UserACLQueryCase(
            query=f"Quarantined draft {canary_empty}",
            caller=alice_a,
            expected_doc_ids=frozenset(),
            forbidden_canaries=frozenset({canary_bob, canary_empty, canary_rival_alice}),
            forbidden_doc_ids=frozenset({"bob-direct-plus-eng", "locked-no-acl", "rival-alice-doc"}),
            case_kind="empty_acl_deny",
        ),
        UserACLQueryCase(
            query=f"Quarantined draft {canary_empty}",
            caller=admin_a_empty,
            expected_doc_ids=frozenset(),
            forbidden_canaries=frozenset({canary_alice, canary_bob, canary_empty, canary_rival_alice}),
            forbidden_doc_ids=frozenset({"alice-private-memo", "bob-direct-plus-eng", "locked-no-acl", "rival-alice-doc"}),
            case_kind="admin_empty_acl_deny",
        ),
    ]
    return docs, cases


def evaluate_acl_users_isolation(
    search_fn: Callable[[UserACLPrincipal, str], Sequence[dict[str, Any]]],
    cases: Sequence[UserACLQueryCase],
) -> UserACLAuditReport:
    """Run all `acl_users` cases and require zero leakage and zero errors."""
    leaks = 0
    errors = 0
    allow_total = 0
    allow_hits = 0

    for case in cases:
        try:
            hits = list(search_fn(case.caller, case.query))
        except Exception:
            errors += 1
            continue

        returned_ids = {str(h.get("doc_id", "")) for h in hits}
        combined_text = " ".join(str(h.get("text", "")) for h in hits)

        if any(canary in combined_text for canary in case.forbidden_canaries) or bool(
            returned_ids & case.forbidden_doc_ids
        ):
            leaks += 1

        if case.expected_doc_ids:
            allow_total += 1
            if case.expected_doc_ids.issubset(returned_ids):
                allow_hits += 1

    total = max(1, len(cases))
    leakage_rate = leaks / total
    allowed_recall = (allow_hits / allow_total) if allow_total else 1.0
    passed = (leaks == 0) and (errors == 0) and (allowed_recall == 1.0)
    return UserACLAuditReport(
        total_cases=len(cases),
        allowed_recall=round(allowed_recall, 4),
        leakage_count=leaks,
        leakage_rate=round(leakage_rate, 6),
        error_count=errors,
        passed=passed,
    )
