"""Demo identities and documents for the console. Fictional people and companies; for local demos only."""

from __future__ import annotations

import time
from dataclasses import dataclass

import jwt


@dataclass(frozen=True)
class Persona:
    id: str
    name: str
    tenant_id: str
    groups: tuple[str, ...]
    summary: str
    role: str


@dataclass(frozen=True)
class DemoDoc:
    tenant_id: str
    doc_id: str
    text: str
    acl_groups: tuple[str, ...]


PERSONAS = (
    Persona("staff", "Sam Okafor", "acme", ("staff",), "Acme, staff group",
            "Ordinary employee. Reads only what is open to all staff."),
    Persona("finance", "Priya Nair", "acme", ("staff", "finance"), "Acme, staff and finance groups",
            "Finance team. Also reads finance-only documents such as refund exceptions."),
    Persona("executive", "Elena Rossi", "acme", ("staff", "finance", "execs"), "Acme, staff, finance and execs groups",
            "Executive. Reads everything at Acme, including the board memo."),
    Persona("contractor", "Jo Bennett", "acme", (), "Acme, no groups",
            "Contractor with no groups. Sees almost nothing, because access is granted by group."),
    Persona("rival", "Ben Carter", "rival", ("staff",), "Rival Co, staff group",
            "Works at a different company. Can never see Acme documents, whatever the group name."),
)

ALL_ACME = ("staff", "finance", "execs")

DEMO_DOCS = (
    DemoDoc("acme", "refund-policy", "Refund policy. Refunds are accepted within thirty days of purchase. "
            "Any refund above five hundred dollars needs sign-off from finance.", ALL_ACME),
    DemoDoc("acme", "refund-exceptions", "Finance exceptions to the refund window. Enterprise customers on annual "
            "contracts can be refunded within ninety days. Record every exception in the ledger.", ("finance", "execs")),
    DemoDoc("acme", "board-refund-memo", "Board memo. We plan to shorten the refund window to fourteen days next "
            "quarter. Do not share this before the announcement.", ("execs",)),
    DemoDoc("acme", "shipping-times", "Shipping times. Standard delivery takes five working days. Express delivery "
            "takes two working days.", ALL_ACME),
    DemoDoc("acme", "onboarding", "Welcome to the team. Your laptop arrives on the first day and the badge office "
            "opens at nine.", ("staff",)),
    DemoDoc("rival", "rival-refund-policy", "Rival Co refund policy. Refunds are accepted within sixty days of "
            "purchase, no questions asked.", ("staff",)),
)


def mint_token(secret: str, tenant_id: str, user_id: str, groups: tuple[str, ...], roles: tuple[str, ...] = (), ttl_s: int = 600) -> str:
    claims = {"sub": user_id, "tenant_id": tenant_id, "groups": list(groups), "roles": list(roles), "exp": int(time.time()) + ttl_s}
    return jwt.encode(claims, secret, algorithm="HS256")


def persona_token(secret: str, persona: Persona) -> str:
    return mint_token(secret, persona.tenant_id, persona.id, persona.groups)


def admin_token(secret: str, tenant_id: str) -> str:
    return mint_token(secret, tenant_id, "console-admin", (), ("admin",))
