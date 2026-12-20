"""Demo identities and documents for the console. Fictional people and companies; for local demos only."""

from __future__ import annotations

import os
import time
from dataclasses import dataclass

import jwt

from core.config import ALLOWED_JWT_ALGS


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
    Persona("staff", "Sam Okafor", "northstar", ("staff",), "Northstar Financial, staff group",
            "Ordinary employee. Reads only what is open to all staff."),
    Persona("finance", "Priya Nair", "northstar", ("staff", "finance"), "Northstar Financial, staff and finance groups",
            "Finance team. Also reads finance-only documents such as refund exceptions."),
    Persona("executive", "Elena Rossi", "northstar", ("staff", "finance", "execs"), "Northstar Financial, staff, finance and execs groups",
            "Executive. Reads everything at Northstar Financial, including the board memo."),
    Persona("contractor", "Jo Bennett", "northstar", (), "Northstar Financial, no groups",
            "Contractor with no groups. Sees almost nothing, because access is granted by group."),
    Persona("meridian", "Ben Carter", "meridian", ("staff",), "Meridian Retail, staff group",
            "Works at a different company. Can never see Northstar Financial documents, whatever the group name."),
)

ALL_NORTHSTAR = ("staff", "finance", "execs")

DEMO_DOCS = (
    DemoDoc("northstar", "refund-policy", "Refund policy. Refunds are accepted within thirty days of purchase. "
            "Any refund above five hundred dollars needs sign-off from finance.", ALL_NORTHSTAR),
    DemoDoc("northstar", "refund-exceptions", "Finance exceptions to the refund window. Enterprise customers on annual "
            "contracts can be refunded within ninety days. Record every exception in the ledger.", ("finance", "execs")),
    DemoDoc("northstar", "board-refund-memo", "Board memo. We plan to shorten the refund window to fourteen days next "
            "quarter. Do not share this before the announcement.", ("execs",)),
    DemoDoc("northstar", "shipping-times", "Shipping times. Standard delivery takes five working days. Express delivery "
            "takes two working days.", ALL_NORTHSTAR),
    DemoDoc("northstar", "onboarding", "Welcome to the team. Your laptop arrives on the first day and the badge office "
            "opens at nine.", ("staff",)),
    DemoDoc("meridian", "meridian-refund-policy", "Meridian Retail refund policy. Refunds are accepted within sixty days of "
            "purchase, no questions asked.", ("staff",)),
)


def mint_token(
    secret: str,
    tenant_id: str,
    user_id: str,
    groups: tuple[str, ...],
    roles: tuple[str, ...] = (),
    ttl_s: int = 600,
    alg: str | None = None,
) -> str:
    chosen_alg = alg or os.environ.get("HRE_JWT_ALG", "HS256")
    if chosen_alg not in ALLOWED_JWT_ALGS:
        raise ValueError(f"Unsupported JWT algorithm: {chosen_alg!r}")
    claims = {"sub": user_id, "tenant_id": tenant_id, "groups": list(groups), "roles": list(roles), "exp": int(time.time()) + ttl_s}
    return jwt.encode(claims, secret, algorithm=chosen_alg)


def persona_token(secret: str, persona: Persona) -> str:
    return mint_token(secret, persona.tenant_id, persona.id, persona.groups)


def admin_token(secret: str, tenant_id: str) -> str:
    return mint_token(secret, tenant_id, "console-admin", (), ("admin",))
