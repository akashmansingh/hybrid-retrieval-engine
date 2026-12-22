"""Hard guard ensuring `/ui/api/*` demo token-minting can NEVER run in production.

Addresses Security Review Flag #1:
- `workspace_api.py` mints `roles=["admin"]` tokens for tenant `default` for demo UX.
- In production (`HRE_PRODUCTION=1` or `HRE_DEMO_MODE != 1`), `/ui/api/*` MUST NOT
  be mounted, and any attempt to enable both `HRE_PRODUCTION=1` and `HRE_DEMO_MODE=1`
  causes startup to fail closed immediately with `RuntimeError`.
- Even when `HRE_DEMO_MODE=1`, demo minting is strictly pinned to `DEMO_LOCKED_TENANT = "default"`
  so a demo caller can never mint a token for any other tenant ID.
"""

from __future__ import annotations

import os
from typing import Final

DEMO_LOCKED_TENANT: Final[str] = "default"
DEMO_LOCKED_GROUP: Final[str] = "public"


_TRUE_VALUES: Final[frozenset[str]] = frozenset({"1", "true", "yes"})
_FALSE_VALUES: Final[frozenset[str]] = frozenset({"", "0", "false", "no"})


def _parse_bool_env(name: str) -> bool:
    raw = os.getenv(name, "0").strip().lower()
    if raw in _TRUE_VALUES:
        return True
    if raw in _FALSE_VALUES:
        return False
    raise RuntimeError(
        f"Invalid boolean value for {name}: {raw!r}. Use one of 0/1, true/false, yes/no."
    )


def is_production_mode() -> bool:
    return _parse_bool_env("HRE_PRODUCTION")


def is_demo_mode() -> bool:
    return _parse_bool_env("HRE_DEMO_MODE")


def assert_safe_deployment_mode() -> bool:
    """Validate runtime mode at startup. Returns True iff `/ui/api/*` demo BFF may mount.

    Fails closed if someone accidentally enables both `HRE_PRODUCTION=1` and
    `HRE_DEMO_MODE=1`, preventing an unauthenticated admin backdoor from fronting
    real multi-tenant data.
    """
    prod = is_production_mode()
    demo = is_demo_mode()
    if prod and demo:
        raise RuntimeError(
            "FATAL SECURITY MISCONFIGURATION: HRE_DEMO_MODE=1 cannot be enabled when "
            "HRE_PRODUCTION=1. Disable HRE_DEMO_MODE so /ui/api/* admin minting is not mounted."
        )
    return demo and not prod


def enforce_demo_tenant_scope(requested_tenant: str | None) -> str:
    """In demo mode, unconditionally pin tenant scope to `default`."""
    if not is_demo_mode() or is_production_mode():
        raise PermissionError("Demo token minting is disabled outside HRE_DEMO_MODE=1.")
    if requested_tenant and requested_tenant.strip().lower() != DEMO_LOCKED_TENANT:
        raise PermissionError(
            f"Demo mode is strictly restricted to tenant '{DEMO_LOCKED_TENANT}'; "
            f"cannot mint tokens for '{requested_tenant}'."
        )
    return DEMO_LOCKED_TENANT
