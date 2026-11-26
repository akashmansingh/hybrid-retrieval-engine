"""Pre-filtering. Every retriever receives only chunks the caller may read."""

from __future__ import annotations

from collections.abc import Iterable
from typing import TypeVar

from security.acl import can_read
from security.auth import Identity

T = TypeVar("T")


def pre_filter(identity: Identity, chunks: Iterable[T]) -> list[T]:
    """Keep chunks (anything with tenant_id, acl_users, acl_groups) the identity may read."""
    return [c for c in chunks if can_read(identity, c.tenant_id, c.acl_users, c.acl_groups)]  # type: ignore[attr-defined]
