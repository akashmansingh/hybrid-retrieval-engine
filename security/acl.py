"""Document-level access control. An empty ACL means nobody can read the document (fail closed)."""

from __future__ import annotations

from collections.abc import Collection

from security.auth import Identity


def can_read(
    identity: Identity,
    tenant_id: str,
    acl_users: Collection[str],
    acl_groups: Collection[str],
) -> bool:
    if identity.tenant_id != tenant_id:
        return False
    if identity.user_id in acl_users:
        return True
    return not identity.groups.isdisjoint(acl_groups)
