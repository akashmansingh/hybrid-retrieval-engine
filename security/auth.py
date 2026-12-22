"""Identity comes only from a verified JWT. Nothing in a request body can change it."""

from __future__ import annotations

from dataclasses import dataclass

import jwt

from core.config import ALLOWED_JWT_ALGS


class AuthError(Exception):
    """The token is missing, malformed, forged, expired or lacks required claims."""


@dataclass(frozen=True)
class Identity:
    tenant_id: str
    user_id: str
    groups: frozenset[str] = frozenset()
    roles: frozenset[str] = frozenset()

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles

    @property
    def scope(self) -> tuple[str, str, tuple[str, ...]]:
        """Everything that determines what this caller may read. Used as a cache key."""
        return (self.tenant_id, self.user_id, tuple(sorted(self.groups)))


MAX_ID_CHARS = 256
MAX_CLAIM_LIST_LEN = 1000


def _valid_id(value: object) -> bool:
    """Ids are used in cache keys and logs: no blanks, padding, control characters or huge values."""
    return isinstance(value, str) and 0 < len(value) <= MAX_ID_CHARS and value == value.strip() and value.isprintable()


def _string_list(value: object, claim: str) -> frozenset[str]:
    if value is None:
        return frozenset()
    if not isinstance(value, list) or len(value) > MAX_CLAIM_LIST_LEN:
        raise AuthError(f"claim {claim} must be a list of at most {MAX_CLAIM_LIST_LEN} strings")
    if not all(_valid_id(v) for v in value):
        raise AuthError(f"claim {claim} entries must be printable strings of 1-{MAX_ID_CHARS} characters without padding")
    return frozenset(value)


def decode_token(token: str, secret: str, alg: str = "HS256") -> Identity:
    if alg not in ALLOWED_JWT_ALGS:
        raise AuthError(f"disallowed JWT algorithm: {alg!r}")
    try:
        claims = jwt.decode(
            token,
            secret,
            algorithms=[alg],
            options={"require": ["exp", "sub", "tenant_id"]},
        )
    except jwt.PyJWTError as exc:
        raise AuthError(str(exc)) from exc

    tenant, user = claims["tenant_id"], claims["sub"]
    if not _valid_id(tenant) or not _valid_id(user):
        raise AuthError("tenant_id and sub must be printable strings of 1-256 characters without padding")
    return Identity(
        tenant_id=tenant,
        user_id=user,
        groups=_string_list(claims.get("groups"), "groups"),
        roles=_string_list(claims.get("roles"), "roles"),
    )
