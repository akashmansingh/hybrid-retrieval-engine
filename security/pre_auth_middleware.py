"""Pure ASGI middleware verifying JWT BEFORE JSON/multipart body parsing.

Rejects missing or invalid Bearer tokens before Starlette/FastAPI reads or parses
request bodies, preventing unauthenticated JSON-parsing DoS and ensuring
`request.state.principal` is populated prior to route execution.
"""

from __future__ import annotations

import asyncio
import json
import posixpath
from typing import Any, Callable, Final, Iterable

from starlette.types import ASGIApp, Receive, Scope, Send

from security.oidc import extract_token_from_headers, validate_cookie_csrf

_DEFAULT_PUBLIC_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/",
        "/health",
        "/favicon.ico",
        "/auth/login",
        "/auth/callback",
        "/auth/logout",
        "/auth/config",
        "/auth/me",
    }
)
_DEFAULT_PUBLIC_PREFIXES: Final[tuple[str, ...]] = ("/static/",)


def _normalize_path(scope: Scope) -> str | None:
    """Return a normalized POSIX path, or None if traversal/encoding tricks appear."""
    raw_path_bytes = scope.get("raw_path")
    if isinstance(raw_path_bytes, (bytes, bytearray)):
        raw_lower = bytes(raw_path_bytes).decode("latin-1").lower()
        if "%2e" in raw_lower or "%2f" in raw_lower or "%5c" in raw_lower or "%25" in raw_lower or "\\" in raw_lower:
            return None
    path = str(scope.get("path", ""))
    if not path.startswith("/") or "\\" in path or "\x00" in path:
        return None
    segments = path.split("/")
    if ".." in segments:
        return None
    norm = posixpath.normpath(path)
    if path.endswith("/") and not norm.endswith("/"):
        norm += "/"
    return norm


def _is_cors_preflight(scope: Scope) -> bool:
    if scope.get("method") != "OPTIONS":
        return False
    header_names = {k.lower() for k, _ in scope.get("headers", ())}
    return b"origin" in header_names and b"access-control-request-method" in header_names


async def _send_json_error(send: Send, status: int, detail: str) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"www-authenticate", b"Bearer"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body, "more_body": False})


class PreParseJWTAuthMiddleware:
    """Pure ASGI middleware enforcing JWT verification before request body parsing."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        verify_token: Callable[[str], Any],
        public_paths: Iterable[str] = _DEFAULT_PUBLIC_PATHS,
        public_prefixes: Iterable[str] = _DEFAULT_PUBLIC_PREFIXES,
        trusted_origins: Iterable[str] = (),
    ) -> None:
        self.app = app
        self.verify_token = verify_token
        self.public_paths = frozenset(public_paths)
        self.public_prefixes = tuple(public_prefixes)
        self.trusted_origins = frozenset(trusted_origins)

    def _is_public(self, scope: Scope) -> bool:
        norm = _normalize_path(scope)
        if norm is None:
            return False
        if _is_cors_preflight(scope):
            return True
        if norm in self.public_paths:
            return True
        return any(norm.startswith(prefix) for prefix in self.public_prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._is_public(scope):
            await self.app(scope, receive, send)
            return

        headers = scope.get("headers", ())
        token, source = extract_token_from_headers(headers)
        if not token:
            await _send_json_error(send, 401, "Missing or malformed Authorization Bearer token.")
            return
        if source == "cookie" and not validate_cookie_csrf(
            str(scope.get("method", "")),
            headers,
            scheme=str(scope.get("scheme", "")) or None,
            trusted_origins=self.trusted_origins,
        ):
            await _send_json_error(send, 403, "Cross-site request blocked.")
            return

        try:
            principal = await asyncio.to_thread(self.verify_token, token)
        except Exception:
            await _send_json_error(send, 401, "Invalid or expired token.")
            return

        state = scope.setdefault("state", {})
        state["principal"] = principal
        state["auth_source"] = source
        await self.app(scope, receive, send)
