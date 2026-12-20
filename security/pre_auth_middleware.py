"""Pure ASGI middleware verifying JWT BEFORE JSON/multipart body parsing.

Rejects missing or invalid Bearer tokens before Starlette/FastAPI reads or parses
request bodies, preventing unauthenticated JSON-parsing DoS and ensuring
`request.state.principal` is populated prior to route execution.
"""

from __future__ import annotations

import asyncio
from http.cookies import CookieError, SimpleCookie
import json
import posixpath
from typing import Any, Callable, Final, Iterable

from starlette.types import ASGIApp, Receive, Scope, Send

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
        if "%2e" in raw_lower or "%2f" in raw_lower or "%5c" in raw_lower or "\\" in raw_lower:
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


def _extract_token(scope: Scope) -> tuple[str | None, str | None]:
    """Return (token, source) where source is 'bearer' or 'cookie'.

    If any Authorization header is present, never fall back to the session cookie.
    Multiple Authorization headers are rejected.
    """
    headers = scope.get("headers", ())
    auth_values = [raw_val.decode("latin-1").strip() for raw_key, raw_val in headers if raw_key.lower() == b"authorization"]
    if auth_values:
        if len(auth_values) != 1:
            return None, None
        parts = auth_values[0].split(" ", 1)
        if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
            return parts[1].strip(), "bearer"
        return None, None

    cookie_values = [raw_val.decode("latin-1") for raw_key, raw_val in headers if raw_key.lower() == b"cookie"]
    for raw_cookie in cookie_values:
        cookie = SimpleCookie()
        try:
            cookie.load(raw_cookie)
        except CookieError:
            continue
        morsel = cookie.get("hre_session")
        if morsel and morsel.value.strip():
            return morsel.value.strip(), "cookie"
    return None, None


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
    ) -> None:
        self.app = app
        self.verify_token = verify_token
        self.public_paths = frozenset(public_paths)
        self.public_prefixes = tuple(public_prefixes)

    def _is_public(self, scope: Scope) -> bool:
        if scope.get("method") == "OPTIONS":
            return True
        norm = _normalize_path(scope)
        if norm is None:
            return False
        if norm in self.public_paths:
            return True
        return any(norm.startswith(prefix) for prefix in self.public_prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._is_public(scope):
            await self.app(scope, receive, send)
            return

        token, source = _extract_token(scope)
        if not token:
            await _send_json_error(send, 401, "Missing or malformed Authorization Bearer token.")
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
