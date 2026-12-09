"""Pure ASGI middleware verifying JWT BEFORE JSON/multipart body parsing.

Rejects missing or invalid Bearer tokens before Starlette/FastAPI reads or parses
request bodies, preventing unauthenticated JSON-parsing DoS and ensuring
`request.state.principal` is populated prior to route execution.
"""

from __future__ import annotations

from http.cookies import SimpleCookie
import json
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
_DEFAULT_PUBLIC_PREFIXES: Final[tuple[str, ...]] = ("/static/", "/ui/api/")


def _extract_bearer_token(scope: Scope) -> str | None:
    for raw_key, raw_val in scope.get("headers", ()):
        if raw_key.lower() == b"authorization":
            value = raw_val.decode("latin-1").strip()
            parts = value.split(" ", 1)
            if len(parts) == 2 and parts[0].lower() == "bearer" and parts[1].strip():
                return parts[1].strip()
            return None
    for raw_key, raw_val in scope.get("headers", ()):
        if raw_key.lower() == b"cookie":
            cookie = SimpleCookie()
            cookie.load(raw_val.decode("latin-1"))
            morsel = cookie.get("hre_session")
            if morsel and morsel.value.strip():
                return morsel.value.strip()
    return None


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
        path = str(scope.get("path", ""))
        if path in self.public_paths:
            return True
        return any(path.startswith(prefix) for prefix in self.public_prefixes)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or self._is_public(scope):
            await self.app(scope, receive, send)
            return

        token = _extract_bearer_token(scope)
        if not token:
            await _send_json_error(send, 401, "Missing or malformed Authorization Bearer token.")
            return

        try:
            principal = self.verify_token(token)
        except Exception:
            await _send_json_error(send, 401, "Invalid or expired token.")
            return

        state = scope.setdefault("state", {})
        state["principal"] = principal
        await self.app(scope, receive, send)
