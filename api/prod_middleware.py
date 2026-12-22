"""Production hardening middleware for single-service public deployments.

All middleware classes are pure ASGI (no BaseHTTPMiddleware) so SSE streams never
buffer/deadlock and security headers attach to early 400/413/429 responses too.
"""

from __future__ import annotations

import ipaddress
import math
import time
from collections import OrderedDict, deque
from collections.abc import Callable, Iterable
from typing import Final

from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from security.demo_guard import is_production_mode

_CSP_HEADER: Final[bytes] = (
    b"default-src 'self'; img-src 'self' data:; "
    b"style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    b"font-src 'self' https://fonts.gstatic.com; "
    b"script-src 'self'; connect-src 'self'; frame-ancestors 'none'; base-uri 'self'; "
    b"object-src 'none'; form-action 'self'"
)
_EXEMPT_PATHS: Final[frozenset[str]] = frozenset({"/health", "/favicon.ico", "/ui/api/status", "/ui/api/health"})
_WRITE_SUBSTRINGS: Final[tuple[str, ...]] = (
    "ingest",
    "upload",
    "/acl",
    "/docs/",
    "/connectors/",
    "/documents/",
)
_EXPENSIVE_PATHS: Final[frozenset[str]] = frozenset(
    {
        "/answer",
        "/answer/stream",
        "/search/web",
        "/ui/api/answer",
        "/memory",
    }
)
_MAX_BODY_CHUNKS: Final[int] = 4096


def _header_values(scope: Scope, target: bytes) -> list[str]:
    return [v.decode("latin-1") for k, v in scope.get("headers", ()) if k.lower() == target]


def _header_value(scope: Scope, target: bytes) -> str | None:
    vals = _header_values(scope, target)
    return vals[0] if vals else None


def _parse_cidrs(cidrs: Iterable[str]) -> tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]:
    return tuple(ipaddress.ip_network(c.strip(), strict=False) for c in cidrs if c.strip())


def _in_cidrs(ip_str: str, nets: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...]) -> bool:
    try:
        ip = ipaddress.ip_address(ip_str)
    except ValueError:
        return False
    return any(ip in net for net in nets)


def _canonical_bucket_ip(raw_ip: str) -> str | None:
    try:
        ip = ipaddress.ip_address(raw_ip.strip())
    except ValueError:
        return None
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return str(ip.ipv4_mapped)
        return str(ipaddress.IPv6Network((ip, 64), strict=False))
    return str(ip)


class RequestSizeLimitMiddleware:
    """Reject HTTP requests whose declared or streamed body exceeds max_bytes."""

    def __init__(self, app: ASGIApp, max_bytes: int = 12 * 1024 * 1024) -> None:
        if max_bytes < 1:
            raise ValueError("max_bytes must be >= 1")
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        cl_values = _header_values(scope, b"content-length")
        te_values = _header_values(scope, b"transfer-encoding")
        if len(cl_values) > 1 or (cl_values and te_values):
            resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length / Transfer-Encoding headers."})
            await resp(scope, receive, send)
            return

        raw_cl = cl_values[0] if cl_values else None
        declared_len = 0
        if raw_cl is not None and raw_cl != "":
            if not (raw_cl.isascii() and raw_cl.isdigit()):
                resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                await resp(scope, receive, send)
                return
            declared_len = int(raw_cl)
            if declared_len > self.max_bytes:
                resp = JSONResponse(
                    status_code=413,
                    content={"detail": f"Request body exceeds {self.max_bytes} bytes."},
                )
                await resp(scope, receive, send)
                return

        method = str(scope.get("method", ""))
        should_cap_stream = (
            method in {"POST", "PUT", "PATCH"} or declared_len > 0 or bool(te_values)
        )
        if should_cap_stream:
            total = 0
            chunks: list[Message] = []
            while True:
                message = await receive()
                if message["type"] == "http.disconnect":
                    return
                if message["type"] == "http.request":
                    body = message.get("body", b"")
                    total += len(body)
                    if total > self.max_bytes:
                        resp = JSONResponse(
                            status_code=413,
                            content={"detail": f"Request body exceeds {self.max_bytes} bytes."},
                        )
                        await resp(scope, receive, send)
                        return
                    more_body = bool(message.get("more_body", False))
                    if body or not more_body:
                        chunks.append(message)
                    if len(chunks) > _MAX_BODY_CHUNKS:
                        resp = JSONResponse(status_code=400, content={"detail": "Too many request body chunks."})
                        await resp(scope, receive, send)
                        return
                    if not more_body:
                        break
                else:
                    chunks.append(message)
                    break

            idx = 0

            async def replay_receive() -> Message:
                nonlocal idx
                if idx < len(chunks):
                    msg = chunks[idx]
                    idx += 1
                    return msg
                # Delegate to the real ASGI receive channel so StreamingResponse does not see a fake disconnect.
                return await receive()

            await self.app(scope, replay_receive, send)
            return

        await self.app(scope, receive, send)


class SlidingWindowRateLimitMiddleware:
    """Pure ASGI sliding-window rate limiter keyed by client IP (fail-closed proxy header handling)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        requests_per_minute: int = 120,
        write_requests_per_minute: int = 30,
        trust_proxy_headers: bool = False,
        trusted_proxy_cidrs: Iterable[str] = (),
        trusted_client_ip_header: str | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if requests_per_minute < 1 or write_requests_per_minute < 1:
            raise ValueError("rate limits must be >= 1")
        self.app = app
        self.rpm = requests_per_minute
        self.write_rpm = write_requests_per_minute
        self.trust_proxy_headers = trust_proxy_headers
        self._trusted_nets = _parse_cidrs(trusted_proxy_cidrs)
        self._client_ip_hdr = trusted_client_ip_header.strip().lower().encode("latin-1") if trusted_client_ip_header else None
        self._clock = clock
        self._hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._write_hits: OrderedDict[str, deque[float]] = OrderedDict()
        self._max_tracked_ips = 10_000
        self._last_prune_mono = clock()

    def _client_ip(self, scope: Scope) -> str:
        client = scope.get("client")
        peer_ip = str(client[0]) if isinstance(client, (tuple, list)) and client else "unknown"
        canonical_peer = _canonical_bucket_ip(peer_ip) or peer_ip
        # Fail closed: never trust proxy headers unless explicitly enabled AND trusted_proxy_cidrs is non-empty.
        if not self.trust_proxy_headers or not self._trusted_nets:
            return canonical_peer
        if not _in_cidrs(peer_ip, self._trusted_nets):
            return canonical_peer

        if self._client_ip_hdr is not None:
            vals = _header_values(scope, self._client_ip_hdr)
            if len(vals) == 1:
                canon = _canonical_bucket_ip(vals[0])
                if canon is not None:
                    return canon

        xff_values = _header_values(scope, b"x-forwarded-for")
        if xff_values:
            combined = ",".join(xff_values)
            parts = [p.strip() for p in combined.split(",") if p.strip()]
            for candidate in reversed(parts):
                if not _in_cidrs(candidate, self._trusted_nets):
                    return _canonical_bucket_ip(candidate) or canonical_peer
        return canonical_peer

    def _prune_buckets(self, store: OrderedDict[str, deque[float]], now: float) -> None:
        window = 60.0
        stale = [k for k, dq in store.items() if not dq or (now - dq[-1]) >= window]
        for k in stale:
            store.pop(k, None)
        while len(store) >= self._max_tracked_ips:
            store.popitem(last=False)

    def _check_bucket(self, store: OrderedDict[str, deque[float]], ip: str, limit: int, now: float) -> int | None:
        if len(store) >= self._max_tracked_ips and ip not in store:
            self._prune_buckets(store, now)
        bucket = store.get(ip)
        if bucket is None:
            bucket = deque()
            store[ip] = bucket
        else:
            store.move_to_end(ip)
        window = 60.0
        while bucket and (now - bucket[0]) >= window:
            bucket.popleft()
        if len(bucket) >= limit:
            return max(1, math.ceil(window - (now - bucket[0])))
        bucket.append(now)
        return None

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        path = str(scope.get("path", ""))
        if path in _EXEMPT_PATHS or path.startswith("/static/"):
            await self.app(scope, receive, send)
            return

        ip = self._client_ip(scope)
        now = self._clock()
        if (now - self._last_prune_mono) >= 5.0 and (len(self._hits) > 512 or len(self._write_hits) > 512):
            self._prune_buckets(self._hits, now)
            self._prune_buckets(self._write_hits, now)
            self._last_prune_mono = now

        method = str(scope.get("method", ""))
        is_write = method in {"POST", "PUT", "DELETE", "PATCH"} and (
            path in _EXPENSIVE_PATHS or any(sub in path for sub in _WRITE_SUBSTRINGS)
        )
        if is_write:
            retry_after = self._check_bucket(self._write_hits, ip, self.write_rpm, now)
            if retry_after is not None:
                resp = JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Write rate limit exceeded. Please retry shortly."},
                )
                await resp(scope, receive, send)
                return

        retry_after = self._check_bucket(self._hits, ip, self.rpm, now)
        if retry_after is not None:
            resp = JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={"detail": "Rate limit exceeded. Please retry shortly."},
            )
            await resp(scope, receive, send)
            return

        await self.app(scope, receive, send)


class SecurityHeadersMiddleware:
    """Pure ASGI middleware attaching safe security headers (including on 413/429 and SSE)."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        trust_proxy_headers: bool = False,
        trusted_proxy_cidrs: Iterable[str] = (),
    ) -> None:
        self.app = app
        self._trust_proxy_headers = trust_proxy_headers
        self._trusted_nets = _parse_cidrs(trusted_proxy_cidrs)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        peer_ip = str(client[0]) if isinstance(client, (tuple, list)) and client else ""
        trusted_proto = (
            self._trust_proxy_headers
            and bool(self._trusted_nets)
            and _in_cidrs(peer_ip, self._trusted_nets)
            and (_header_value(scope, b"x-forwarded-proto") or "").strip().lower() == "https"
        )
        send_hsts = scope.get("scheme") == "https" or trusted_proto or is_production_mode()

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                raw_headers: list[tuple[bytes, bytes]] = list(message.get("headers", []))
                present = {k.lower() for k, _ in raw_headers}
                defaults: list[tuple[bytes, bytes]] = [
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"strict-origin-when-cross-origin"),
                    (b"permissions-policy", b"camera=(), microphone=(), geolocation=()"),
                    (b"content-security-policy", _CSP_HEADER),
                ]
                if send_hsts:
                    defaults.append((b"strict-transport-security", b"max-age=31536000; includeSubDomains"))
                for name, val in defaults:
                    if name not in present:
                        raw_headers.append((name, val))
                message = {**message, "headers": raw_headers}
            await send(message)

        await self.app(scope, receive, send_with_headers)
