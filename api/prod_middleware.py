"""Production hardening middleware for single-service public deployments."""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp


class RequestSizeLimitMiddleware:
    """Reject HTTP requests whose declared or streamed body exceeds max_bytes (pure ASGI, no BaseHTTPMiddleware deadlock)."""

    def __init__(self, app: ASGIApp, max_bytes: int = 12 * 1024 * 1024) -> None:
        self.app = app
        self.max_bytes = max_bytes

    async def __call__(self, scope: dict, receive: Callable, send: Callable) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        raw_cl = headers.get(b"content-length")
        if raw_cl is not None:
            try:
                if int(raw_cl.decode("ascii")) > self.max_bytes:
                    resp = JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds {self.max_bytes} bytes."},
                    )
                    await resp(scope, receive, send)
                    return
            except (UnicodeDecodeError, ValueError):
                resp = JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})
                await resp(scope, receive, send)
                return

        if scope.get("method") in {"POST", "PUT", "PATCH"}:
            total = 0
            chunks: list[dict] = []
            while True:
                message = await receive()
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
                    chunks.append(message)
                    if not message.get("more_body", False):
                        break
                else:
                    chunks.append(message)
                    break

            idx = 0

            async def replay_receive() -> dict:
                nonlocal idx
                if idx < len(chunks):
                    msg = chunks[idx]
                    idx += 1
                    return msg
                return {"type": "http.disconnect"}

            await self.app(scope, replay_receive, send)
            return

        await self.app(scope, receive, send)


class SlidingWindowRateLimitMiddleware(BaseHTTPMiddleware):
    """Lightweight in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        requests_per_minute: int = 120,
        write_requests_per_minute: int = 30,
        trust_proxy_headers: bool = True,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        super().__init__(app)
        self.rpm = requests_per_minute
        self.write_rpm = write_requests_per_minute
        self.trust_proxy_headers = trust_proxy_headers
        self._clock = clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._write_hits: dict[str, deque[float]] = defaultdict(deque)
        self._max_tracked_ips = 10_000

    def _client_ip(self, request: Request) -> str:
        if self.trust_proxy_headers:
            for hdr in ("cf-connecting-ip", "fly-client-ip"):
                val = request.headers.get(hdr)
                if val and val.strip():
                    return val.strip()
            xff = request.headers.get("x-forwarded-for")
            if xff:
                parts = [p.strip() for p in xff.split(",") if p.strip()]
                if parts:
                    return parts[-1]
        return request.client.host if request.client else "unknown"

    def _prune_buckets(self, store: dict[str, deque[float]], now: float) -> None:
        window = 60.0
        stale = [k for k, dq in store.items() if not dq or (now - dq[-1]) >= window]
        for k in stale:
            store.pop(k, None)
        while len(store) >= self._max_tracked_ips:
            oldest_key = next(iter(store))
            store.pop(oldest_key, None)

    def _check_bucket(self, bucket: deque[float], limit: int, now: float) -> int | None:
        window = 60.0
        while bucket and (now - bucket[0]) >= window:
            bucket.popleft()
        if len(bucket) >= limit:
            return max(1, math.ceil(window - (now - bucket[0])))
        bucket.append(now)
        return None

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if path in {"/health", "/favicon.ico", "/ui/api/status", "/ui/api/health"} or path.startswith("/static/"):
            return await call_next(request)

        ip = self._client_ip(request)
        now = self._clock()
        if len(self._hits) > 512:
            self._prune_buckets(self._hits, now)
        if len(self._write_hits) > 512:
            self._prune_buckets(self._write_hits, now)

        is_write = request.method in {"POST", "PUT", "DELETE"} and (
            "ingest" in path
            or "upload" in path
            or "/acl" in path
            or "/docs/" in path
            or "/connectors/" in path
            or "/memory" in path
            or "/documents/" in path
        )
        if is_write:
            retry_after = self._check_bucket(self._write_hits[ip], self.write_rpm, now)
            if retry_after is not None:
                return JSONResponse(
                    status_code=429,
                    headers={"Retry-After": str(retry_after)},
                    content={"detail": "Write rate limit exceeded. Please retry shortly."},
                )

        retry_after = self._check_bucket(self._hits[ip], self.rpm, now)
        if retry_after is not None:
            return JSONResponse(
                status_code=429,
                headers={"Retry-After": str(retry_after)},
                content={"detail": "Rate limit exceeded. Please retry shortly."},
            )

        return await call_next(request)


class SecurityHeadersMiddleware(BaseHTTPMiddleware):
    """Attach safe defaults for public web hosting."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
        response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
        return response
