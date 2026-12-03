"""Production hardening middleware for single-service public deployments.

Provides:
- RequestSizeLimitMiddleware: rejects oversized payloads with HTTP 413.
- SlidingWindowRateLimitMiddleware: per-client-IP rate limiting with HTTP 429.
- SecurityHeadersMiddleware: strict browser security headers on all responses.
"""

from __future__ import annotations

import math
import time
from collections import defaultdict, deque
from typing import Callable

from fastapi import Request, Response
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp


class RequestSizeLimitMiddleware(BaseHTTPMiddleware):
    """Reject HTTP requests whose declared or streamed body exceeds max_bytes."""

    def __init__(self, app: ASGIApp, max_bytes: int = 6 * 1024 * 1024) -> None:
        super().__init__(app)
        self.max_bytes = max_bytes

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        content_length = request.headers.get("content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={"detail": f"Request body exceeds {self.max_bytes} bytes."},
                    )
            except ValueError:
                return JSONResponse(status_code=400, content={"detail": "Invalid Content-Length header."})

        if request.method in {"POST", "PUT", "PATCH"}:
            body = await request.body()
            if len(body) > self.max_bytes:
                return JSONResponse(
                    status_code=413,
                    content={"detail": f"Request body exceeds {self.max_bytes} bytes."},
                )
        return await call_next(request)


class SlidingWindowRateLimitMiddleware(BaseHTTPMiddleware):
    """Lightweight in-memory sliding-window rate limiter keyed by client IP."""

    def __init__(
        self,
        app: ASGIApp,
        *,
        requests_per_minute: int = 90,
        write_requests_per_minute: int = 20,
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

    def _client_ip(self, request: Request) -> str:
        if self.trust_proxy_headers:
            xff = request.headers.get("x-forwarded-for")
            if xff:
                return xff.split(",")[0].strip()
        return request.client.host if request.client else "unknown"

    def _check_bucket(self, bucket: deque[float], limit: int, now: float) -> int | None:
        window = 60.0
        while bucket and (now - bucket[0]) >= window:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = max(1, math.ceil(window - (now - bucket[0])))
            return retry_after
        bucket.append(now)
        return None

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        path = request.url.path
        if path in {"/health", "/favicon.ico"} or path.startswith("/static/"):
            return await call_next(request)

        ip = self._client_ip(request)
        now = self._clock()

        is_write = request.method in {"POST", "PUT", "DELETE"} and (
            "ingest" in path or "upload" in path or "/acl" in path or "/docs/" in path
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
