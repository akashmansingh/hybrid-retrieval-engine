"""SSRF-safe URL validation and HTTP fetching with DNS rebinding and redirect protections."""

from __future__ import annotations

import asyncio
import atexit
import concurrent.futures
import ipaddress
import socket
import time
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urljoin, urlparse, urlunparse

import httpx

_DNS_EXECUTOR = concurrent.futures.ThreadPoolExecutor(max_workers=8, thread_name_prefix="ssrf-dns")
atexit.register(_DNS_EXECUTOR.shutdown, wait=False, cancel_futures=True)

_CGNAT = ipaddress.ip_network("100.64.0.0/10")
_NAT64_WELL_KNOWN = ipaddress.ip_network("64:ff9b::/96")
_NAT64_LOCAL = ipaddress.ip_network("64:ff9b:1::/48")
_TEREDO = ipaddress.ip_network("2001::/32")
_IPV4_COMPAT = ipaddress.ip_network("::/96")
_IPV4_TRANSLATED = ipaddress.ip_network("::ffff:0:0:0/96")
_DEFAULT_PORTS = {"http": 80, "https": 443}
_REDIRECT_CODES = frozenset({301, 302, 303, 307, 308})
_SENSITIVE_HEADERS = frozenset(
    {
        "authorization",
        "cookie",
        "proxy-authorization",
        "x-api-key",
        "x-goog-api-key",
        "x-auth-token",
        "x-access-token",
        "api-key",
    }
)


class SSRFError(Exception):
    """Raised when a URL, resolved IP, redirect, or response violates the egress policy."""


@dataclass(frozen=True)
class EgressPolicy:
    allowed_schemes: frozenset[str] = frozenset({"http", "https"})
    allowed_ports: frozenset[int] = frozenset({80, 443})
    allowed_domains: frozenset[str] | None = None
    blocked_domains: frozenset[str] = frozenset()
    max_redirects: int = 3
    timeout_s: float = 5.0
    max_bytes: int = 1_000_000


@dataclass(frozen=True)
class FetchedResponse:
    url: str
    status_code: int
    content_type: str
    body: bytes
    resolved_ips: tuple[str, ...]

    @property
    def text(self) -> str:
        return self.body.decode("utf-8", errors="replace")


Resolver = Callable[[str, int], list[str]]


def is_public_ip(raw_ip: str) -> bool:
    """Return True only if `raw_ip` is a globally routable public IPv4 or IPv6 address."""
    if "%" in raw_ip:
        return False
    try:
        ip = ipaddress.ip_address(raw_ip)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_unspecified
        or ip.is_reserved
    ):
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if (
            ip.is_site_local
            or ip in _NAT64_WELL_KNOWN
            or ip in _NAT64_LOCAL
            or ip in _TEREDO
            or ip in _IPV4_COMPAT
            or ip in _IPV4_TRANSLATED
        ):
            return False
        if ip.sixtofour is not None and not is_public_ip(str(ip.sixtofour)):
            return False
    if isinstance(ip, ipaddress.IPv4Address) and ip in _CGNAT:
        return False
    return ip.is_global


def _default_resolve(host: str, port: int) -> list[str]:
    try:
        infos = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except socket.gaierror as exc:
        raise SSRFError(f"DNS resolution failed for {host!r}: {exc}") from exc
    ips = list(dict.fromkeys(str(info[4][0]) for info in infos if info[4]))
    if not ips:
        raise SSRFError(f"DNS resolution returned no addresses for {host!r}")
    return ips


def _domain_matches(host: str, domain: str) -> bool:
    d = domain.lower().strip(".")
    return host == d or host.endswith(f".{d}")


def _origin(url: str) -> tuple[str, str, int]:
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    host = (parsed.hostname or "").rstrip(".").lower()
    port = parsed.port if parsed.port is not None else _DEFAULT_PORTS[scheme]
    return scheme, host, port


def _pin_request_target(url: str, resolved_ip: str) -> tuple[str, str, dict[str, object]]:
    """Rewrite a URL's host to a validated IP to eliminate DNS rebinding TOCTOU."""
    parsed = urlparse(url)
    host = (parsed.hostname or "").rstrip(".")
    ip_host = f"[{resolved_ip}]" if ":" in resolved_ip else resolved_ip
    netloc = f"{ip_host}:{parsed.port}" if parsed.port is not None else ip_host
    pinned_url = urlunparse(parsed._replace(netloc=netloc))
    extensions: dict[str, object] = {"sni_hostname": host} if parsed.scheme.lower() == "https" else {}
    return pinned_url, parsed.netloc, extensions


def validate_url(
    url: str,
    policy: EgressPolicy | None = None,
    resolver: Resolver | None = None,
) -> tuple[str, list[str]]:
    """Validate scheme, port, domain policy, and every resolved IPv4/IPv6 address."""
    policy = policy or EgressPolicy()
    if any(ch in url for ch in ("\t", "\r", "\n", "\x00")):
        raise SSRFError("URL contains disallowed control characters")
    parsed = urlparse(url)
    scheme = parsed.scheme.lower()
    if scheme not in policy.allowed_schemes:
        raise SSRFError(f"scheme {scheme!r} is not allowed")
    if parsed.username is not None or parsed.password is not None:
        raise SSRFError("URLs with embedded credentials are not allowed")

    host = (parsed.hostname or "").rstrip(".").lower()
    if not host:
        raise SSRFError("URL must include a hostname")

    try:
        port = parsed.port if parsed.port is not None else _DEFAULT_PORTS[scheme]
    except (ValueError, KeyError) as exc:
        raise SSRFError(f"invalid port in URL: {exc}") from exc
    if port not in policy.allowed_ports:
        raise SSRFError(f"port {port} is not allowed")

    if any(_domain_matches(host, d) for d in policy.blocked_domains):
        raise SSRFError(f"domain {host!r} is blocked")
    if policy.allowed_domains is not None and not any(_domain_matches(host, d) for d in policy.allowed_domains):
        raise SSRFError(f"domain {host!r} is not in allowlist")

    ips = (resolver or _default_resolve)(host, port)
    if not ips:
        raise SSRFError(f"no IP addresses resolved for {host!r}")
    for ip in ips:
        if not is_public_ip(ip):
            raise SSRFError(f"resolved address {ip!r} for {host!r} is not public")
    return url, ips


def _check_content_encoding_and_length(resp: httpx.Response, max_bytes: int) -> None:
    enc = resp.headers.get("content-encoding", "").strip().lower()
    if enc and enc != "identity":
        raise SSRFError(f"unsupported Content-Encoding {enc!r} rejected")
    raw_cl = resp.headers.get("content-length", "")
    if raw_cl.isascii() and raw_cl.isdigit() and int(raw_cl) > max_bytes:
        raise SSRFError(f"response exceeded max_bytes limit ({max_bytes})")


def _read_bounded(resp: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    if resp.is_stream_consumed:
        data = resp.content
        if len(data) > max_bytes:
            raise SSRFError(f"response exceeded max_bytes limit ({max_bytes})")
        return data
    chunks: list[bytes] = []
    total = 0
    for chunk in resp.iter_raw(chunk_size=65536):
        if time.monotonic() > deadline:
            raise SSRFError("request exceeded total timeout deadline")
        total += len(chunk)
        if total > max_bytes:
            raise SSRFError(f"response exceeded max_bytes limit ({max_bytes})")
        chunks.append(chunk)
    return b"".join(chunks)


def _check_connected_peer(resp: httpx.Response) -> None:
    stream = resp.extensions.get("network_stream")
    if stream is None:
        return
    peer = stream.get_extra_info("peername")
    if isinstance(peer, tuple) and peer and not is_public_ip(str(peer[0])):
        raise SSRFError(f"connected peer IP {peer[0]!r} is not public")


def _strip_sensitive_headers(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() not in _SENSITIVE_HEADERS}


def _strip_host_header(headers: dict[str, str]) -> dict[str, str]:
    return {k: v for k, v in headers.items() if k.lower() != "host"}


def _prepare_hop_headers(headers: dict[str, str], host_header: str | None) -> dict[str, str]:
    cleaned = {
        k: v
        for k, v in headers.items()
        if k.lower() not in {"host", "accept-encoding", "connection"}
    }
    cleaned["Accept-Encoding"] = "identity"
    cleaned["Connection"] = "close"
    if host_header is not None:
        cleaned["Host"] = host_header
    return cleaned


def _check_redirect_target(
    resp: httpx.Response,
    validated_url: str,
    cur_origin: tuple[str, str, int],
    req_headers: dict[str, str],
    hop: int,
    max_redirects: int,
) -> tuple[str, dict[str, str]]:
    location = resp.headers.get("location")
    if not location:
        raise SSRFError(f"redirect status {resp.status_code} missing Location header")
    if hop >= max_redirects:
        raise SSRFError(f"exceeded max_redirects ({max_redirects})")
    next_url = urljoin(validated_url, location)
    try:
        next_origin = _origin(next_url)
    except (KeyError, ValueError) as exc:
        raise SSRFError(f"invalid redirect target: {exc}") from exc
    if next_origin != cur_origin:
        req_headers = _strip_sensitive_headers(req_headers)
    return next_url, req_headers


def safe_fetch(
    url: str,
    policy: EgressPolicy | None = None,
    resolver: Resolver | None = None,
    transport: httpx.BaseTransport | None = None,
    headers: dict[str, str] | None = None,
    deadline: float | None = None,
) -> FetchedResponse:
    """Fetch a URL enforcing egress policy, IP pinning, size limits, deadline, and redirect validation."""
    policy = policy or EgressPolicy()
    current_url = url
    req_headers = _strip_host_header(dict(headers or {}))
    effective_deadline = deadline if deadline is not None else (time.monotonic() + policy.timeout_s)

    with httpx.Client(
        follow_redirects=False,
        timeout=policy.timeout_s,
        transport=transport,
        trust_env=False,
    ) as client:
        for hop in range(policy.max_redirects + 1):
            remaining = effective_deadline - time.monotonic()
            if remaining <= 0:
                raise SSRFError("request exceeded total timeout deadline")
            validated_url, ips = validate_url(current_url, policy=policy, resolver=resolver)
            cur_origin = _origin(validated_url)

            if transport is None:
                target_url, host_header, extensions = _pin_request_target(validated_url, ips[0])
                hop_headers = _prepare_hop_headers(req_headers, host_header)
            else:
                target_url, extensions = validated_url, {}
                hop_headers = _prepare_hop_headers(req_headers, None)

            with client.stream(
                "GET",
                target_url,
                headers=hop_headers,
                extensions=extensions,
                timeout=remaining,
            ) as resp:
                _check_connected_peer(resp)
                if resp.status_code in _REDIRECT_CODES:
                    current_url, req_headers = _check_redirect_target(
                        resp, validated_url, cur_origin, req_headers, hop, policy.max_redirects
                    )
                    continue
                resp.raise_for_status()
                _check_content_encoding_and_length(resp, policy.max_bytes)
                body = _read_bounded(resp, policy.max_bytes, effective_deadline)
                return FetchedResponse(
                    url=validated_url,
                    status_code=resp.status_code,
                    content_type=resp.headers.get("content-type", ""),
                    body=body,
                    resolved_ips=tuple(ips),
                )
    raise SSRFError("redirect limit exceeded")


async def _aread_bounded(resp: httpx.Response, max_bytes: int, deadline: float) -> bytes:
    if resp.is_stream_consumed:
        data = resp.content
        if len(data) > max_bytes:
            raise SSRFError(f"response exceeded max_bytes limit ({max_bytes})")
        return data
    chunks: list[bytes] = []
    total = 0
    async for chunk in resp.aiter_raw(chunk_size=65536):
        if time.monotonic() > deadline:
            raise SSRFError("request exceeded total timeout deadline")
        total += len(chunk)
        if total > max_bytes:
            raise SSRFError(f"response exceeded max_bytes limit ({max_bytes})")
        chunks.append(chunk)
    return b"".join(chunks)


async def async_safe_fetch(
    url: str,
    policy: EgressPolicy | None = None,
    resolver: Resolver | None = None,
    transport: httpx.AsyncBaseTransport | httpx.BaseTransport | None = None,
    headers: dict[str, str] | None = None,
    deadline: float | None = None,
) -> FetchedResponse:
    """Async counterpart to `safe_fetch`, running DNS resolution off the event loop with timeout."""
    policy = policy or EgressPolicy()
    current_url = url
    req_headers = _strip_host_header(dict(headers or {}))
    effective_deadline = deadline if deadline is not None else (time.monotonic() + policy.timeout_s)

    async with httpx.AsyncClient(
        follow_redirects=False,
        timeout=policy.timeout_s,
        transport=transport,  # type: ignore[arg-type]
        trust_env=False,
    ) as client:
        for hop in range(policy.max_redirects + 1):
            remaining = effective_deadline - time.monotonic()
            if remaining <= 0:
                raise SSRFError("request exceeded total timeout deadline")
            try:
                loop = asyncio.get_running_loop()
                validated_url, ips = await asyncio.wait_for(
                    loop.run_in_executor(_DNS_EXECUTOR, validate_url, current_url, policy, resolver),
                    timeout=remaining,
                )
            except TimeoutError as exc:
                raise SSRFError("request exceeded total timeout deadline") from exc
            remaining = effective_deadline - time.monotonic()
            if remaining <= 0:
                raise SSRFError("request exceeded total timeout deadline")
            cur_origin = _origin(validated_url)

            if transport is None:
                target_url, host_header, extensions = _pin_request_target(validated_url, ips[0])
                hop_headers = _prepare_hop_headers(req_headers, host_header)
            else:
                target_url, extensions = validated_url, {}
                hop_headers = _prepare_hop_headers(req_headers, None)

            async with client.stream(
                "GET",
                target_url,
                headers=hop_headers,
                extensions=extensions,
                timeout=remaining,
            ) as resp:
                _check_connected_peer(resp)
                if resp.status_code in _REDIRECT_CODES:
                    current_url, req_headers = _check_redirect_target(
                        resp, validated_url, cur_origin, req_headers, hop, policy.max_redirects
                    )
                    continue
                resp.raise_for_status()
                _check_content_encoding_and_length(resp, policy.max_bytes)
                body = await _aread_bounded(resp, policy.max_bytes, effective_deadline)
                return FetchedResponse(
                    url=validated_url,
                    status_code=resp.status_code,
                    content_type=resp.headers.get("content-type", ""),
                    body=body,
                    resolved_ips=tuple(ips),
                )
    raise SSRFError("redirect limit exceeded")
