"""SSRF-hardened public URL fetcher for real-time internet document ingestion.

Allows users to paste any public PDF, TXT, Markdown, or HTML URL (such as an
arXiv paper, IETF RFC, or GitHub README) while blocking loopback, link-local,
private network, and cloud metadata destinations.
"""

from __future__ import annotations

import ipaddress
import socket
from pathlib import Path
from urllib.parse import urljoin, urlparse

import httpx

from ingest.upload_parser import DEFAULT_MAX_UPLOAD_BYTES, ParsedUpload, UploadValidationError, parse_uploaded_bytes

_MAX_REDIRECTS = 5
_FETCH_TIMEOUT_SECONDS = 15.0


def _assert_public_ip(ip_str: str) -> None:
    ip = ipaddress.ip_address(ip_str)
    if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped is not None:
        ip = ip.ipv4_mapped
    if (
        ip.is_private
        or ip.is_loopback
        or ip.is_link_local
        or ip.is_multicast
        or ip.is_reserved
        or ip.is_unspecified
    ):
        raise UploadValidationError("Blocked URL pointing to a non-public or internal IP address.", status_code=400)


def validate_public_url(url: str) -> str:
    """Validate scheme, hostname, and resolved DNS addresses against SSRF."""
    raw = (url or "").strip()
    parsed = urlparse(raw)
    if parsed.scheme not in {"http", "https"}:
        raise UploadValidationError("Only http:// and https:// URLs are supported.", status_code=400)
    if not parsed.hostname:
        raise UploadValidationError("URL must include a valid hostname.", status_code=400)
    if parsed.username or parsed.password:
        raise UploadValidationError("URLs containing embedded credentials are not allowed.", status_code=400)

    host = parsed.hostname.lower().strip(".")
    if host in {"localhost", "metadata.google.internal"} or host.endswith(".local"):
        raise UploadValidationError("Local or internal hostnames are blocked.", status_code=400)

    try:
        _assert_public_ip(host)
    except ValueError:
        try:
            infos = socket.getaddrinfo(
                host,
                parsed.port or (443 if parsed.scheme == "https" else 80),
                type=socket.SOCK_STREAM,
            )
        except socket.gaierror as exc:
            raise UploadValidationError(f"Could not resolve hostname '{host}'.", status_code=400) from exc
        if not infos:
            raise UploadValidationError(f"Hostname '{host}' resolved to no addresses.", status_code=400)
        for info in infos:
            _assert_public_ip(str(info[4][0]))

    return raw


def _resolve_and_pin_url(url: str) -> tuple[str, str, str | None]:
    """Validate URL and pin the resolved public IP to prevent DNS rebinding TOCTOU."""
    clean_url = validate_public_url(url)
    parsed = urlparse(clean_url)
    host = (parsed.hostname or "").lower().strip(".")
    try:
        ipaddress.ip_address(host)
        return clean_url, parsed.netloc, None
    except ValueError:
        infos = socket.getaddrinfo(
            host,
            parsed.port or (443 if parsed.scheme == "https" else 80),
            type=socket.SOCK_STREAM,
        )
        pinned_ip = str(infos[0][4][0])
        _assert_public_ip(pinned_ip)
        ip_host = f"[{pinned_ip}]" if ":" in pinned_ip else pinned_ip
        netloc = f"{ip_host}:{parsed.port}" if parsed.port else ip_host
        pinned_url = parsed._replace(netloc=netloc).geturl()
        sni = host if parsed.scheme == "https" else None
        return pinned_url, parsed.netloc, sni


def _filename_from_url(url: str, content_type: str | None) -> str:
    parsed = urlparse(url)
    candidate = Path(parsed.path.rstrip("/")).name
    if not candidate:
        candidate = parsed.hostname or "web-document"
    if "." not in candidate:
        ct = (content_type or "").split(";")[0].strip().lower()
        if ct == "application/pdf":
            candidate += ".pdf"
        elif ct in {"text/html", "application/xhtml+xml"}:
            candidate += ".html"
        else:
            candidate += ".txt"
    return candidate


async def fetch_and_parse_url(
    url: str,
    *,
    doc_id: str | None = None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> tuple[ParsedUpload, str]:
    """Fetch a public URL safely (re-checking redirects) and parse its bytes."""
    current_url = validate_public_url(url)
    headers = {"User-Agent": "HybridRetrievalEngine/1.0 (+public-doc-ingest)"}

    async with httpx.AsyncClient(timeout=_FETCH_TIMEOUT_SECONDS, follow_redirects=False, headers=headers) as client:
        for _ in range(_MAX_REDIRECTS + 1):
            pinned_url, host_header, sni_hostname = _resolve_and_pin_url(current_url)
            req_headers = {"Host": host_header}
            extensions = {"sni_hostname": sni_hostname} if sni_hostname else {}
            try:
                async with client.stream("GET", pinned_url, headers=req_headers, extensions=extensions) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        location = resp.headers.get("location")
                        if not location:
                            raise UploadValidationError("Redirect response missing Location header.", status_code=502)
                        current_url = validate_public_url(urljoin(current_url, location))
                        continue

                    if resp.status_code >= 400:
                        raise UploadValidationError(
                            f"Remote server returned HTTP {resp.status_code}.",
                            status_code=502,
                        )

                    content_length = resp.headers.get("content-length")
                    if content_length and content_length.isdigit() and int(content_length) > max_bytes:
                        raise UploadValidationError(
                            f"Remote document exceeds maximum size of {max_bytes} bytes.",
                            status_code=413,
                        )

                    chunks: list[bytes] = []
                    total = 0
                    async for chunk in resp.aiter_bytes(chunk_size=65536):
                        total += len(chunk)
                        if total > max_bytes:
                            raise UploadValidationError(
                                f"Remote document exceeds maximum size of {max_bytes} bytes.",
                                status_code=413,
                            )
                        chunks.append(chunk)

                    content_type = resp.headers.get("content-type")
                    payload = b"".join(chunks)
                    filename = _filename_from_url(current_url, content_type)
                    parsed = parse_uploaded_bytes(
                        filename,
                        payload,
                        doc_id=doc_id,
                        content_type=content_type,
                        max_bytes=max_bytes,
                    )
                    return parsed, current_url
            except UploadValidationError:
                raise
            except httpx.TimeoutException as exc:
                raise UploadValidationError("Timed out while fetching remote URL.", status_code=504) from exc
            except httpx.HTTPError as exc:
                raise UploadValidationError(f"Failed to fetch URL: {exc}", status_code=502) from exc

    raise UploadValidationError("Too many redirects while fetching URL.", status_code=502)
