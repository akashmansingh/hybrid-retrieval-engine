"""SSRF-hardened public URL fetcher for real-time internet document ingestion.

Consolidates all egress, DNS rebinding, redirect, port, and IP-range checks onto
`security.ssrf` (`validate_url` and `async_safe_fetch`).
"""

from __future__ import annotations

import asyncio
import re
from pathlib import Path
from typing import Final
from urllib.parse import parse_qs, urlparse, urlsplit

import httpx

from ingest.upload_parser import DEFAULT_MAX_UPLOAD_BYTES, ParsedUpload, UploadValidationError, parse_uploaded_bytes
from security.ssrf import EgressPolicy, SSRFError, async_safe_fetch, validate_url

_MAX_REDIRECTS = 5
_FETCH_TIMEOUT_SECONDS = 15.0
_BLOCKED_DOMAINS = frozenset({"localhost", "metadata.google.internal", "local"})
_GDRIVE_FILE_PATH_RE: Final[re.Pattern[str]] = re.compile(r"^/file/(?:u/\d+/)?d/([A-Za-z0-9_-]{10,128})(?:/|$)")
_GDRIVE_ID_RE: Final[re.Pattern[str]] = re.compile(r"\A[A-Za-z0-9_-]{10,128}\Z")


def _policy(*, max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES) -> EgressPolicy:
    return EgressPolicy(
        allowed_schemes=frozenset({"http", "https"}),
        allowed_ports=frozenset({80, 443}),
        blocked_domains=_BLOCKED_DOMAINS,
        max_redirects=_MAX_REDIRECTS,
        timeout_s=_FETCH_TIMEOUT_SECONDS,
        max_bytes=max_bytes,
    )


def normalize_public_url(url: str) -> tuple[str, bool]:
    """Normalize public Google Drive share/viewer links to direct-download URLs."""
    raw = (url or "").strip()
    try:
        parts = urlsplit(raw)
    except ValueError:
        return raw, False
    if parts.scheme.lower() in {"http", "https"} and (parts.hostname or "").lower() == "drive.google.com":
        match = _GDRIVE_FILE_PATH_RE.match(parts.path)
        file_id = match.group(1) if match else None
        if file_id is None and parts.path in {"/open", "/uc"}:
            candidate = (parse_qs(parts.query).get("id") or [None])[0]
            if candidate and _GDRIVE_ID_RE.match(candidate):
                file_id = candidate
        if file_id is not None:
            return f"https://drive.google.com/uc?export=download&id={file_id}", True
    return raw, False


def validate_public_url(url: str) -> str:
    """Validate scheme, port, hostname, and resolved DNS addresses against SSRF."""
    raw, _ = normalize_public_url(url)
    try:
        validated, _ = validate_url(raw, policy=_policy())
        return validated
    except SSRFError as exc:
        raise UploadValidationError("URL is not allowed by egress policy.", status_code=400) from exc


def _filename_from_url(url: str, content_type: str | None, *, body: bytes = b"") -> str:
    parsed = urlparse(url)
    candidate = Path(parsed.path.rstrip("/")).name
    if not candidate:
        candidate = parsed.hostname or "web-document"
    if "." not in candidate:
        ct = (content_type or "").split(";")[0].strip().lower()
        if ct == "application/pdf" or body.startswith(b"%PDF-"):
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
    """Fetch a public URL safely via `security.ssrf.async_safe_fetch` and parse its bytes off the event loop."""
    raw, is_gdrive = normalize_public_url(url)
    headers = {"User-Agent": "HybridRetrievalEngine/1.0 (+public-doc-ingest)"}
    try:
        resp = await async_safe_fetch(raw, policy=_policy(max_bytes=max_bytes), headers=headers)
    except SSRFError as exc:
        msg = str(exc)
        if msg.startswith("response exceeded max_bytes"):
            raise UploadValidationError(f"Remote document exceeds maximum size of {max_bytes} bytes.", status_code=413) from exc
        if msg == "request exceeded total timeout deadline":
            raise UploadValidationError("Timed out while fetching remote URL.", status_code=504) from exc
        if msg.startswith(("redirect ", "exceeded max_redirects", "invalid redirect")):
            raise UploadValidationError("Invalid or excessive redirects while fetching URL.", status_code=502) from exc
        raise UploadValidationError("URL is not allowed by egress policy.", status_code=400) from exc
    except httpx.TimeoutException as exc:
        raise UploadValidationError("Timed out while fetching remote URL.", status_code=504) from exc
    except httpx.HTTPStatusError as exc:
        raise UploadValidationError(
            f"Remote server returned HTTP {exc.response.status_code}.",
            status_code=502,
        ) from exc
    except httpx.HTTPError as exc:
        raise UploadValidationError(f"Failed to fetch URL: {type(exc).__name__}", status_code=502) from exc

    ct = (resp.content_type or "").split(";")[0].strip().lower()
    if is_gdrive and ct in {"text/html", "application/xhtml+xml"} and not resp.body.startswith(b"%PDF-"):
        raise UploadValidationError(
            "Google Drive link did not return a direct downloadable file (ensure sharing is set to "
            "'Anyone with the link' and the file is under the size limit).",
            status_code=422,
        )

    filename = _filename_from_url(resp.url, resp.content_type, body=resp.body)
    parsed = await asyncio.to_thread(
        parse_uploaded_bytes,
        filename,
        resp.body,
        doc_id=doc_id,
        content_type=resp.content_type,
        max_bytes=max_bytes,
    )
    return parsed, resp.url
