"""Loaders that turn a source (file, PDF, web page) into plain text.

These are library functions for ingestion tooling. `load_url`'s default fetcher delegates to
`security.ssrf.safe_fetch` (blocking private, loopback, link-local, NAT64, and redirect SSRF).
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ingest.upload_parser import _VisibleHTMLTextExtractor


class LoaderError(Exception):
    """A source could not be read or produced no usable text."""


def html_to_text(html: str) -> str:
    parser = _VisibleHTMLTextExtractor()
    parser.feed(html)
    parser.close()
    return " ".join(parser.get_text().split())


def load_text(path: str | Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError as exc:
        raise LoaderError(f"cannot read {path}: {exc}") from exc


def load_pdf(path: str | Path) -> str:
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        text = " ".join((page.extract_text() or "").strip() for page in reader.pages)
    except Exception as exc:  # noqa: BLE001 - pypdf raises many types for malformed files
        raise LoaderError(f"cannot read PDF {path}: {exc}") from exc
    if not text.strip():
        raise LoaderError(f"PDF {path} has no extractable text (scanned? needs OCR)")
    return text


def _default_fetch(url: str, timeout: float) -> tuple[str, str]:
    from security.ssrf import EgressPolicy, safe_fetch

    resp = safe_fetch(url, policy=EgressPolicy(timeout_s=timeout))
    return resp.content_type, resp.text


def load_url(
    url: str,
    fetch: Callable[[str, float], tuple[str, str]] | None = None,
    timeout: float = 15.0,
) -> str:
    """Fetch a page and return its visible text. `fetch(url, timeout)` returns (content_type, body)."""
    try:
        content_type, body = (fetch or _default_fetch)(url, timeout)
    except Exception as exc:  # noqa: BLE001 - network, status and decoding errors all mean "could not load"
        raise LoaderError(f"cannot fetch {url}: {exc}") from exc
    text = html_to_text(body) if "html" in content_type.lower() else body
    if not text.strip():
        raise LoaderError(f"{url} returned no text")
    return text


def load_path(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        return load_pdf(path)
    if suffix in {".html", ".htm"}:
        return html_to_text(load_text(path))
    return load_text(path)
