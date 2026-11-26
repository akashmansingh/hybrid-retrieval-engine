"""Loaders that turn a source (file, PDF, web page) into plain text.

These are library functions for ingestion tooling and are NOT exposed through the HTTP API. `load_url`
fetches whatever URL it is given; if it is ever exposed to users it must first block private and
link-local addresses (SSRF).
"""

from __future__ import annotations

from collections.abc import Callable
from html.parser import HTMLParser
from pathlib import Path


class LoaderError(Exception):
    """A source could not be read or produced no usable text."""


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "template"}

    def __init__(self) -> None:
        super().__init__()
        self._depth = 0
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        if tag in self._SKIP:
            self._depth += 1

    def handle_endtag(self, tag: str) -> None:
        if tag in self._SKIP and self._depth:
            self._depth -= 1

    def handle_data(self, data: str) -> None:
        if not self._depth and data.strip():
            self.parts.append(data.strip())


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    parser.feed(html)
    parser.close()
    return " ".join(parser.parts)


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
    import httpx

    resp = httpx.get(url, timeout=timeout, follow_redirects=True)
    resp.raise_for_status()
    return resp.headers.get("content-type", ""), resp.text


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
