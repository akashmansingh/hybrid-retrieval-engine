"""Safe, deterministic file parser for live document uploads (PDF, TXT, MD, HTML).

Enforces strict size caps, allowed extensions, and clean text extraction without
logging document contents or leaking tenant data.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Final

from pypdf import PdfReader
from pypdf.errors import PdfReadError

ALLOWED_EXTENSIONS: Final[frozenset[str]] = frozenset({".pdf", ".txt", ".md", ".markdown", ".html", ".htm"})
DEFAULT_MAX_UPLOAD_BYTES: Final[int] = 10 * 1024 * 1024  # 10 MiB
MAX_PDF_PAGES: Final[int] = 200
_SLUG_RE: Final[re.Pattern[str]] = re.compile(r"[^a-z0-9]+")
_WHITESPACE_RE: Final[re.Pattern[str]] = re.compile(r"[ \t]+")
_NEWLINES_RE: Final[re.Pattern[str]] = re.compile(r"\n{3,}")


class UploadValidationError(ValueError):
    """Raised when an uploaded file fails validation or cannot be parsed."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True, slots=True)
class ParsedUpload:
    """Normalized upload output ready for the chunker and dual index."""

    doc_id: str
    filename: str
    extension: str
    text: str
    byte_size: int
    page_count: int | None = None


class _VisibleHTMLTextExtractor(HTMLParser):
    """Extract visible body text from HTML while ignoring scripts and styles."""

    _SKIP_TAGS: Final[frozenset[str]] = frozenset({"script", "style", "noscript", "svg", "head", "nav", "footer"})
    _BLOCK_TAGS: Final[frozenset[str]] = frozenset(
        {"p", "div", "section", "article", "li", "br", "tr", "h1", "h2", "h3", "h4", "h5", "h6"}
    )

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._skip_depth = 0
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS:
            self._skip_depth += 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t in self._SKIP_TAGS and self._skip_depth > 0:
            self._skip_depth -= 1
        elif self._skip_depth == 0 and t in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def get_text(self) -> str:
        return "".join(self._parts)


def slugify_identifier(raw: str, max_len: int = 64, field_name: str = "doc_id") -> str:
    """Convert any filename stem, tenant name, or group label into a clean slug."""
    cleaned = _SLUG_RE.sub("-", raw.strip().lower()).strip("-")
    if not cleaned:
        raise UploadValidationError(f"{field_name} must contain at least one alphanumeric character.", status_code=422)
    return cleaned[:max_len].rstrip("-")


def slugify_doc_id(raw: str, max_len: int = 64) -> str:
    return slugify_identifier(raw, max_len=max_len, field_name="doc_id")


def _normalize_text(raw: str) -> str:
    text = raw.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    text = _WHITESPACE_RE.sub(" ", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = _NEWLINES_RE.sub("\n\n", text).strip()
    return text


def _extract_pdf(payload: bytes) -> tuple[str, int]:
    try:
        reader = PdfReader(io.BytesIO(payload))
    except (PdfReadError, Exception) as exc:
        raise UploadValidationError("Invalid or corrupted PDF file.", status_code=422) from exc

    if reader.is_encrypted:
        raise UploadValidationError("Encrypted PDFs are not supported.", status_code=422)

    page_count = len(reader.pages)
    if page_count == 0:
        raise UploadValidationError("PDF contains no pages.", status_code=422)
    if page_count > MAX_PDF_PAGES:
        raise UploadValidationError(f"PDF exceeds the {MAX_PDF_PAGES}-page limit.", status_code=413)

    pages: list[str] = []
    for page in reader.pages:
        extracted = page.extract_text() or ""
        if extracted.strip():
            pages.append(extracted)
    return "\n\n".join(pages), page_count


def _extract_html(payload: bytes) -> str:
    decoded = _decode_text(payload)
    parser = _VisibleHTMLTextExtractor()
    parser.feed(decoded)
    parser.close()
    return parser.get_text()


def _decode_text(payload: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            return payload.decode(encoding)
        except UnicodeDecodeError:
            continue
    raise UploadValidationError("File is not valid readable text.", status_code=422)


def infer_extension(filename: str, content_type: str | None = None, payload: bytes = b"") -> str:
    """Resolve extension from filename, PDF magic bytes, or HTTP Content-Type."""
    ext = Path(filename or "").suffix.lower()
    if ext in ALLOWED_EXTENSIONS:
        return ext
    if payload.startswith(b"%PDF-"):
        return ".pdf"
    ct = (content_type or "").split(";")[0].strip().lower()
    if ct == "application/pdf":
        return ".pdf"
    if ct in {"text/html", "application/xhtml+xml"}:
        return ".html"
    if ct in {"text/markdown", "text/x-markdown"}:
        return ".md"
    if ct.startswith("text/"):
        return ".txt"
    return ext


def parse_uploaded_bytes(
    filename: str,
    payload: bytes,
    *,
    doc_id: str | None = None,
    content_type: str | None = None,
    max_bytes: int = DEFAULT_MAX_UPLOAD_BYTES,
) -> ParsedUpload:
    """Validate and extract normalized plain text from an uploaded file or URL response."""
    safe_name = Path(filename or "document.txt").name.strip() or "document.txt"

    byte_size = len(payload)
    if byte_size == 0:
        raise UploadValidationError("Uploaded file is empty.", status_code=400)
    if byte_size > max_bytes:
        raise UploadValidationError(f"File exceeds maximum size of {max_bytes} bytes.", status_code=413)

    ext = infer_extension(safe_name, content_type=content_type, payload=payload)
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise UploadValidationError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.", status_code=415)

    resolved_id = slugify_doc_id(doc_id) if doc_id else slugify_doc_id(Path(safe_name).stem or "document")

    page_count: int | None = None
    if ext == ".pdf":
        raw_text, page_count = _extract_pdf(payload)
    elif ext in {".html", ".htm"}:
        raw_text = _extract_html(payload)
    else:
        raw_text = _decode_text(payload)

    normalized = _normalize_text(raw_text)
    if not normalized:
        raise UploadValidationError(
            "No extractable text found in file (scanned image PDFs need OCR before upload).",
            status_code=422,
        )

    return ParsedUpload(
        doc_id=resolved_id,
        filename=safe_name,
        extension=ext,
        text=normalized,
        byte_size=byte_size,
        page_count=page_count,
    )
