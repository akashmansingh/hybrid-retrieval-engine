"""Unit tests for live document upload parsing and validation."""

from __future__ import annotations

import io

import pytest
from pypdf import PdfWriter

from ingest.upload_parser import UploadValidationError, parse_uploaded_bytes, slugify_doc_id


def _make_blank_pdf_bytes() -> bytes:
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)
    return buf.getvalue()


def test_parse_txt_and_auto_slug_doc_id() -> None:
    parsed = parse_uploaded_bytes("Q4 Refund Policy (Final).txt", b"Refunds are valid for 30 days.\r\n\r\nNo exceptions.")
    assert parsed.doc_id == "q4-refund-policy-final"
    assert parsed.extension == ".txt"
    assert "Refunds are valid for 30 days." in parsed.text
    assert "\r" not in parsed.text


def test_parse_markdown_with_explicit_doc_id() -> None:
    parsed = parse_uploaded_bytes("notes.md", b"# Policy\n\nLaptops ship on day 1.", doc_id="Laptop_Policy!!")
    assert parsed.doc_id == "laptop-policy"
    assert "Laptops ship on day 1." in parsed.text


def test_parse_html_strips_script_and_style() -> None:
    html = b"<html><head><style>body{color:red}</style><script>alert(1)</script></head><body><h1>FAQ</h1><p>Ships in 2 days.</p></body></html>"
    parsed = parse_uploaded_bytes("faq.html", html)
    assert "FAQ" in parsed.text
    assert "Ships in 2 days." in parsed.text
    assert "alert(1)" not in parsed.text
    assert "color:red" not in parsed.text


def test_rejects_unsupported_extension() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("malware.exe", b"MZ...")
    assert exc_info.value.status_code == 415


def test_rejects_oversized_upload_with_413() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("big.txt", b"a" * 1025, max_bytes=1024)
    assert exc_info.value.status_code == 413


def test_rejects_empty_file() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("empty.txt", b"")
    assert exc_info.value.status_code == 400


def test_rejects_corrupt_pdf() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("broken.pdf", b"%PDF-not-actually-a-valid-pdf")
    assert exc_info.value.status_code == 422


def test_rejects_image_only_or_blank_pdf() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("scan.pdf", _make_blank_pdf_bytes())
    assert exc_info.value.status_code == 422


def test_slugify_rejects_non_alnum() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        slugify_doc_id("!!!")
    assert exc_info.value.status_code == 422


def test_exe_with_text_content_type_and_binary_bytes_rejected() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("payload.exe", b"hello world", content_type="text/plain")
    assert exc_info.value.status_code == 415

    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("junk.txt", b"\x80\x81\x82\x83\xfe\xff")
    assert exc_info.value.status_code == 422


def test_html_skips_hidden_and_embedded_elements() -> None:
    html = (
        b"<html><head><title>HiddenTitle</title></head><body>"
        b"<template>HiddenTpl</template><iframe src='x'>HiddenFrame</iframe>"
        b"<div hidden><p>HiddenAttr</p></div>"
        b"<div style='display: none'>HiddenDisplay</div>"
        b"<span style='visibility:hidden'>HiddenVis</span>"
        b"<p>VisibleBody</p></body></html>"
    )
    parsed = parse_uploaded_bytes("page.html", html)
    assert "VisibleBody" in parsed.text
    for hidden in ("HiddenTitle", "HiddenTpl", "HiddenFrame", "HiddenAttr", "HiddenDisplay", "HiddenVis"):
        assert hidden not in parsed.text


def test_pdf_extracted_char_cap_enforced(monkeypatch) -> None:
    from ingest import upload_parser as up

    monkeypatch.setattr(up, "MAX_EXTRACTED_CHARS", 10)
    writer = PdfWriter()
    writer.add_blank_page(width=200, height=200)
    buf = io.BytesIO()
    writer.write(buf)

    class FakePage:
        def extract_text(self):
            return "A" * 20

    class FakeReader:
        is_encrypted = False
        pages = [FakePage()]

        def __init__(self, stream):
            pass

    monkeypatch.setattr(up, "PdfReader", FakeReader)
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("bomb.pdf", buf.getvalue())
    assert exc_info.value.status_code == 413


@pytest.mark.parametrize(
    "bad_url",
    [
        "https://example.com:99999/doc.txt",
        "http://example.com:0/doc.txt",
        "https://100.64.0.1/doc.txt",
        "http://[64:ff9b::127.0.0.1]/doc.txt",
        "https://example.com:8443/doc.txt",
    ],
)
def test_url_fetcher_rejects_bad_ports_cgnat_and_nat64_with_400(bad_url: str) -> None:
    from ingest.url_fetcher import validate_public_url

    with pytest.raises(UploadValidationError) as exc_info:
        validate_public_url(bad_url)
    assert exc_info.value.status_code == 400


def test_html_nested_hidden_and_css_comment_bypass_and_loaders_mismatched_tag() -> None:
    from ingest.loaders import html_to_text

    nested = b"<div hidden><div>x</div>SECRET_ONE</div><div style='dis/*x*/play:none'>SECRET_TWO</div><p>OK_BODY</p>"
    parsed = parse_uploaded_bytes("nest.html", nested)
    assert "OK_BODY" in parsed.text
    assert "SECRET_ONE" not in parsed.text
    assert "SECRET_TWO" not in parsed.text

    leaked = html_to_text("<template></script>INJECTED_PROMPT</template><div aria-hidden='true'>HIDDEN</div><p>SAFE</p>")
    assert "SAFE" in leaked
    assert "INJECTED_PROMPT" not in leaked
    assert "HIDDEN" not in leaked


def test_pdf_extract_text_error_returns_422(monkeypatch) -> None:
    from pypdf.errors import PdfReadError

    from ingest import upload_parser as up

    class BadPage:
        def extract_text(self):
            raise PdfReadError("corrupt stream")

    class FakeReader:
        is_encrypted = False
        pages = [BadPage()]

        def __init__(self, stream):
            pass

    monkeypatch.setattr(up, "PdfReader", FakeReader)
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("bad.pdf", _make_blank_pdf_bytes())
    assert exc_info.value.status_code == 422


def test_google_drive_url_rewrite_fetches_pdf_and_rejects_html_login_page(monkeypatch) -> None:
    import asyncio
    from ingest import url_fetcher as uf
    from security.ssrf import FetchedResponse

    # Build minimal valid PDF bytes with extractable text by mocking PdfReader for clean deterministic bytes.
    seen_urls: list[str] = []

    class TextPage:
        def extract_text(self):
            return "Quarterly earnings report from Google Drive PDF."

    class TextPdfReader:
        is_encrypted = False
        pages = [TextPage()]

        def __init__(self, stream):
            pass

    from ingest import upload_parser as up

    monkeypatch.setattr(up, "PdfReader", TextPdfReader)

    async def fake_fetch_pdf(url: str, *, policy=None, headers=None):
        seen_urls.append(url)
        return FetchedResponse(
            url="https://drive.usercontent.google.com/download?id=1AbCdEfGhIjKlMnOp&export=download",
            status_code=200,
            content_type="application/octet-stream",
            body=b"%PDF-1.4\n%fake-pdf-payload",
            resolved_ips=("142.250.1.100",),
        )

    monkeypatch.setattr(uf, "async_safe_fetch", fake_fetch_pdf)

    parsed, final_url = asyncio.run(
        uf.fetch_and_parse_url("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view?usp=sharing")
    )
    assert seen_urls == ["https://drive.google.com/uc?export=download&id=1AbCdEfGhIjKlMnOp"]
    assert final_url.startswith("https://drive.usercontent.google.com/")
    assert parsed.extension == ".pdf"
    assert "Google Drive PDF" in parsed.text

    # Also test /open?id=... and /file/u/0/d/.../view normalization.
    asyncio.run(uf.fetch_and_parse_url("https://drive.google.com/open?id=2ZyXwVuTsRqPoNmLk"))
    asyncio.run(uf.fetch_and_parse_url("https://drive.google.com/file/u/0/d/3AbCdEfGhIjKlMnOp/edit"))
    assert seen_urls[1] == "https://drive.google.com/uc?export=download&id=2ZyXwVuTsRqPoNmLk"
    assert seen_urls[2] == "https://drive.google.com/uc?export=download&id=3AbCdEfGhIjKlMnOp"

    # Private/login HTML response from Google Drive must fail clearly with 422 instead of indexing HTML.
    async def fake_fetch_html(url: str, *, policy=None, headers=None):
        return FetchedResponse(
            url=url,
            status_code=200,
            content_type="text/html; charset=utf-8",
            body=b"<html><body>Sign in to Google Drive</body></html>",
            resolved_ips=("142.250.1.100",),
        )

    monkeypatch.setattr(uf, "async_safe_fetch", fake_fetch_html)
    with pytest.raises(UploadValidationError) as exc_info:
        asyncio.run(uf.fetch_and_parse_url("https://drive.google.com/file/d/1AbCdEfGhIjKlMnOp/view"))
    assert exc_info.value.status_code == 422
    assert "Anyone with the link" in str(exc_info.value)


