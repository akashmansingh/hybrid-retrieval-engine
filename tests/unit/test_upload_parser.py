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
