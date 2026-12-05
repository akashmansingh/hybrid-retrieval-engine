"""Unit tests for real-time document analysis, upload parsing, and SSRF protection."""

from __future__ import annotations

import pytest

from ingest.doc_analyzer import analyze_document_text
from ingest.upload_parser import UploadValidationError, parse_uploaded_bytes
from ingest.url_fetcher import validate_public_url


def test_analyzer_extracts_keywords_and_queries() -> None:
    text = (
        "Transformer Architecture Overview\n\n"
        "Self-attention computes scaled dot-product attention across query, key, and value matrices. "
        "Multi-head self-attention allows the transformer encoder to attend to multiple subspaces simultaneously. "
        "Positional encoding injects sequence order without recurrent layers."
    )
    analysis = analyze_document_text(text)
    assert analysis.word_count > 25
    assert analysis.est_read_minutes == 1
    assert any("attention" in kw for kw in analysis.top_keywords)
    assert len(analysis.suggested_queries) >= 1
    assert analysis.excerpt.startswith("Transformer Architecture")


def test_upload_parser_infers_pdf_from_magic_bytes() -> None:
    with pytest.raises(UploadValidationError) as exc_info:
        parse_uploaded_bytes("arxiv-paper", b"%PDF-1.7-corrupted")
    assert exc_info.value.status_code == 422


@pytest.mark.parametrize(
    "bad_url",
    [
        "file:///etc/passwd",
        "http://127.0.0.1:8000/health",
        "http://localhost/admin",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.0.0.1/internal",
        "http://192.168.1.5/secret.pdf",
        "http://user:pass@example.com/doc.pdf",
    ],
)
def test_ssrf_blocks_private_and_non_http_urls(bad_url: str) -> None:
    with pytest.raises(UploadValidationError):
        validate_public_url(bad_url)
