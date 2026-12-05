"""Unit tests confirming the clean live website UI matches all simplification goals."""

from __future__ import annotations

from pathlib import Path

UI_DIR = Path(__file__).resolve().parents[2] / "ui" / "static"


def test_clean_index_html_structure() -> None:
    html = (UI_DIR / "index.html").read_text(encoding="utf-8")

    # Required elements present
    assert 'placeholder="Ask the documents"' in html
    assert 'data-mode="vector"' in html
    assert 'data-mode="hybrid"' in html
    assert 'data-mode="hybrid_rerank"' in html
    assert 'data-mode="hybrid_rerank_rewrite"' in html
    assert 'id="mode-hint"' in html
    assert 'id="upload-submit-btn"' in html
    assert 'id="answer-output"' in html

    # Removed clutter must stay absent
    lowered = html.lower()
    for removed in [
        "workspace / tenant",
        "allowed access groups",
        "document id (optional)",
        "who can see what",
        "backend evaluation & security outcomes",
        "hide route",
        "route-trace",
        "active-jwt-strip",
    ]:
        assert removed not in lowered, f"Found unexpected removed element in index.html: {removed}"


def test_clean_app_js_uses_concise_status_and_no_raw_trace() -> None:
    js = (UI_DIR / "app.js").read_text(encoding="utf-8")
    assert "Ready —" in js
    assert "route-trace" not in js
    assert "eval-summary" not in js
