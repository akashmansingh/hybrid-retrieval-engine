"""Tests for structure-aware contextual chunker invariants."""

from __future__ import annotations

import hashlib

import pytest

from ingest.semantic_chunker import chunk_document_contextually


def test_rejects_invalid_chunk_sizing_parameters() -> None:
    with pytest.raises(ValueError, match="target_chars"):
        chunk_document_contextually(doc_id="d1", text="Hello world.", target_chars=0, overlap_chars=-1)
    with pytest.raises(ValueError, match="overlap_chars"):
        chunk_document_contextually(doc_id="d1", text="Hello world.", target_chars=100, overlap_chars=-5)
    with pytest.raises(ValueError, match="min_chunk_chars"):
        chunk_document_contextually(doc_id="d1", text="Hello world.", target_chars=100, overlap_chars=10, min_chunk_chars=-1)
    with pytest.raises(ValueError, match="greater than overlap_chars"):
        chunk_document_contextually(doc_id="d1", text="Hello world.", target_chars=100, overlap_chars=100)


def test_multiline_paragraph_offsets_match_source_text() -> None:
    text = (
        "# Overview\n"
        "First line of the paragraph\n"
        "continues onto a second line.\n\n"
        "Second paragraph starts here\n"
        "and ends right here."
    )
    chunks = chunk_document_contextually(
        doc_id="doc-offsets",
        text=text,
        target_chars=70,
        overlap_chars=0,
        min_chunk_chars=1,
    )
    assert len(chunks) >= 2
    for ch in chunks:
        assert 0 <= ch.char_start < ch.char_end <= len(text), ch
        # Offsets should span from the start of the first word to the end of the last word
        assert text[ch.char_start : ch.char_end].startswith(ch.raw_text.split()[0]), ch
        assert text[ch.char_start : ch.char_end].endswith(ch.raw_text.split()[-1]), ch


def test_hard_wrap_does_not_duplicate_trailing_slice() -> None:
    long_sentence = "".join(f"w{i:03d}" for i in range(60)) + "Z"  # 241 chars, no spaces
    chunks = chunk_document_contextually(
        doc_id="wrap",
        text=long_sentence,
        target_chars=100,
        overlap_chars=20,
        min_chunk_chars=10,
    )
    # Step = 80: slices [0:100], [80:180], [160:241] — must stop before [240:241] tail duplication
    assert len(chunks) == 3
    assert chunks[-1].raw_text == long_sentence[160:241]
    assert chunks[-1].raw_text.endswith("Z")
    assert chunks[-1].raw_text.count("Z") == 1


def test_short_chunk_merge_updates_seen_hashes_and_skips_duplicate_body() -> None:
    # A duplicate short fragment matching an earlier chunk should be deduplicated before merging,
    # and the merged chunk's digest must prevent re-emitting an identical merged chunk later.
    repeated = "This is a repeated short tail sentence."
    text = (
        f"# Sec\n"
        f"{repeated}\n\n"
        f"Here is a longer opening sentence that fills out most of the chunk budget comfortably.\n\n"
        f"{repeated}"
    )
    chunks = chunk_document_contextually(
        doc_id="dedup",
        text=text,
        target_chars=110,
        overlap_chars=0,
        min_chunk_chars=50,
        deduplicate=True,
    )
    # Verify content_sha256 matches raw_text.lower() for every emitted chunk
    for ch in chunks:
        expected = hashlib.sha256(ch.raw_text.lower().encode("utf-8")).hexdigest()
        assert ch.content_sha256 == expected
    # Duplicate short chunk should not appear twice inside the document
    total_occurrences = sum(ch.raw_text.count(repeated) for ch in chunks)
    assert total_occurrences == 1
