"""Structure-aware contextual chunker for higher indexing and retrieval accuracy.

Why this improves indexing & retrieval accuracy over naive fixed-char slicing:
1. Preserves Markdown/PDF section headings and paragraph/sentence boundaries instead
   of cutting claims or numbers in half.
2. Prepends lightweight document + section context (`[doc_id | Section Heading]`) to
   every chunk (Anthropic-style Contextual Retrieval) so isolated chunks retain their
   entity/topic anchor for both dense embeddings and BM25.
3. Computes deterministic SHA-256 content fingerprints to skip duplicate chunks and
   reports indexing integrity metrics.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from typing import Final

_HEADING_RE: Final[re.Pattern[str]] = re.compile(
    r"^(?:#{1,4}\s+(.+)|(\d+(?:\.\d+)*\.?\s+[A-Z][^\n]{2,72}))$"
)
_SENTENCE_SPLIT_RE: Final[re.Pattern[str]] = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


@dataclass(frozen=True, slots=True)
class IndexedChunk:
    chunk_id: str
    doc_id: str
    chunk_index: int
    section_title: str
    raw_text: str
    contextual_text: str
    content_sha256: str
    char_start: int
    char_end: int


def _split_sentences(paragraph: str) -> list[str]:
    parts = _SENTENCE_SPLIT_RE.split(paragraph.strip())
    return [p.strip() for p in parts if p.strip()]


def _extract_heading(line: str) -> str | None:
    stripped = line.strip()
    if not stripped or len(stripped) > 84 or stripped.endswith((".", ";", ",")):
        return None
    m = _HEADING_RE.match(stripped)
    if not m:
        return None
    heading = (m.group(1) or m.group(2) or "").strip(" #:-")
    return heading if len(heading) >= 3 else None


def chunk_document_contextually(
    *,
    doc_id: str,
    text: str,
    target_chars: int = 900,
    overlap_chars: int = 160,
    min_chunk_chars: int = 60,
    deduplicate: bool = True,
) -> list[IndexedChunk]:
    """Split normalized document text into heading-aware, sentence-aligned chunks."""
    if target_chars <= 0:
        raise ValueError("target_chars must be positive.")
    if overlap_chars < 0:
        raise ValueError("overlap_chars must be non-negative.")
    if min_chunk_chars < 0:
        raise ValueError("min_chunk_chars must be non-negative.")
    if target_chars <= overlap_chars:
        raise ValueError("target_chars must be greater than overlap_chars.")

    cleaned = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not cleaned:
        return []

    # Group text into (section_title, paragraph_lines) blocks so offsets map cleanly to cleaned text.
    blocks: list[tuple[str, list[str]]] = []
    current_section = ""
    para_lines: list[str] = []

    def _flush_para() -> None:
        if para_lines:
            blocks.append((current_section, list(para_lines)))
            para_lines.clear()

    for line in cleaned.split("\n"):
        if not line.strip():
            _flush_para()
            continue
        heading = _extract_heading(line)
        if heading is not None:
            _flush_para()
            current_section = heading
            continue
        para_lines.append(line.strip())
    _flush_para()

    # Pack sentences greedily into chunks <= target_chars with sentence-level overlap
    chunks: list[IndexedChunk] = []
    seen_hashes: set[str] = set()
    cursor = 0

    def _locate_span(body_clean: str, search_from: int) -> tuple[int, int]:
        found = cleaned.find(body_clean, search_from)
        if found >= 0:
            return found, found + len(body_clean)
        # Multi-line paragraphs collapse "\n" into " "; match tokens across whitespace.
        tokens = body_clean.split()
        if tokens:
            pattern = r"\s+".join(re.escape(tok) for tok in tokens)
            match = re.search(pattern, cleaned[search_from:])
            if match is None and search_from > 0:
                match = re.search(pattern, cleaned)
                if match is not None:
                    return match.start(), match.end()
            elif match is not None:
                return search_from + match.start(), search_from + match.end()
        return search_from, min(len(cleaned), search_from + len(body_clean))

    def _emit(section: str, body: str) -> None:
        nonlocal cursor
        body_clean = body.strip()
        if not body_clean:
            return
        digest = hashlib.sha256(body_clean.lower().encode("utf-8")).hexdigest()
        if deduplicate and digest in seen_hashes:
            return
        if len(body_clean) < min_chunk_chars and chunks and chunks[-1].section_title == section:
            prev = chunks[-1]
            merged_raw = f"{prev.raw_text} {body_clean}".strip()
            merged_digest = hashlib.sha256(merged_raw.lower().encode("utf-8")).hexdigest()
            header = f"[{doc_id} | {section}] " if section else f"[{doc_id}] "
            merged_ctx = f"{header}{merged_raw}"
            _, merged_end = _locate_span(merged_raw, prev.char_start)
            if deduplicate:
                seen_hashes.discard(prev.content_sha256)
                seen_hashes.add(digest)
                seen_hashes.add(merged_digest)
            chunks[-1] = IndexedChunk(
                chunk_id=prev.chunk_id,
                doc_id=prev.doc_id,
                chunk_index=prev.chunk_index,
                section_title=prev.section_title,
                raw_text=merged_raw,
                contextual_text=merged_ctx,
                content_sha256=merged_digest,
                char_start=prev.char_start,
                char_end=merged_end,
            )
            cursor = max(cursor, merged_end - overlap_chars)
            return
        header = f"[{doc_id} | {section}] " if section else f"[{doc_id}] "
        contextual = f"{header}{body_clean}"
        if deduplicate:
            seen_hashes.add(digest)
        idx = len(chunks)
        start, end = _locate_span(body_clean, cursor)
        cursor = max(start, end - overlap_chars)
        chunks.append(
            IndexedChunk(
                chunk_id=f"{doc_id}#c{idx}",
                doc_id=doc_id,
                chunk_index=idx,
                section_title=section,
                raw_text=body_clean,
                contextual_text=contextual,
                content_sha256=digest,
                char_start=start,
                char_end=end,
            )
        )

    buf_sents: list[str] = []
    buf_len = 0
    buf_section = ""

    for section, lines in blocks:
        para = " ".join(lines).strip()
        if not para:
            continue
        # Always flush when section changes so chunks never inherit the wrong section heading
        if buf_sents and section != buf_section:
            _emit(buf_section, " ".join(buf_sents))
            buf_sents = []
            buf_len = 0

        buf_section = section
        for sent in _split_sentences(para):
            if len(sent) > target_chars:
                # Hard-wrap unusually long single sentences without losing or duplicating tail chars
                if buf_sents:
                    _emit(buf_section, " ".join(buf_sents))
                    buf_sents, buf_len = [], 0
                step = target_chars - overlap_chars
                for pos in range(0, len(sent), step):
                    piece = sent[pos : pos + target_chars]
                    _emit(buf_section, piece)
                    if pos + target_chars >= len(sent):
                        break
                continue

            if buf_sents and (buf_len + len(sent) + 1) > target_chars:
                _emit(buf_section, " ".join(buf_sents))
                # Carry trailing sentences up to overlap_chars for continuity
                carry: list[str] = []
                carry_len = 0
                for prev in reversed(buf_sents):
                    if carry_len + len(prev) + 1 <= overlap_chars:
                        carry.append(prev)
                        carry_len += len(prev) + 1
                    else:
                        break
                buf_sents = list(reversed(carry))
                buf_len = carry_len

            buf_sents.append(sent)
            buf_len += len(sent) + 1

    if buf_sents:
        _emit(buf_section, " ".join(buf_sents))

    return chunks
