"""Fast, deterministic offline document analyzer for real-time workspace updates.

Runs immediately on every uploaded document (PDF, TXT, MD, HTML, or URL) to
compute corpus statistics, salient keywords, and suggested search queries
derived strictly from the uploaded text — zero pre-seeded data, zero LLM latency.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from typing import Final

_WORD_RE: Final[re.Pattern[str]] = re.compile(r"[A-Za-z][A-Za-z0-9\-]{2,}")
_HEADING_RE: Final[re.Pattern[str]] = re.compile(r"^(?:#{1,4}\s+|\d+(?:\.\d+)*\.?\s+)?([A-Z][A-Za-z0-9 ,:/\-]{4,72})$")

_STOPWORDS: Final[frozenset[str]] = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were", "have", "has",
        "had", "not", "but", "can", "will", "would", "could", "should", "may", "might", "must",
        "our", "your", "their", "they", "them", "these", "those", "which", "who", "whom", "what",
        "when", "where", "why", "how", "all", "any", "both", "each", "more", "most", "other",
        "some", "such", "only", "own", "same", "than", "too", "very", "just", "into", "over",
        "after", "before", "between", "under", "again", "further", "then", "once", "here", "there",
        "about", "above", "below", "through", "during", "while", "using", "used", "use", "also",
        "been", "being", "does", "did", "doing", "its", "per", "via", "within", "without", "upon",
        "table", "figure", "section", "page", "pages", "et", "al", "http", "https", "www", "com",
        "org", "pdf", "html", "text", "document", "file", "data", "information", "system", "based",
        "one", "two", "three", "first", "second", "new", "well", "many", "much", "make", "made",
        "show", "shown", "shows", "see", "like", "example", "including", "however", "therefore",
        "because", "since", "although", "though", "whereas", "still", "even",
    }
)


@dataclass(frozen=True, slots=True)
class DocumentAnalysis:
    """Real-time metadata extracted from an uploaded document."""

    word_count: int
    char_count: int
    est_read_minutes: int
    top_keywords: tuple[str, ...]
    suggested_queries: tuple[str, ...]
    excerpt: str


def _extract_headings(text: str, max_items: int = 3) -> list[str]:
    headings: list[str] = []
    seen: set[str] = set()
    for raw_line in text.splitlines()[:120]:
        line = raw_line.strip()
        if not line or len(line) < 6 or len(line) > 76:
            continue
        if line.endswith((".", ";", ",")):
            continue
        match = _HEADING_RE.match(line)
        if not match:
            continue
        candidate = re.sub(r"\s+", " ", match.group(1)).strip(" -:")
        words = candidate.split()
        if len(words) < 2 or len(words) > 8:
            continue
        low = candidate.lower()
        if low in seen or low in {"abstract", "introduction", "references", "conclusion", "appendix", "contents"}:
            continue
        seen.add(low)
        headings.append(candidate)
        if len(headings) >= max_items:
            break
    return headings


def _extract_keywords_and_bigrams(text: str, top_k: int = 6) -> tuple[list[str], list[str]]:
    tokens = [t.lower().strip("-") for t in _WORD_RE.findall(text)]
    filtered = [t for t in tokens if len(t) >= 3 and t not in _STOPWORDS and not t.isdigit()]
    if not filtered:
        return [], []

    unigram_counts = Counter(filtered)
    bigram_counts: Counter[str] = Counter()
    for a, b in zip(filtered, filtered[1:]):
        if a != b:
            bigram_counts[f"{a} {b}"] += 1

    top_unigrams = [w for w, _ in unigram_counts.most_common(top_k)]
    top_bigrams = [bg for bg, c in bigram_counts.most_common(6) if c >= 2][:3]
    return top_unigrams, top_bigrams


def _make_excerpt(text: str, max_chars: int = 220) -> str:
    flat = re.sub(r"\s+", " ", text).strip()
    if len(flat) <= max_chars:
        return flat
    return flat[: max_chars - 1].rsplit(" ", 1)[0].rstrip(",;:") + "..."


def analyze_document_text(text: str, *, max_keywords: int = 6, max_queries: int = 3) -> DocumentAnalysis:
    """Analyze normalized document text into keywords, read stats, and suggested queries."""
    words = text.split()
    word_count = len(words)
    char_count = len(text)
    est_read_minutes = max(1, math.ceil(word_count / 220))

    keywords, bigrams = _extract_keywords_and_bigrams(text, top_k=max_keywords)
    headings = _extract_headings(text, max_items=max_queries)

    suggestions: list[str] = []
    seen_q: set[str] = set()

    def _add_suggestion(q: str) -> None:
        cleaned = q.strip()
        key = cleaned.lower()
        if cleaned and key not in seen_q and len(suggestions) < max_queries:
            seen_q.add(key)
            suggestions.append(cleaned)

    for bg in bigrams:
        _add_suggestion(bg)
    for h in headings:
        _add_suggestion(h.lower())
    if len(keywords) >= 2:
        _add_suggestion(f"{keywords[0]} {keywords[1]}")
    for kw in keywords:
        _add_suggestion(kw)

    return DocumentAnalysis(
        word_count=word_count,
        char_count=char_count,
        est_read_minutes=est_read_minutes,
        top_keywords=tuple(keywords[:max_keywords]),
        suggested_queries=tuple(suggestions[:max_queries]),
        excerpt=_make_excerpt(text),
    )
