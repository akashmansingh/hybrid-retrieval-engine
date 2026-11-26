"""Sliding-window chunker. Window and overlap are measured in words."""

from __future__ import annotations


def chunk_text(text: str, max_words: int = 120, overlap: int = 20) -> list[str]:
    if max_words <= 0 or overlap < 0 or overlap >= max_words:
        raise ValueError("need max_words > 0 and 0 <= overlap < max_words")
    words = text.split()
    if not words:
        return []
    if len(words) <= max_words:
        return [" ".join(words)]

    step = max_words - overlap
    chunks: list[str] = []
    start = 0
    while True:
        chunks.append(" ".join(words[start : start + max_words]))
        if start + max_words >= len(words):
            return chunks
        start += step
