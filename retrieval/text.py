"""Tokenization shared by BM25, reranking, rewriting and answer extraction."""

from __future__ import annotations

import re

STOPWORDS = frozenset(
    """a an the and or but if of to in on at by for with from as is are was were be been being do does did
    what which who whom whose when where why how this that these those it its i you he she they we me my
    your our their can could should would will shall may might must about into over under than then so
    not no yes""".split()
)

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


def content_tokens(text: str) -> list[str]:
    """Tokens without stopwords. Falls back to all tokens if the text is only stopwords."""
    tokens = tokenize(text)
    kept = [t for t in tokens if t not in STOPWORDS]
    return kept or tokens
