"""Query understanding and rewriting. The original query is always kept so rewriting cannot lose recall."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from retrieval.text import content_tokens, tokenize

FOLLOW_UP_WORDS = frozenset({"it", "its", "that", "this", "they", "them", "those", "these", "there", "he", "she"})
QUESTION_WORDS = frozenset({"what", "which", "who", "when", "where", "why", "how", "can", "does", "is", "are"})


class Rewriter(Protocol):
    def rewrite(self, query: str, history: Sequence[str] = ()) -> list[str]: ...


def detect_intent(query: str) -> str:
    """'keyword' for id-like or code-like lookups, 'question' for questions, otherwise 'statement'."""
    tokens = tokenize(query)
    if any(any(ch.isdigit() for ch in t) and any(ch.isalpha() for ch in t) for t in tokens) or any(
        len(t) >= 12 for t in tokens
    ):
        return "keyword"
    if query.strip().endswith("?") or (tokens and tokens[0] in QUESTION_WORDS):
        return "question"
    return "statement"


class RuleBasedRewriter:
    """Contextual rewriting from history plus a stopword-free keyword variant. Returns at most 3 queries."""

    def rewrite(self, query: str, history: Sequence[str] = ()) -> list[str]:
        base = " ".join(query.split())
        variants = [base]

        content = content_tokens(base)
        is_follow_up = len(content) <= 3 or bool(FOLLOW_UP_WORDS & set(tokenize(base)))
        if history and is_follow_up:
            context = content_tokens(history[-1])[:6]
            if context:
                variants.append(f"{base} {' '.join(context)}")

        keyword = " ".join(content)
        if keyword:
            variants.append(keyword)

        unique: list[str] = []
        for v in variants:
            if v and v not in unique:
                unique.append(v)
        return unique[:3]
