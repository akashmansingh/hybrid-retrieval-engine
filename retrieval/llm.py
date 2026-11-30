"""Optional LLM backends for rewriting and answering. Not used by the offline defaults.

Enable with TENANTRAG_REWRITER=llm and/or TENANTRAG_ANSWERER=llm, plus ANTHROPIC_API_KEY. Every call is
guarded by the pipeline: errors and malformed output fall back to the rule-based rewriter or the
extractive answerer instead of failing the request.
"""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from typing import Protocol

from core.reliability import retry


class LLMError(Exception):
    """The model call failed or returned output that cannot be used."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 700) -> str: ...


class AnthropicClient:
    def __init__(self, model: str, timeout_s: float = 30.0) -> None:
        import anthropic

        self._client = anthropic.Anthropic(timeout=timeout_s, max_retries=0)  # one retry layer only: retry() below
        self._model = model

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
        def call() -> str:
            msg = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

        try:
            return retry(call, attempts=3, base_delay_s=0.5)
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"LLM call failed: {exc}") from exc


REWRITE_SYSTEM = (
    "You rewrite search queries for a document retrieval system. Return ONLY a JSON array of at most 3 "
    "strings: a clear standalone version of the query, then optionally 1-2 expansions using synonyms. "
    "Use the conversation history only to resolve references such as 'it' or 'that'. Do not answer the question."
)


class LLMRewriter:
    def __init__(self, client: LLMClient) -> None:
        self._client = client

    def rewrite(self, query: str, history: Sequence[str] = ()) -> list[str]:
        raw = self._client.complete(REWRITE_SYSTEM, json.dumps({"query": query, "history": list(history)[-5:]}), 200)
        raw = re.sub(r"^```(?:json)?|```$", "", raw.strip(), flags=re.MULTILINE).strip()
        try:
            parsed = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise LLMError("rewriter returned non-JSON output") from exc
        if (
            not isinstance(parsed, list)
            or not parsed
            or not all(isinstance(q, str) and 0 < len(q) <= 300 for q in parsed)
        ):
            raise LLMError("rewriter returned malformed queries")
        variants = [query] + [q for q in parsed[:3] if q != query]
        return variants[:3]
