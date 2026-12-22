"""Optional LLM backends for rewriting and answering. Not used by the offline defaults.

Enable with HRE_REWRITER=llm and/or HRE_ANSWERER=llm, plus ANTHROPIC_API_KEY or GEMINI_API_KEY.
Every call is guarded by the pipeline: errors and malformed output fall back to the rule-based
rewriter or the extractive answerer instead of failing the request.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Sequence
from typing import Final, Protocol

import httpx

from core.reliability import retry

DEFAULT_GEMINI_MODEL: Final[str] = "gemini-3.5-flash-lite"
GEMINI_MODEL_RE: Final[re.Pattern[str]] = re.compile(r"\Agemini-[A-Za-z0-9._-]+\Z")
BLOCKED_FINISH_REASONS: Final[frozenset[str]] = frozenset(
    {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII"}
)
_OUTER_CODE_FENCE: Final[re.Pattern[str]] = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.DOTALL)


class LLMError(Exception):
    """The model call failed or returned output that cannot be used."""


class LLMClient(Protocol):
    def complete(self, system: str, user: str, max_tokens: int = 700) -> str: ...


def validate_gemini_model(model: str) -> str:
    """Validate Gemini model identifier so it cannot alter the REST endpoint URL path."""
    cleaned = model.strip()
    if not GEMINI_MODEL_RE.match(cleaned) or ".." in cleaned:
        raise LLMError(f"Invalid Gemini model name: {model!r}")
    return cleaned


class AnthropicClient:
    def __init__(self, model: str, timeout_s: float = 30.0) -> None:
        import anthropic  # type: ignore[import-not-found]

        self._api_status_error = getattr(anthropic, "APIStatusError", ())
        self._http_client = httpx.Client(timeout=timeout_s, trust_env=False, follow_redirects=False)
        self._client = anthropic.Anthropic(
            base_url="https://api.anthropic.com",
            http_client=self._http_client,
            timeout=timeout_s,
            max_retries=0,  # one retry layer only: retry() below
        )
        self._model = model

    def close(self) -> None:
        self._http_client.close()

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
        def call() -> str:
            msg = self._client.messages.create(
                model=self._model,
                max_tokens=max_tokens,
                system=system,
                messages=[{"role": "user", "content": user}],
            )
            return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")

        def call_with_status_filter() -> str:
            try:
                return call()
            except Exception as exc:  # noqa: BLE001
                status = getattr(exc, "status_code", None)
                if isinstance(status, int) and 400 <= status < 500 and status != 429:
                    raise LLMError(f"Anthropic client error {status}") from exc
                raise

        try:
            retry_types: tuple[type[BaseException], ...] = (
                (TimeoutError, ConnectionError, OSError, self._api_status_error)
                if isinstance(self._api_status_error, type)
                else (TimeoutError, ConnectionError, OSError)
            )
            return retry(
                call_with_status_filter,
                attempts=3,
                base_delay_s=0.5,
                retry_on=retry_types,
            )
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"LLM call failed: {type(exc).__name__}") from exc


class GeminiClient:
    """Google AI Studio (Gemini) REST client implementing `LLMClient`."""

    def __init__(self, model: str = DEFAULT_GEMINI_MODEL, timeout_s: float = 25.0) -> None:
        api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        if not api_key:
            raise LLMError("GEMINI_API_KEY (or GOOGLE_API_KEY) must be set for GeminiClient")
        self._api_key = api_key
        self._model = validate_gemini_model(model)
        self._client = httpx.Client(
            headers={"x-goog-api-key": self._api_key, "content-type": "application/json"},
            timeout=timeout_s,
            trust_env=False,
        )

    def close(self) -> None:
        self._client.close()

    def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
        url = f"https://generativelanguage.googleapis.com/v1beta/models/{self._model}:generateContent"
        payload = {
            "systemInstruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {"maxOutputTokens": max_tokens},
        }

        def call() -> str:
            resp = self._client.post(url, json=payload)
            if 400 <= resp.status_code < 500 and resp.status_code != 429:
                raise LLMError(f"Gemini client error {resp.status_code}")
            resp.raise_for_status()
            try:
                data = resp.json()
            except ValueError as exc:
                raise LLMError("Gemini returned non-JSON response") from exc
            if not isinstance(data, dict):
                raise LLMError("Gemini returned unexpected JSON payload")
            candidates = data.get("candidates") or []
            if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
                raise LLMError("Gemini returned no candidates")
            first = candidates[0]
            finish_reason = first.get("finishReason")
            if isinstance(finish_reason, str) and finish_reason.upper() in BLOCKED_FINISH_REASONS:
                raise LLMError(f"Gemini response blocked: {finish_reason}")
            parts = (first.get("content") or {}).get("parts") or []
            if not isinstance(parts, list):
                return ""
            return "".join(
                p["text"]
                for p in parts
                if isinstance(p, dict) and not p.get("thought") and isinstance(p.get("text"), str)
            )

        try:
            return retry(call, attempts=3, base_delay_s=0.5, retry_on=(httpx.HTTPError,))
        except LLMError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise LLMError(f"Gemini LLM call failed: {type(exc).__name__}") from exc


REWRITE_SYSTEM = (
    "You rewrite search queries for a document retrieval system. Return ONLY a JSON array of at most 3 "
    "strings: a clear standalone version of the query, then optionally 1-2 expansions using synonyms. "
    "Use the conversation history only to resolve references such as 'it' or 'that'. Do not answer the question."
)


class LLMRewriter:
    def __init__(self, client: LLMClient) -> None:
        self._client = client

    def rewrite(self, query: str, history: Sequence[str] = ()) -> list[str]:
        raw = self._client.complete(REWRITE_SYSTEM, json.dumps({"query": query, "history": list(history)[-5:]}), 512)
        stripped = raw.strip()
        match = _OUTER_CODE_FENCE.match(stripped)
        if match:
            stripped = match.group(1).strip()
        try:
            parsed = json.loads(stripped)
        except json.JSONDecodeError as exc:
            raise LLMError("rewriter returned non-JSON output") from exc
        if not isinstance(parsed, list) or not parsed:
            raise LLMError("rewriter returned malformed queries")
        cleaned: list[str] = []
        for item in parsed:
            if not isinstance(item, str):
                raise LLMError("rewriter returned malformed queries")
            q = item.strip()
            if not q or len(q) > 300:
                raise LLMError("rewriter returned malformed queries")
            cleaned.append(q)
        variants = [query] + [q for q in cleaned[:3] if q != query]
        return variants[:3]
