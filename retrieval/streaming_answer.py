"""Server-Sent Events (SSE) token streaming for /answer/stream with Gemini Flash.

Uses Google AI Studio's `streamGenerateContent?alt=sse` endpoint directly over
`httpx` (zero extra SDK dependency), defaulting to `HRE_LLM_MODEL` /
`HRE_GEMINI_MODEL` / `gemini-3.6-flash`, and falling back gracefully to chunked
extractive streaming when running offline without an API key.
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Any, AsyncIterator, Callable, Iterable, Sequence

import httpx

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
GEMINI_STREAM_URL = (
    "https://generativelanguage.googleapis.com/v1beta/models/{model}:streamGenerateContent?alt=sse"
)


def resolve_gemini_model(model_override: str | None = None) -> str:
    """Resolve Gemini model consistently with retrieval/llm.py & retrieval/pipeline.py."""
    for candidate in (
        model_override,
        os.getenv("HRE_LLM_MODEL"),
        os.getenv("HRE_GEMINI_MODEL"),
    ):
        if candidate and candidate.strip().startswith("gemini-"):
            return candidate.strip()
    return DEFAULT_GEMINI_MODEL


def sse_event(event: str, payload: dict[str, Any]) -> str:
    """Format a single Server-Sent Event frame."""
    return f"event: {event}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def parse_gemini_sse_data_line(line: str) -> str:
    """Extract text delta from one Gemini `streamGenerateContent?alt=sse` line."""
    stripped = line.strip()
    if not stripped.startswith("data:"):
        return ""
    raw_json = stripped[5:].strip()
    if not raw_json or raw_json == "[DONE]":
        return ""
    try:
        payload = json.loads(raw_json)
    except json.JSONDecodeError:
        return ""

    candidates = payload.get("candidates")
    if not isinstance(candidates, list) or not candidates:
        return ""
    first = candidates[0]
    if not isinstance(first, dict):
        return ""
    content = first.get("content")
    if not isinstance(content, dict):
        return ""
    parts = content.get("parts")
    if not isinstance(parts, list):
        return ""
    return "".join(str(p.get("text", "")) for p in parts if isinstance(p, dict))


def build_grounded_prompt(query: str, chunks: Sequence[dict[str, Any]]) -> str:
    """Build a strict citation-grounded prompt from ACL-verified chunks."""
    context_lines: list[str] = []
    for idx, ch in enumerate(chunks, start=1):
        doc_id = str(ch.get("doc_id", "unknown"))
        chunk_id = str(ch.get("chunk_id", f"c{idx}"))
        text = str(ch.get("text", "")).strip()
        context_lines.append(f"[{idx}] ({doc_id} / {chunk_id}): {text}")

    joined = "\n\n".join(context_lines)
    return (
        "Answer the user question using ONLY the provided source passages below. "
        "Cite supporting passages inline using [1], [2], etc. "
        "If the passages do not contain enough information, state clearly that the answer is not in the provided documents.\n\n"
        f"Sources:\n{joined}\n\n"
        f"Question: {query}\nAnswer:"
    )


async def stream_gemini_tokens(
    query: str,
    chunks: Sequence[dict[str, Any]],
    *,
    api_key: str | None = None,
    model: str | None = None,
    timeout_s: float = 45.0,
) -> AsyncIterator[str]:
    """Stream text deltas token-by-token from Google AI Studio REST SSE API."""
    key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY") or ""
    if not key:
        raise RuntimeError("GEMINI_API_KEY / GOOGLE_API_KEY is not set.")

    chosen_model = resolve_gemini_model(model)
    url = GEMINI_STREAM_URL.format(model=chosen_model)
    prompt = build_grounded_prompt(query, chunks)

    body: dict[str, Any] = {
        "contents": [{"role": "user", "parts": [{"text": prompt}]}],
        "generationConfig": {"temperature": 0.2, "maxOutputTokens": 1024},
    }

    async with httpx.AsyncClient(timeout=timeout_s) as client:
        async with client.stream(
            "POST",
            url,
            headers={"x-goog-api-key": key, "content-type": "application/json"},
            json=body,
        ) as resp:
            if resp.status_code >= 400:
                err_body = (await resp.aread()).decode("utf-8", errors="replace")
                raise RuntimeError(f"Gemini stream error {resp.status_code}: {err_body[:300]}")
            async for line in resp.aiter_lines():
                delta = parse_gemini_sse_data_line(line)
                if delta:
                    yield delta


async def stream_answer_sse(
    *,
    query: str,
    chunks: Sequence[dict[str, Any]],
    fallback_answer_fn: Callable[[str, Sequence[dict[str, Any]]], str],
    use_llm: bool | None = None,
    model: str | None = None,
) -> AsyncIterator[str]:
    """Yield SSE frames: `citations` -> `token`* -> `done`.

    Callers MUST pass only ACL-rechecked chunks (AGENTS.md Invariant 3).
    """
    citations = [
        {"index": i, "doc_id": str(ch.get("doc_id", "unknown")), "chunk_id": str(ch.get("chunk_id", f"c{i}"))}
        for i, ch in enumerate(chunks, start=1)
    ]
    yield sse_event("citations", {"citations": citations})

    if not chunks:
        yield sse_event("token", {"delta": "No readable passages matched your question."})
        yield sse_event("done", {"provider": "none", "citation_count": 0})
        return

    has_gemini_key = bool(os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"))
    should_use_llm = (os.getenv("HRE_ANSWERER", "extractive").lower() == "llm") if use_llm is None else use_llm

    if should_use_llm and has_gemini_key:
        try:
            async for delta in stream_gemini_tokens(query, chunks, model=model):
                yield sse_event("token", {"delta": delta})
            yield sse_event(
                "done",
                {"provider": "gemini", "model": resolve_gemini_model(model), "citation_count": len(citations)},
            )
            return
        except Exception as exc:
            yield sse_event("meta", {"fallback": True, "reason": str(exc)})

    text = str(fallback_answer_fn(query, chunks))
    words: Iterable[str] = text.split(" ")
    buf: list[str] = []
    for w in words:
        buf.append(w)
        if len(buf) >= 4:
            yield sse_event("token", {"delta": " ".join(buf) + " "})
            buf.clear()
            await asyncio.sleep(0.01)
    if buf:
        yield sse_event("token", {"delta": " ".join(buf)})
    yield sse_event("done", {"provider": "extractive", "citation_count": len(citations)})
