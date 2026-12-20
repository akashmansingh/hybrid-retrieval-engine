"""Unit tests for LLMClient implementations and LLMRewriter hardening."""

from __future__ import annotations

import json
import sys
import types

import httpx
import pytest

from retrieval import llm as llm_mod
from retrieval.llm import AnthropicClient, GeminiClient, LLMError, LLMRewriter


class _FakeResponse:
    def __init__(self, status_code: int, body: object) -> None:
        self.status_code = status_code
        self._body = body
        self.text = body if isinstance(body, str) else json.dumps(body)

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            raise httpx.HTTPStatusError("err", request=httpx.Request("POST", "https://example.com"), response=httpx.Response(self.status_code))

    def json(self) -> object:
        if isinstance(self._body, str):
            return json.loads(self._body)
        return self._body


def test_gemini_client_validates_model_and_handles_null_thought_and_finish_reason(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    for bad in ("gemini-foo/../bar", "gpt-4", "gemini-2.5?key=1", ""):
        with pytest.raises(LLMError, match="model"):
            GeminiClient(model=bad)

    seen_kwargs: dict = {}
    seen_payload: dict = {}
    next_resp = _FakeResponse(
        200,
        {
            "candidates": [
                {
                    "finishReason": "STOP",
                    "content": {
                        "parts": [
                            {"text": "hidden thinking", "thought": True},
                            {"text": None},
                            {"text": "real answer"},
                        ]
                    },
                }
            ]
        },
    )

    class FakeClient:
        def __init__(self, **kwargs):
            seen_kwargs.update(kwargs)

        def post(self, url, json=None):
            seen_payload.clear()
            seen_payload.update(json or {})
            return next_resp

    monkeypatch.setattr(llm_mod.httpx, "Client", FakeClient)
    client = GeminiClient(model="gemini-3.5-flash-lite")
    out = client.complete("sys", "usr")
    assert out == "real answer"
    assert "None" not in out
    assert "hidden thinking" not in out
    assert seen_kwargs.get("trust_env") is False
    assert "thinkingConfig" not in seen_payload.get("generationConfig", {})

    next_resp = _FakeResponse(200, {"candidates": [{"finishReason": "SAFETY", "content": {"parts": [{"text": "x"}]}}]})
    with pytest.raises(LLMError, match="SAFETY"):
        client.complete("sys", "usr")

    next_resp = _FakeResponse(200, "not-json{{")
    with pytest.raises(LLMError):
        client.complete("sys", "usr")


def test_anthropic_client_does_not_retry_non_retryable_4xx(monkeypatch) -> None:
    calls = 0

    class FakeAPIStatusError(Exception):
        def __init__(self, status_code: int) -> None:
            super().__init__(f"status {status_code}")
            self.status_code = status_code

    class FakeMessages:
        def create(self, **kwargs):
            nonlocal calls
            calls += 1
            raise FakeAPIStatusError(400)

    class FakeAnthropic:
        def __init__(self, **kwargs):
            self.messages = FakeMessages()

    fake_mod = types.SimpleNamespace(Anthropic=FakeAnthropic, APIStatusError=FakeAPIStatusError)
    monkeypatch.setitem(sys.modules, "anthropic", fake_mod)

    client = AnthropicClient("claude-sonnet-5-5")
    with pytest.raises(LLMError):
        client.complete("sys", "usr")
    assert calls == 1


def test_anthropic_client_pins_base_url_and_disables_trust_env(monkeypatch) -> None:
    captured: dict = {}

    class FakeAnthropic:
        def __init__(self, **kwargs):
            captured.update(kwargs)

    fake_mod = types.SimpleNamespace(Anthropic=FakeAnthropic, APIStatusError=Exception)
    monkeypatch.setitem(sys.modules, "anthropic", fake_mod)
    AnthropicClient("claude-sonnet-5-5")
    assert captured.get("base_url") == "https://api.anthropic.com"
    assert captured.get("http_client") is not None
    captured["http_client"].close()



def test_llm_rewriter_fence_stripping_and_whitespace_rejection() -> None:
    class FakeLLM:
        def __init__(self, reply: str) -> None:
            self.reply = reply
            self.last_max_tokens = 0

        def complete(self, system: str, user: str, max_tokens: int = 700) -> str:
            self.last_max_tokens = max_tokens
            return self.reply

    # Whitespace-only strings must be rejected.
    with pytest.raises(LLMError):
        LLMRewriter(FakeLLM('["   "]')).rewrite("orig")

    # Surrounding spaces trimmed, max_tokens=512.
    fake = FakeLLM('["  cleaned query  ", "alt"]')
    assert LLMRewriter(fake).rewrite("orig") == ["orig", "cleaned query", "alt"]
    assert fake.last_max_tokens == 512

    # Backticks inside a JSON string must not be corrupted by fence stripping.
    inner = '["use ```code``` snippet"]'
    assert LLMRewriter(FakeLLM(inner)).rewrite("orig") == ["orig", "use ```code``` snippet"]
