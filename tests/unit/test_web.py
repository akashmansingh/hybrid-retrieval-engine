import json
import time

import httpx
import pytest

from core.cache import TTLCache
from core.config import Settings
from core.memory import ConversationMemory
from retrieval.answer import ExtractiveAnswerer
from retrieval.embed import HashingEmbedder
from retrieval.rerank import LexicalReranker
from retrieval.rewrite import RuleBasedRewriter
from retrieval.store import ChunkStore
from retrieval.pipeline import Pipeline
from retrieval.web import SearchAPIProvider, WebContentExtractor, WebHit
from security.auth import Identity
from security.ssrf import EgressPolicy, SSRFError


def test_extractor_fetches_public_html_and_blocks_private_ip() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/html"}, text="<h1>Guide</h1><script>bad()</script><p>Useful body</p>")

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"] if host == "docs.example" else ["127.0.0.1"]

    extractor = WebContentExtractor(policy=EgressPolicy(timeout_s=2.0, max_bytes=10_000), resolver=resolver, transport=httpx.MockTransport(handler))

    extracted = extractor.fetch_text("https://docs.example/page")
    assert extracted.text == "Guide Useful body"
    assert extracted.url == "https://docs.example/page"
    assert extracted.fetched_at > 0

    with pytest.raises(SSRFError):
        extractor.fetch_text("http://internal.local/secret")


def test_search_api_provider_extracts_provenance_and_skips_unsafe_hit_urls() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.host == "search.example":
            payload = {
                "results": [
                    {"url": "https://public.example/a", "title": "Public Doc", "snippet": "short", "age_s": 120.0},
                    {"url": "http://127.0.0.1/admin", "title": "Evil SSRF", "snippet": "internal"},
                    {"url": "https://redirect-evil.example/bounce", "title": "Redirect SSRF", "snippet": "should drop"},
                ]
            }
            return httpx.Response(200, json=payload)
        if request.url.host == "public.example":
            return httpx.Response(200, headers={"content-type": "text/html"}, text="<p>Full extracted text</p>")
        if request.url.host == "redirect-evil.example":
            return httpx.Response(302, headers={"Location": "http://127.0.0.1/secret"})
        return httpx.Response(404)

    def resolver(host: str, port: int) -> list[str]:
        return (
            ["93.184.216.34"] if host in {"search.example", "public.example", "redirect-evil.example"} else ["127.0.0.1"]
        )

    transport = httpx.MockTransport(handler)
    extractor = WebContentExtractor(resolver=resolver, transport=transport)
    provider = SearchAPIProvider(
        endpoint="https://search.example/v1/search",
        api_key="test-key",
        extractor=extractor,
        resolver=resolver,
        transport=transport,
    )

    hits = provider.search("hybrid search", k=5)
    assert len(hits) == 1
    hit = hits[0]
    assert hit.url == "https://public.example/a"
    assert hit.title == "Public Doc"
    assert hit.text == "Full extracted text"
    assert hit.source_type == "web"
    assert hit.provider == "search_api"
    assert hit.freshness_s == 120.0


def test_pipeline_keeps_web_hits_separate_and_never_persists_to_store() -> None:
    class FakeWebProvider:
        name = "fake_web"

        def search(self, query: str, k: int) -> list[WebHit]:
            return [
                WebHit(
                    url="https://public.example/live",
                    title="Live Web",
                    text="Live web answer",
                    score=0.9,
                    provider="fake_web",
                    fetched_at=time.time(),
                    freshness_s=5.0,
                )
            ]

    settings = Settings(jwt_secret="x" * 32)
    store = ChunkStore(HashingEmbedder())
    store.upsert("t1", "doc1", "Internal tenant document about retrieval", acl_groups=["eng"])
    pipeline = Pipeline(
        settings=settings,
        store=store,
        reranker=LexicalReranker(),
        rewriter=RuleBasedRewriter(),
        fallback_rewriter=RuleBasedRewriter(),
        answerer=ExtractiveAnswerer(),
        fallback_answerer=ExtractiveAnswerer(),
        memory=ConversationMemory(),
        search_cache=TTLCache(64, 60.0),
        rewrite_cache=TTLCache(64, 60.0),
        web_provider=FakeWebProvider(),
    )

    ident = Identity("t1", "alice", frozenset({"eng"}))
    res = pipeline.search(ident, "retrieval", mode="hybrid", k=5, include_web=True)
    assert len(res.hits) == 1
    assert res.hits[0].chunk.doc_id == "doc1"
    assert len(res.web_hits) == 1
    assert res.web_hits[0].source_type == "web"
    assert store.chunk_count("t1") == 1  # web hit was NOT persisted to tenant store
    assert any(s["name"] == "web" and s["status"] == "ok" for s in res.trace["stages"])


def test_pipeline_degrades_gracefully_when_web_provider_fails() -> None:
    class BrokenWebProvider:
        name = "broken_web"

        def search(self, query: str, k: int) -> list[WebHit]:
            raise RuntimeError("upstream search down")

    settings = Settings(jwt_secret="x" * 32)
    store = ChunkStore(HashingEmbedder())
    store.upsert("t1", "doc1", "Internal tenant document about retrieval", acl_groups=["eng"])
    pipeline = Pipeline(
        settings=settings,
        store=store,
        reranker=LexicalReranker(),
        rewriter=RuleBasedRewriter(),
        fallback_rewriter=RuleBasedRewriter(),
        answerer=ExtractiveAnswerer(),
        fallback_answerer=ExtractiveAnswerer(),
        memory=ConversationMemory(),
        search_cache=TTLCache(64, 60.0),
        rewrite_cache=TTLCache(64, 60.0),
        web_provider=BrokenWebProvider(),
    )

    ident = Identity("t1", "alice", frozenset({"eng"}))
    res = pipeline.search(ident, "retrieval", mode="hybrid", k=5, include_web=True)
    assert len(res.hits) == 1
    assert res.web_hits == []
    assert res.trace["degraded"] is True
    assert any(s["name"] == "web" and s["status"] == "failed" for s in res.trace["stages"])


def test_search_api_provider_validates_rows_numbers_attempts_and_final_url() -> None:
    fetched_pages = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal fetched_pages
        if request.url.host == "search.example":
            items = [
                {"url": "https://redir.example/start", "title": "R", "snippet": "s", "score": True, "age_s": None}
            ] + [{"url": f"https://fail.example/{i}", "title": "F", "snippet": ""} for i in range(50)]
            raw = json.dumps({"results": items}).replace('"age_s": null', '"age_s": NaN')
            return httpx.Response(200, headers={"content-type": "application/json"}, content=raw.encode("utf-8"))
        if request.url.host == "redir.example":
            return httpx.Response(302, headers={"Location": "https://final.example/article"})
        if request.url.host == "final.example":
            return httpx.Response(200, headers={"content-type": "text/plain"}, text="Final page body")
        fetched_pages += 1
        return httpx.Response(500)

    def resolver(host: str, port: int) -> list[str]:
        return ["93.184.216.34"]

    transport = httpx.MockTransport(handler)
    provider = SearchAPIProvider(
        endpoint="https://search.example/search",
        resolver=resolver,
        transport=transport,
        fetch_pages=True,
    )
    hits = provider.search("q", k=3)
    assert len(hits) == 1
    assert hits[0].url == "https://final.example/article"
    assert hits[0].score == 1.0  # bool True rejected -> rank fallback 1/(0+1)
    assert hits[0].freshness_s is None
    assert fetched_pages <= 10  # bounded attempts

    def bad_rows_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"results": "not-a-list"})

    bad_provider = SearchAPIProvider(
        endpoint="https://search.example/search",
        resolver=resolver,
        transport=httpx.MockTransport(bad_rows_handler),
        fetch_pages=False,
    )
    assert bad_provider.search("q", k=3) == []

