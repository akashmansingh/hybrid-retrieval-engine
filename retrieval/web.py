"""Live web retrieval adapter behind the orchestrator.

Web hits carry source provenance and freshness metadata, remain strictly distinguishable from indexed
tenant documents (`source_type="web"`), and are never automatically persisted into `ChunkStore`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urlencode

import httpx

from ingest.loaders import html_to_text
from security.ssrf import EgressPolicy, Resolver, SSRFError, safe_fetch, validate_url


@dataclass(frozen=True)
class WebHit:
    url: str
    title: str
    text: str
    score: float
    provider: str
    fetched_at: float
    freshness_s: float | None = None
    source_type: str = "web"


@dataclass(frozen=True)
class ExtractedPage:
    url: str
    text: str
    fetched_at: float
    content_type: str


class WebSearchProvider(Protocol):
    name: str

    def search(self, query: str, k: int) -> list[WebHit]: ...


class WebContentExtractor:
    """SSRF-safe URL fetcher and HTML/text extractor with strict timeouts and size limits."""

    def __init__(
        self,
        policy: EgressPolicy | None = None,
        resolver: Resolver | None = None,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        self.policy = policy or EgressPolicy()
        self._resolver = resolver
        self._transport = transport

    def fetch_text(self, url: str, deadline: float | None = None) -> ExtractedPage:
        resp = safe_fetch(
            url,
            policy=self.policy,
            resolver=self._resolver,
            transport=self._transport,
            headers={"Accept": "text/html, text/plain;q=0.9"},
            deadline=deadline,
        )
        text = html_to_text(resp.text) if "html" in resp.content_type.lower() else resp.text.strip()
        return ExtractedPage(
            url=resp.url,
            text=text,
            fetched_at=time.time(),
            content_type=resp.content_type,
        )


class SearchAPIProvider:
    """HTTP JSON search API adapter with optional SSRF-safe full-page extraction."""

    name = "search_api"

    def __init__(
        self,
        endpoint: str,
        api_key: str | None = None,
        extractor: WebContentExtractor | None = None,
        policy: EgressPolicy | None = None,
        resolver: Resolver | None = None,
        transport: httpx.BaseTransport | None = None,
        fetch_pages: bool = True,
    ) -> None:
        self.endpoint = endpoint
        self._api_key = api_key
        self._policy = policy or EgressPolicy()
        self._resolver = resolver
        self._transport = transport
        self._fetch_pages = fetch_pages
        self._extractor = extractor or WebContentExtractor(
            policy=self._policy, resolver=resolver, transport=transport
        )

    def search(self, query: str, k: int) -> list[WebHit]:
        if k <= 0:
            return []
        sep = "&" if "?" in self.endpoint else "?"
        search_url = f"{self.endpoint}{sep}{urlencode({'q': query, 'k': k})}"
        headers: dict[str, str] = {"Accept": "application/json"}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"

        deadline = time.monotonic() + self._policy.timeout_s
        resp = safe_fetch(
            search_url,
            policy=self._policy,
            resolver=self._resolver,
            transport=self._transport,
            headers=headers,
            deadline=deadline,
        )
        try:
            payload = httpx.Response(resp.status_code, content=resp.body).json()
        except ValueError:
            return []
        raw_rows = payload.get("results", []) if isinstance(payload, dict) else []
        if not isinstance(raw_rows, list):
            return []

        max_attempts = max(k * 3, 10)
        attempts = 0
        hits: list[WebHit] = []
        now = time.time()
        for idx, row in enumerate(raw_rows):
            if len(hits) >= k or attempts >= max_attempts or time.monotonic() >= deadline:
                break
            if not isinstance(row, dict):
                continue
            url = str(row.get("url") or "").strip()
            if not url:
                continue
            attempts += 1

            title = str(row.get("title") or url)
            snippet = str(row.get("snippet") or "")
            text = snippet
            final_url = url
            fetched_at = now
            if self._fetch_pages:
                try:
                    extracted = self._extractor.fetch_text(url, deadline=deadline)
                    final_url = extracted.url
                    if extracted.text:
                        text = extracted.text
                        fetched_at = extracted.fetched_at
                except SSRFError:
                    continue
                except (httpx.HTTPError, ValueError):
                    if not text:
                        continue
            else:
                try:
                    validate_url(url, policy=self._policy, resolver=self._resolver)
                except SSRFError:
                    continue
            if not text.strip():
                continue

            raw_score = row.get("score")
            if isinstance(raw_score, bool) or not isinstance(raw_score, (int, float)) or not math.isfinite(float(raw_score)):
                score = round(1.0 / (idx + 1), 6)
            else:
                score = float(raw_score)
            age_s = row.get("age_s")
            if isinstance(age_s, bool) or not isinstance(age_s, (int, float)) or not math.isfinite(float(age_s)) or float(age_s) < 0:
                freshness_s = None
            else:
                freshness_s = float(age_s)
            hits.append(
                WebHit(
                    url=final_url,
                    title=title,
                    text=text,
                    score=score,
                    provider=self.name,
                    fetched_at=fetched_at,
                    freshness_s=freshness_s,
                )
            )
        return hits


def make_web_provider(
    endpoint: str | None,
    api_key: str | None = None,
    timeout_s: float = 5.0,
    max_bytes: int = 1_000_000,
    fetch_pages: bool = True,
) -> WebSearchProvider | None:
    if not endpoint:
        return None
    policy = EgressPolicy(timeout_s=timeout_s, max_bytes=max_bytes)
    return SearchAPIProvider(
        endpoint=endpoint,
        api_key=api_key,
        policy=policy,
        fetch_pages=fetch_pages,
    )
