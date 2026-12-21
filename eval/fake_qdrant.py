"""An in-process stand-in for the slice of the Qdrant HTTP API the study uses, for offline smoke runs and tests.

It does exact cosine search with the same filter semantics as `security.filters.pre_filter` (a test checks this),
so it proves the harness plumbing. It ignores `hnsw_ef` and `exact`, has no ANN behaviour at all, and its numbers
are never results. Real results need a real Qdrant server.

`ignore_acl=True` simulates a backend whose payload filter is broken, to show the leak gate catches it.
"""

from __future__ import annotations

import json
import re
from typing import Any

import httpx
import numpy as np

_COLLECTION = re.compile(r"^/collections/([^/]+)(/.*)?$")


def _condition_matches(payload: dict[str, Any], cond: dict[str, Any]) -> bool:
    if "key" not in cond:
        return _filter_matches(payload, cond)  # a nested filter
    value = payload.get(cond["key"])
    have = value if isinstance(value, list) else [value]
    match = cond["match"]
    if "value" in match:
        return bool(match["value"] in have)
    if "any" in match:
        return any(x in have for x in match["any"])
    raise NotImplementedError(f"unsupported match {match!r}")


def _filter_matches(payload: dict[str, Any], flt: dict[str, Any]) -> bool:
    unsupported = set(flt) - {"must", "should"}
    if unsupported:
        raise NotImplementedError(f"unsupported filter clauses {sorted(unsupported)}")
    must, should = flt.get("must", []), flt.get("should", [])
    return all(_condition_matches(payload, c) for c in must) and (
        not should or any(_condition_matches(payload, c) for c in should)
    )


class FakeQdrant:
    def __init__(self, ignore_acl: bool = False) -> None:
        self.ignore_acl = ignore_acl
        self.collections: dict[str, dict[str, tuple[np.ndarray, dict[str, Any]]]] = {}
        self.vector_configs: dict[str, dict[str, Any]] = {}
        self.upsert_requests = 0
        self.search_bodies: list[dict[str, Any]] = []

    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self._handle)

    def _handle(self, request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body: dict[str, Any] = json.loads(request.content.decode()) if request.content else {}
        if request.method == "GET" and path == "/":
            return httpx.Response(200, json={"title": "qdrant stand-in (exact search)", "version": "fake"})
        found = _COLLECTION.match(path)
        if not found:
            return httpx.Response(404, json={"error": f"unknown route {path}"})
        name, rest = found.group(1), found.group(2) or ""
        if request.method == "PUT" and rest == "":
            if name in self.collections:
                return httpx.Response(409, json={"status": {"error": "already exists"}})
            self.collections[name] = {}
            self.vector_configs[name] = dict(body.get("vectors") or {})
            return httpx.Response(200, json={"result": True})
        if request.method == "DELETE" and rest == "":
            self.collections.pop(name, None)
            self.vector_configs.pop(name, None)
            return httpx.Response(200, json={"result": True})
        if name not in self.collections:
            return httpx.Response(404, json={"status": {"error": f"collection {name} not found"}})
        if request.method == "GET" and rest == "":
            n = len(self.collections[name])  # a stand-in has no graph; report everything as indexed
            info = {
                "status": "green",
                "points_count": n,
                "indexed_vectors_count": n,
                "config": {"params": {"vectors": self.vector_configs.get(name, {})}},
            }
            return httpx.Response(200, json={"result": info})
        if request.method == "PUT" and rest == "/index":
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "PUT" and rest == "/points":
            self.upsert_requests += 1
            for p in body["points"]:
                vec = np.asarray(p["vector"], dtype=np.float32)
                self.collections[name][str(p["id"])] = (vec / np.linalg.norm(vec), p["payload"])
            return httpx.Response(200, json={"result": {"status": "completed"}})
        if request.method == "POST" and rest == "/points/search":
            return httpx.Response(200, json={"result": self._search(name, body)})
        return httpx.Response(501, json={"error": f"{request.method} {path} is not implemented by the stand-in"})

    def _search(self, name: str, body: dict[str, Any]) -> list[dict[str, Any]]:
        self.search_bodies.append(body)
        flt = body.get("filter")
        query = np.asarray(body["vector"], dtype=np.float32)
        query = query / np.linalg.norm(query)
        scored: list[tuple[float, str, dict[str, Any]]] = []
        for point_id, (vec, payload) in self.collections[name].items():
            if flt and not self.ignore_acl and not _filter_matches(payload, flt):
                continue
            score = float(vec @ query)
            if score > body.get("score_threshold", float("-inf")):
                scored.append((score, point_id, payload))
        scored.sort(key=lambda t: -t[0])
        return [{"id": pid, "score": s, "payload": pl} for s, pid, pl in scored[: body["limit"]]]
