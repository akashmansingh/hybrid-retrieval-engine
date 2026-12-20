"""Local console: serves the page and forwards searches to the API as a chosen demo persona.

The browser names a persona, never an identity. This process mints that persona's token, so it holds the signing
secret and must stay on loopback. It is a demo tool: do not deploy it.

Run:  HRE_JWT_SECRET=... python -m ui.server   (the API must be running; see `make serve`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import httpx

from core.config import ALLOWED_JWT_ALGS, MIN_SECRET_BYTES_BY_ALG
from ui.personas import DEMO_DOCS, PERSONAS, Persona, admin_token, persona_token

Forward = Callable[[str, str, dict[str, str], bytes | None], tuple[int, bytes]]

LOCAL_HOST = re.compile(r"(localhost|127\.0\.0\.1|\[::1\])(:\d{1,5})?", re.IGNORECASE)
SOCKET_TIMEOUT_S = 10.0
SECURITY_HEADERS = {
    "x-frame-options": "DENY",
    "content-security-policy": "default-src 'self'; style-src 'self' https://fonts.googleapis.com; font-src 'self' https://fonts.gstatic.com; frame-ancestors 'none'; base-uri 'none'; form-action 'none'; object-src 'none'",
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
}
MAX_BODY_BYTES = 10_000
MODES = {"vector", "hybrid", "hybrid_rerank", "hybrid_rerank_rewrite"}
STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".woff2": "font/woff2",
    ".svg": "image/svg+xml",
}
UIS = {"console": "static"}
MAX_SESSION_CHARS = 64
API_DOWN = "The retrieval API is not reachable. Start it with make serve, then reload."


@dataclass(frozen=True)
class Response:
    status: int
    content_type: str
    body: bytes


def _json(status: int, payload: Any) -> Response:
    return Response(status, "application/json", json.dumps(payload).encode())


def _error(status: int, message: str) -> Response:
    return _json(status, {"error": message})


class Console:
    def __init__(
        self,
        secret: str,
        forward: Forward,
        static_dir: Path,
        results_dir: Path | None = None,
    ) -> None:
        self._secret = secret
        self._forward = forward
        self._static = Path(static_dir).resolve()
        self._results = Path(results_dir).resolve() if results_dir is not None else Path(__file__).resolve().parents[1] / "results"
        self._personas = {p.id: p for p in PERSONAS}

    def handle(
        self,
        method: str,
        path: str,
        headers: Mapping[str, str] | Iterable[tuple[str, str]],
        body: bytes = b"",
    ) -> Response:
        raw_items = headers.items() if isinstance(headers, Mapping) else headers
        lowered: dict[str, str] = {}
        singleton = {"host", "origin", "content-type", "content-length"}
        for k, v in raw_items:
            lk = k.lower()
            if lk in singleton and lk in lowered:
                return _error(400, f"Duplicate {lk} header refused.")
            lowered[lk] = v
        headers = lowered
        host = headers.get("host", "")
        if not LOCAL_HOST.fullmatch(host):
            return _error(403, "This console only answers on localhost.")
        origin = headers.get("origin")
        if method == "POST" and origin is not None:
            parsed = urlparse(origin)
            if parsed.scheme.lower() != "http" or parsed.netloc.lower() != host.lower():
                return _error(403, "Cross-origin requests are refused.")
        if method == "POST" and headers.get("content-type", "").split(";")[0].strip().lower() != "application/json":
            return _error(415, "Send JSON. Other content types are refused so other sites cannot post here.")
        route = path.split("?", 1)[0]
        if method == "GET" and route == "/dev/personas":
            return _json(200, [{"id": p.id, "name": p.name, "tenant": p.tenant_id, "groups": list(p.groups), "summary": p.summary, "role": p.role} for p in PERSONAS])
        if method == "GET" and route == "/dev/documents":
            return _json(200, [{"id": d.doc_id, "tenant": d.tenant_id, "groups": list(d.acl_groups)} for d in DEMO_DOCS])
        if method == "GET" and route == "/dev/status":
            return self._status()
        if method == "GET" and route == "/dev/benchmarks":
            return self._benchmarks()
        if method == "POST" and route.startswith("/dev/"):
            if len(body) > MAX_BODY_BYTES:
                return _error(413, "Request too large.")
            return self._post(route, body)
        if method == "GET":
            return self._static_file(route)
        return _error(404, "Not found.")

    # --- API calls --------------------------------------------------------------------------------

    def _call(self, method: str, path: str, token: str | None, payload: dict[str, Any] | None = None) -> tuple[int, bytes]:
        headers = {"content-type": "application/json"}
        if token:
            headers["authorization"] = f"Bearer {token}"
        return self._forward(method, path, headers, json.dumps(payload).encode() if payload is not None else None)

    def _status(self) -> Response:
        try:
            if self._call("GET", "/health", None)[0] != 200:
                return _json(200, {"api": False, "seeded": False})
            code, raw = self._call("POST", "/search", persona_token(self._secret, self._personas["executive"]),
                                   {"query": "refund", "mode": "hybrid", "k": 1})
            seeded = code == 200 and bool(json.loads(raw).get("results"))
        except (OSError, ValueError):
            return _json(200, {"api": False, "seeded": False})
        return _json(200, {"api": True, "seeded": seeded})

    def _benchmarks(self) -> Response:
        leakage: dict[str, Any] | None = None
        runs: list[dict[str, Any]] = []
        if self._results.is_dir():
            leak_path = (self._results / "leakage_report.json").resolve()
            if leak_path.is_relative_to(self._results) and leak_path.is_file():
                try:
                    raw = json.loads(leak_path.read_text(encoding="utf-8"))
                    if isinstance(raw, dict):
                        leakage = {
                            "tenants": raw.get("tenants"),
                            "queries": raw.get("queries"),
                            "violations": raw.get("violations"),
                            "leakage_rate": raw.get("leakage_rate"),
                        }
                except (OSError, ValueError, TypeError):
                    pass
            for metrics_path in sorted(self._results.glob("*/*/metrics.json")):
                resolved = metrics_path.resolve()
                if not resolved.is_relative_to(self._results):
                    continue
                if metrics_path.parent.parent.name in {"smoke", "ci_smoke"}:
                    continue
                try:
                    m = json.loads(resolved.read_text(encoding="utf-8"))
                    if not isinstance(m, dict):
                        continue
                    cfg = m.get("config") if isinstance(m.get("config"), dict) else {}
                    ds = cfg.get("dataset") if isinstance(cfg.get("dataset"), dict) else {}
                    comp = m.get("components") if isinstance(m.get("components"), dict) else {}
                    recall_at = m.get("recall_at") if isinstance(m.get("recall_at"), dict) else {}
                    runs.append(
                        {
                            "dataset": ds.get("name") or metrics_path.parent.parent.name,
                            "n_docs": ds.get("n_docs"),
                            "n_queries": ds.get("n_queries"),
                            "step": m.get("name") or metrics_path.parent.name,
                            "mode": m.get("mode"),
                            "embedder": comp.get("embedder"),
                            "reranker": comp.get("reranker"),
                            "recall_at_10": recall_at.get("10"),
                            "recall_at_50": recall_at.get("50"),
                            "mrr_at_10": m.get("mrr_at_10"),
                            "ndcg_at_10": m.get("ndcg_at_10"),
                            "p95_latency_ms": m.get("p95_latency_ms"),
                            "throughput_qps": m.get("throughput_qps"),
                            "smoke": bool(cfg.get("smoke", False)),
                        }
                    )
                except (OSError, ValueError, TypeError):
                    continue
        return _json(200, {"leakage": leakage, "runs": runs})

    def _post(self, route: str, body: bytes) -> Response:
        try:
            data = json.loads(body or b"{}")
        except ValueError:
            return _error(400, "Body must be JSON.")
        if not isinstance(data, dict):
            return _error(400, "Body must be a JSON object.")
        try:
            if route == "/dev/seed":
                return self._seed()
            if route in ("/dev/search", "/dev/answer"):
                return self._ask(route.rsplit("/", 1)[1], data)
        except OSError:
            return _error(502, API_DOWN)
        return _error(404, "Not found.")

    def _seed(self) -> Response:
        ok, msg = seed_demo_documents(self._forward, self._secret)
        if not ok:
            return _error(502, msg)
        return _json(200, {"ingested": len(DEMO_DOCS)})

    def _ask(self, action: str, data: dict[str, Any]) -> Response:
        allowed = {"persona", "query", "mode", "k"} if action == "search" else {"persona", "query", "session_id"}
        persona: Persona | None = self._personas.get(str(data.get("persona")))
        query = data.get("query")
        if set(data) - allowed or persona is None or not isinstance(query, str) or not 0 < len(query) <= 2000:
            return _error(400, "Send a known persona and a query of 1 to 2000 characters.")
        payload: dict[str, Any] = {"query": query}
        if "session_id" in data:
            session = data["session_id"]
            if not isinstance(session, str) or not 0 < len(session) <= MAX_SESSION_CHARS or session != session.strip() or not session.isprintable():
                return _error(400, "session_id must be 1 to 64 printable characters without padding.")
            payload["session_id"] = session
        if action == "search":
            k = data.get("k", 6)
            mode = data.get("mode")
            if not isinstance(mode, str) or mode not in MODES or isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= 20:
                return _error(400, "Mode must be one of the four modes and k between 1 and 20.")
            payload.update(mode=data["mode"], k=k)
        code, raw = self._call("POST", f"/{action}", persona_token(self._secret, persona), payload)
        return Response(code, "application/json", raw)

    # --- static files -----------------------------------------------------------------------------

    def _static_file(self, route: str) -> Response:
        rel = unquote(route).lstrip("/") or "index.html"
        try:
            target = (self._static / rel).resolve()
        except (OSError, ValueError):
            return _error(404, "Not found.")
        if self._static not in target.parents:
            return _error(403, "Not allowed.")
        ctype = STATIC_TYPES.get(target.suffix)
        if ctype is None or not target.is_file():
            return _error(404, "Not found.")
        return Response(200, ctype, target.read_bytes())


def seed_demo_documents(forward: Forward, secret: str) -> tuple[bool, str]:
    """Seed all DEMO_DOCS into the API via `forward`."""
    for tenant in sorted({d.tenant_id for d in DEMO_DOCS}):
        token = admin_token(secret, tenant)
        headers = {"content-type": "application/json", "authorization": f"Bearer {token}"}
        for doc in (d for d in DEMO_DOCS if d.tenant_id == tenant):
            payload = json.dumps({"doc_id": doc.doc_id, "text": doc.text, "acl_groups": list(doc.acl_groups)}).encode()
            code, _ = forward("POST", "/ingest", headers, payload)
            if code != 200:
                return False, f"Could not load {doc.doc_id}: the API answered {code}."
    return True, ""


def create_ui_api_router(secret: str, forward: Forward) -> Any:
    """FastAPI router exposing `/dev/*` Console routes (guarded by demo_guard with SECURITY_HEADERS)."""
    from fastapi import APIRouter, HTTPException, Request, Response as FastAPIResponse

    from security.demo_guard import assert_safe_deployment_mode

    if not assert_safe_deployment_mode():
        raise RuntimeError("Dev UI router cannot be mounted outside HRE_DEMO_MODE=1.")
    console = Console(secret, forward, static_dir_for("console"))
    router = APIRouter(tags=["ui-dev"])

    async def dev_proxy(route: str, request: Request) -> FastAPIResponse:
        if not assert_safe_deployment_mode():
            raise HTTPException(status_code=403, detail="Dev UI router is disabled outside demo mode.")
        if request.method == "GET" and route not in {"personas", "documents", "status", "benchmarks"}:
            return FastAPIResponse(
                content=json.dumps({"error": "Not found."}).encode(),
                status_code=404,
                media_type="application/json",
                headers={**SECURITY_HEADERS, "cache-control": "no-store"},
            )
        chunks: list[bytes] = []
        total = 0
        async for part in request.stream():
            total += len(part)
            if total > MAX_BODY_BYTES:
                return FastAPIResponse(
                    content=json.dumps({"error": "Request too large."}).encode(),
                    status_code=413,
                    media_type="application/json",
                    headers={**SECURITY_HEADERS, "cache-control": "no-store"},
                )
            chunks.append(part)
        body = b"".join(chunks)
        raw_headers = [(k.decode("latin-1"), v.decode("latin-1")) for k, v in request.scope.get("headers", ())]
        resp = console.handle(request.method, f"/dev/{route}", raw_headers, body)
        return FastAPIResponse(
            content=resp.body,
            status_code=resp.status,
            media_type=resp.content_type,
            headers={**SECURITY_HEADERS, "cache-control": "no-store"},
        )

    dev_proxy.__annotations__ = {"route": str, "request": Request, "return": FastAPIResponse}
    router.add_api_route("/dev/{route:path}", dev_proxy, methods=["GET", "POST"], include_in_schema=False)

    return router


def static_dir_for(ui: str) -> Path:
    if ui not in UIS:
        raise ValueError(f"unknown ui {ui!r}; choose one of {sorted(UIS)}")
    return Path(__file__).parent / UIS[ui]


def make_http_forward(base_url: str, timeout_s: float = 20.0) -> Forward:
    client = httpx.Client(
        base_url=base_url.rstrip("/"),
        timeout=timeout_s,
        trust_env=False,
        follow_redirects=False,
    )

    def forward(method: str, path: str, headers: dict[str, str], body: bytes | None) -> tuple[int, bytes]:
        try:
            resp = client.request(method, path, headers=headers, content=body)
            return resp.status_code, resp.content
        except httpx.HTTPError as exc:
            raise ConnectionError(str(exc)) from None

    return forward


def make_server(console: Console, port: int, timeout_s: float = SOCKET_TIMEOUT_S) -> ThreadingHTTPServer:
    class Handler(BaseHTTPRequestHandler):
        timeout = timeout_s  # a stalled client frees its thread instead of pinning it

        def _send(self, resp: Response) -> None:
            self.send_response(resp.status)
            self.send_header("content-type", resp.content_type)
            self.send_header("content-length", str(len(resp.body)))
            self.send_header("cache-control", "no-store")
            for name, value in SECURITY_HEADERS.items():
                self.send_header(name, value)
            self.end_headers()
            self.wfile.write(resp.body)

        def _reply(self, method: str) -> None:
            try:
                raw_length = self.headers.get("content-length") or "0"
                if not (raw_length.isascii() and raw_length.isdigit()):
                    self._send(_error(400, "Content-Length must be a number."))
                    return
                length = int(raw_length)
                body = self.rfile.read(min(length, MAX_BODY_BYTES + 1)) if length else b""
                self._send(console.handle(method, self.path, list(self.headers.items()), body))
            except TimeoutError:
                self._send(_error(408, "The request took too long to arrive."))
            except Exception:  # noqa: BLE001 - never drop the connection without an answer
                self._send(_error(500, "The console hit an unexpected error."))

        def do_GET(self) -> None:
            self._reply("GET")

        def do_POST(self) -> None:
            self._reply("POST")

        def log_message(self, *args: Any) -> None:
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(console: Console, port: int) -> None:
    make_server(console, port).serve_forever()


def main() -> None:
    parser = argparse.ArgumentParser(description="Local console for the Hybrid Retrieval Engine (demo only).")
    parser.add_argument("--port", type=int, default=8800)
    parser.add_argument("--ui", choices=sorted(UIS), default="console", help="console: compare five people")
    parser.add_argument("--api", default=os.environ.get("HRE_URL", "http://localhost:8000"))
    args = parser.parse_args()
    secret = os.environ.get("HRE_JWT_SECRET", "")
    alg = os.environ.get("HRE_JWT_ALG", "HS256")
    if alg not in ALLOWED_JWT_ALGS:
        raise SystemExit(f"Unsupported HRE_JWT_ALG {alg!r}; choose one of {sorted(ALLOWED_JWT_ALGS)}.")
    min_bytes = MIN_SECRET_BYTES_BY_ALG[alg]
    if not secret or secret != secret.strip() or len(secret.encode("utf-8")) < min_bytes:
        raise SystemExit(f"HRE_JWT_SECRET must be set to the same value the API uses ({min_bytes}+ bytes for {alg}).")
    print(f"Console on http://localhost:{args.port}, talking to {args.api}. Demo tool: do not expose it.")
    serve(Console(secret, make_http_forward(args.api), static_dir_for(args.ui)), args.port)


if __name__ == "__main__":
    main()
