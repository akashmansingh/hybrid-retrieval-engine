# Frontend and backend wiring guide

How the demo interfaces talk to the retrieval API, what each side is allowed to do, and how to run, extend or
replace the pieces. The two interfaces are demo tools; the section "Wiring a real frontend" says what changes for
a deployed product.

## 1. The three processes

```
 Browser                      Demo UI server (ui/server.py)          Retrieval API (api/main.py)
 ───────                      ─────────────────────────────          ───────────────────────────
 static page + JS   ──GET──▶  serves ui/static or ui/workbench
 names a persona id ──POST─▶  /dev/search, /dev/answer, /dev/seed
 (never a token)              checks Host, content type, Origin
                              mints a short-lived JWT for the persona
                                                          ──POST + Bearer token──▶  verifies the JWT,
                                                                                    takes tenant, user,
                                                                                    groups from it only,
                                                                                    runs the pipeline
                              ◀── JSON passed through ◀────────────────────────────  returns results + trace
 ◀── JSON ◀──────────────────
```

| Process | Command | Port | Holds the secret? |
|---------|---------|------|-------------------|
| Retrieval API (FastAPI, one worker) | `make serve` | 8000 | yes, verifies tokens |
| Demo UI server (stdlib HTTP) | `make console` or `make workbench` | 8800 | yes, signs demo tokens |
| Browser | any | n/a | never |

Both servers need the same `HRE_JWT_SECRET` (32 or more characters). The UI server reaches the API at `HRE_URL`
(default `http://localhost:8000`, or `--api`).

**Why a middle server at all?** The API only accepts signed tokens. A browser page must not hold the signing
secret, so for the demo the UI server plays the identity provider: the page says "act as Elena", the server signs
a token for Elena and calls the API. The page can never choose a tenant or a group.

## 2. Request lifecycle, step by step

One question in the workbench:

1. The page POSTs `/dev/answer` with `{persona, query, session_id}` and, in parallel, `/dev/search` with
   `{persona, query, mode: "hybrid_rerank_rewrite", k: 6}`.
2. The UI server checks the `Host` header (loopback names only), requires `Content-Type: application/json`, rejects a
   cross-site `Origin`, limits the body to 10 KB, and validates the keys. Unknown keys are refused.
3. It looks the persona up in `ui/personas.py` and signs a token with `sub`, `tenant_id`, `groups`, `roles`, `exp`
   (10 minutes).
4. It calls the API with `Authorization: Bearer <token>` and passes the API's JSON and status straight back.
5. The API verifies the token, builds the identity from it, and runs the pipeline. Tenant and ACL filters are applied
   inside dense and BM25 retrieval, rechecked after fusion and rerank, and again before text reaches the answerer.
6. The page maps the answer's citations to the search hits by `chunk_id`, numbers them, and draws the Sources and
   Trace tabs.

## 3. Contracts

### Browser to demo UI server (`/dev/*`)

| Route | Method | Body | Returns |
|-------|--------|------|---------|
| `/dev/personas` | GET | none | `[{id, name, tenant, groups, summary, role}]` |
| `/dev/documents` | GET | none | `[{id, tenant, groups}]` (access lists only, never text) |
| `/dev/status` | GET | none | `{api: bool, seeded: bool}` |
| `/dev/seed` | POST | `{}` | `{ingested: 6}` (loads the demo documents) |
| `/dev/search` | POST | `{persona, query, mode, k}` (k 1 to 20) | the API's `/search` response |
| `/dev/answer` | POST | `{persona, query, session_id?}` | the API's `/answer` response |

Errors are plain `{"error": "..."}` with 400 (bad input), 403 (bad Host or Origin), 413 (body over 10 KB), 415
(not JSON), 502 (API unreachable) or 500.

### Demo UI server to retrieval API

| Endpoint | Auth | Request | Response |
|----------|------|---------|----------|
| `GET /health` | none | none | `{status: "ok"}` |
| `POST /ingest` | admin role | `{doc_id, text, acl_users, acl_groups}` | `{doc_id, chunks}` |
| `PUT /docs/{id}/acl` | admin role | `{acl_users, acl_groups}` | updated ACL |
| `DELETE /docs/{id}` | admin role | none | confirmation |
| `POST /search` | user | `{query, k, mode, session_id?}` | `{results: [{doc_id, chunk_id, score, text}], trace}` |
| `POST /answer` | user | `{query, session_id?}` | `{answer, citations: [{doc_id, chunk_id}], trace}` |

`mode` is one of `vector`, `hybrid`, `hybrid_rerank`, `hybrid_rerank_rewrite` (the ablation steps A0 to A3; A4 is
always on). Request bodies reject unknown fields, so a `tenant_id` in a body is an error, not an override.

### The trace

```json
{
  "stages": [{"name": "rewrite", "count": 2, "ms": 5.7, "status": "ok"}, ...],
  "degraded": false,
  "notes": ["cache_hit"]
}
```

Stage names the UIs know: `rewrite`, `dense`, `bm25`, `rrf`, `rerank`, `generate`. A stage with a status other
than `ok` ran its fallback. Notes are generic strings (for example a final access check removed results). They never
reveal how many unreadable documents existed.

## 4. How each interface uses it

| | Console (`ui/static/`) | Workbench (`ui/workbench/`) |
|---|---|---|
| Start | `make console` | `make workbench` |
| Idea | one question, five people side by side | one person at a time, chat with cited sources |
| Calls | `/dev/search` once per person, `/dev/answer` on request | `/dev/answer` and `/dev/search` in parallel per question |
| Draws | route map from the real trace stages, five columns, access key | thread, Sources tab, Trace waterfall |
| State | in page memory | chats per person in page memory; theme in `localStorage` |

Both pages build the DOM with `textContent` and DOM calls only. A unit test fails if either script uses an
HTML-string sink. The content security policy allows only same-origin scripts, styles, fonts and requests.

## 5. Running it end to end

```bash
export HRE_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
make serve                    # terminal 1: API on :8000, one worker
make workbench                # terminal 2: UI on :8800 (or: make console)
```

Open `http://localhost:8800`, press "Load demo documents", ask a question. Use `--api URL` or `HRE_URL` if the API
is elsewhere, and `--port` to change the UI port.

Checks that prove the wiring:

```bash
pytest tests/unit -q          # includes tests/unit/test_ui_server.py against the real app
make e2e-fast                 # live-server suite (needs make serve)
curl -s localhost:8800/dev/status
```

## 6. Troubleshooting

| Symptom | Cause | Fix |
|---------|-------|-----|
| "API not reachable" | API not running, or wrong `HRE_URL` | `make serve`, check `curl localhost:8000/health` |
| API running but "No documents loaded" | store is in memory and was restarted | press "Load demo documents" |
| 401 from the API through the UI | the two servers have different `HRE_JWT_SECRET` | export the same value in both terminals |
| 403 on every `/dev` call | opened by a non-loopback host name | use `localhost` or `127.0.0.1` |
| 415 from `/dev/*` | a client posted without `application/json` | send the header |
| Answers differ between runs | the same chat reuses its `session_id`, so earlier turns feed query rewriting | start a new chat |
| Items missing after a restart | in-memory store, single worker | re-seed; run exactly one API worker |

## 7. Wiring a real frontend

The demo UI server is not part of a product. For a deployed app:

1. **Identity.** Your own login or identity provider issues the JWT (HS256 today; claims `sub`, `tenant_id`,
   `groups`, `roles`, `exp`). The browser keeps it in memory and sends `Authorization: Bearer <token>` to the API
   directly. Remove the signing secret from anything the browser can reach.
2. **CORS.** The API sets no CORS headers today. Serve the frontend and the API under one origin (a reverse proxy
   routing `/api` to the API), or add an explicit allow-list for your frontend's origin. Never `*` together with
   credentials.
3. **Same contracts.** Call `/search` and `/answer` exactly as in section 3. The Sources and Trace rendering code in
   `ui/workbench/app.js` can be reused as is: it only needs the two response shapes.
4. **Ingestion.** `/ingest` needs an admin token; keep that call on your server, not in the browser.
5. **Operations.** Proxy with TLS, body limits and per-client rate limits, one API worker until the stores move out
   of memory (see `docs/security-review.md`, "Deployment notes" and "Known gaps").

## 8. Extending

- **New demo person or document:** edit `PERSONAS` or `DEMO_DOCS` in `ui/personas.py`. Update the access-list tests in
  `tests/unit/test_ui_server.py`.
- **New `/dev` route:** add it in `Console.handle` in `ui/server.py`, write the failing test first, and keep the
  rule that the browser may name a persona id and nothing about identity.
- **New API field the page should show:** add it to the response model in `api/main.py`, then read it in the page
  script. Keep text going through `textContent`.
- **A third interface:** create a folder with `index.html`, `app.js`, `style.css`, register it in `UIS` in
  `ui/server.py`, and add its name to the parametrized lists in `tests/unit/test_ui_server.py` so the page, script and
  sink checks cover it.
