# Live Document Upload + Production Deployment Kit

Drop-in code kit for **Hybrid Retrieval Engine** that adds:
1. **Live document uploads** (`.pdf`, `.txt`, `.md`, `.html`, plus pasted text) with immediate indexing and search/answer results.
2. **Live ACL toggles & document deletion** right inside the Console UI (matching your editorial yellow/grid design).
3. **Single-process production deployment** (API + Console UI in one uvicorn worker, with `413` body limits, `429` rate limiting, and strict security headers) ready for **Render**, **Hugging Face Spaces (16 GB RAM free tier)**, or **Fly.io**.

---

## 1. Install the one new dependency

Add `python-multipart>=0.0.9` to `requirements.txt` (required by FastAPI for `UploadFile`).

```bash
pip install "python-multipart>=0.0.9"
```

## 2. Copy files into your repo

- `ingest/upload_parser.py` -> `ingest/upload_parser.py`
- `api/upload_router.py` -> `api/upload_router.py`
- `api/prod_middleware.py` -> `api/prod_middleware.py`
- `api/deploy_app.py` -> `api/deploy_app.py`
- `ui/upload_proxy.py` -> `ui/upload_proxy.py`
- `ui/static/upload-panel.css` -> `ui/static/upload-panel.css`
- `ui/static/upload-panel.js` -> `ui/static/upload-panel.js`
- `deploy/Dockerfile`, `deploy/.dockerignore`, `deploy/render.yaml` -> repo root (`Dockerfile`, `.dockerignore`, `render.yaml`)
- `tests/unit/test_upload_parser.py` & `tests/unit/test_prod_middleware.py` -> `tests/unit/`

## 3. Paste this exact prompt into your CLI coding agent (Claude Code / Codex)

```text
I unzipped the live-upload and production-deploy kit into the repo. Wire it up cleanly while preserving all AGENTS.md invariants and keeping all existing unit tests passing:

1. Add `python-multipart>=0.0.9` to `requirements.txt`.
2. In `api/main.py`, include `create_upload_router(...)` from `api/upload_router.py`, passing our existing JWT auth dependency, our existing ingest function (ensuring read-your-writes across both dense and BM25 stores + tenant cache version bump), and a tenant-scoped document-metadata lister over our in-memory store.
3. In `api/deploy_app.py`, connect `_seed_demo_corpus_if_configured()` to our existing demo seeding function in `ui/server.py` (and mount any existing `ui/server.py` search/answer/benchmark proxy routes onto `core_app` so everything serves from one port).
4. In `ui/static/index.html`, include `upload-panel.css`, the HTML section from `ui/static/upload-panel-snippet.html`, and `upload-panel.js`, wiring `getActivePersona` to the active persona state and `onCorpusChanged` to re-run the current search and refresh the document list. Also call `window.hreUploadWidget?.refreshDocs()` whenever the user clicks a different persona row.
5. Run `pytest tests/unit -q` and `mypy --strict retrieval/ security/` and commit in small micro-commits.
```

## 4. Test locally in one command

```bash
export HRE_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
export HRE_DEMO_MODE=1
export HRE_DEMO_SEED=1
uvicorn api.deploy_app:app --host 0.0.0.0 --port 8000 --workers 1
```

Open `http://localhost:8000` -> drop any PDF or TXT -> search immediately -> switch between Sam, Priya, Elena, Jo, and Ben to verify live ACL enforcement and 0 cross-tenant leakage.

## 5. Deploy live in < 5 minutes (for your resume link)

### Option A: Hugging Face Spaces (Best for real BGE semantic search — FREE 16 GB RAM!)
See `deploy/hf-spaces-README.md`. You get a permanent public URL and enough RAM to run `BAAI/bge-base-en-v1.5` + `BAAI/bge-reranker-base` on uploaded PDFs!

### Option B: Render (Fastest GitHub auto-deploy — FREE 512 MB RAM)
1. Copy `deploy/Dockerfile`, `deploy/.dockerignore`, and `deploy/render.yaml` to the repo root.
2. Push to GitHub.
3. Go to Render -> **New + -> Blueprint** -> pick your repo -> **Apply**.
4. Render auto-generates `HRE_JWT_SECRET`, builds the Docker container, and gives you a live HTTPS URL.
   *(Keep `HRE_EMBEDDER=hashing` + `HRE_RERANKER=lexical` on the 512 MB free tier so hybrid BM25 retrieval runs in <15 ms with zero OOMs.)*

### Option C: Fly.io
```bash
fly launch --no-deploy
fly secrets set HRE_JWT_SECRET="$(python -c 'import secrets; print(secrets.token_urlsafe(48))')"
fly deploy
```
