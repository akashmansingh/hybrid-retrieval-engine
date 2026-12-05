# Hybrid Retrieval Engine — Zero-Seed Real-Time Workspace (v2)

Replaces all pre-seeded demo personas, hardcoded companies, and pre-loaded documents with a **from-scratch real-time workspace**:

- Search bar opens empty with placeholder **`Ask the documents`**.
- **Zero pre-seeded data**: starts empty until you upload a local file (`.pdf`, `.txt`, `.md`, `.html`), paste text, or import a public URL (`Import URL` tab).
- **Real-time analysis (`ingest/doc_analyzer.py`)**: extracts word count, reading time, salient keywords, and live clickable query suggestions directly from your uploaded document.
- **Dynamic workspaces & custom JWT viewers**: upload into any workspace (`tenant_id`) + ACL group list, and click **+ Add viewer** to test real JWT isolation and `CAN READ` vs `LOCKED` live.
- Includes custom SVG favicon (`ui/static/favicon.svg`) and live `/ui/api/status` health indicator.

## Paste this prompt into your CLI agent (Claude Code / Codex)

```text
I extracted `hre-live-workspace-v2.zip` to switch the Console UI to a 100% zero-preseeded, from-scratch real-time workspace. Apply these updates cleanly:

1. Copy/overwrite these files from `hre-live-workspace-v2/` into the repo:
   - `ingest/doc_analyzer.py`
   - `ingest/upload_parser.py`
   - `ingest/url_fetcher.py`
   - `api/upload_router.py`
   - `api/prod_middleware.py`
   - `api/deploy_app.py`
   - `ui/workspace_api.py`
   - `ui/static/index.html`, `ui/static/style.css`, `ui/static/app.js`, `ui/static/favicon.svg`
   - `tests/unit/test_realtime_workspace.py`
2. Ensure `api/main.py` mounts `create_upload_router(...)` (exposing `/ingest/file`, `/ingest/url`, and `/docs`).
3. Remove any auto-seeding of pre-seeded personas/companies/documents on startup.
4. Update `tests/unit/test_ui_server.py` if any old assertions expect hardcoded demo personas or pre-seeded queries.
5. Run `pytest tests/unit -q` and commit in small micro-commits.
```

## Public URLs to test live in the "Import URL" tab

- **Attention Is All You Need (PDF):** `https://arxiv.org/pdf/1706.03762.pdf` -> query `scaled dot product attention`
- **IETF JWT Spec RFC 7519 (TXT):** `https://www.rfc-editor.org/rfc/rfc7519.txt` -> query `exp claim expiration`
- **FastAPI README (Markdown):** `https://raw.githubusercontent.com/fastapi/fastapi/master/README.md` -> query `automatic interactive API documentation`
