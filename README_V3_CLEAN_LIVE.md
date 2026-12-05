# Hybrid Retrieval Engine — Clean Live Website Kit (v3)

Streamlined live-website package built to work seamlessly with your **Gemini 2.5 Flash** (`GEMINI_API_KEY` + `HRE_ANSWERER=llm`) backend:

- **Simplified full-width Upload section:** Large drop zone for PDF / TXT / MD / HTML (+ Paste Text & Import URL tabs) with `Index & Analyze Document` directly underneath. Removed `Document ID`, `Workspace / Tenant`, and `Allowed Access Groups` fields (defaults to `default` / `public` behind the scenes).
- **Concise status banner:** Shows `Ready — 36 chunks indexed` instead of verbose workspace/keyword logs, plus small removable document chips.
- **Clean Results & Grounded Answer:** Keeps `Ask the documents`, the 4 mode pills + plain-English mode hint, `Search`, auto-synthesized `Answer` card (Full RAG with Gemini 2.5 Flash or offline extractive fallback), and clean ranked passages. Removed the raw JSON `stages: [...]` trace box and `Hide route` button.
- **Removed Sections 2 & 3:** No `Who can see what` ACL panel and no `Backend evaluation & security outcomes` panel on the live site (`eval/run_ablation.py` and `results/` stay strictly local).
- **Does not overwrite your `retrieval/` files:** Your passing Gemini 2.5 Flash `generateContent` implementation (`80 passed`) stays completely untouched.

## Paste this prompt into your CLI agent (Claude Code / Codex)

```text
I extracted `hre-live-clean-v3.zip` for the simplified live website. Apply these files cleanly without touching `retrieval/`:

1. Overwrite these files from `hre-live-clean-v3/`:
   - `ui/static/index.html`
   - `ui/static/style.css`
   - `ui/static/app.js`
   - `ui/static/favicon.svg`
   - `ui/workspace_api.py`
   - `api/deploy_app.py`
   - `tests/unit/test_clean_live_ui.py`
2. Copy `deploy/Dockerfile`, `deploy/.dockerignore`, and `deploy/render.yaml` to the repository root for live deployment.
3. Update `tests/unit/test_ui_server.py` if any old test checks for removed Section 2 / Section 3 / trace UI elements.
4. Run `pytest tests/unit -q` to verify all unit tests pass, then commit in micro-commits.
```

## Run locally with Gemini 2.5 Flash (PowerShell)

```powershell
$env:GEMINI_API_KEY = "your-google-ai-studio-key"
$env:HRE_ANSWERER = "llm"
$env:HRE_REWRITER = "llm"   # optional
uvicorn api.deploy_app:app --host 127.0.0.1 --port 8000 --workers 1
```
