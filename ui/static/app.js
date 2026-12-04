/**
 * Hybrid Retrieval Engine — Clean Live Website Console
 *
 * - Simplified full-width upload (defaults transparently to default/public behind the scenes)
 * - Concise status banner ("Ready — N chunks indexed")
 * - Clean Search + Grounded Answer experience (no raw JSON trace box, no Section 2/3 clutter)
 */
(function () {
  "use strict";

  const MODE_HINTS = {
    vector: "Searches by meaning with dense embeddings — catches paraphrases even without exact keyword overlap.",
    hybrid: "Searches by meaning and exact words together — best everyday default.",
    hybrid_rerank: "Fuses vector and BM25 hits, then reorders the top candidates with a reranker for higher precision.",
    hybrid_rerank_rewrite: "Rewrites your question before hybrid search and reranking to broaden recall on tricky queries.",
  };

  const state = {
    mode: "hybrid",
    uploadTab: "file",
    selectedFile: null,
    lastQuery: "",
    documents: [],
    suggestedQueries: [],
    answererMode: "extractive",
  };

  const $ = (id) => document.getElementById(id);

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function setUploadStatus(kind, message) {
    const el = $("upload-status");
    if (!el) return;
    el.hidden = false;
    el.className = "status-banner " + (kind === "ok" ? "is-ok" : "is-err");
    el.textContent = message;
  }

  async function refreshStatus() {
    const badge = $("api-status");
    const text = $("api-status-text");
    const meta = $("engine-meta");
    try {
      const res = await fetch("/ui/api/status");
      if (!res.ok) throw new Error("Status check failed");
      const data = await res.json();
      if (data.ok) {
        badge.className = "api-status is-ok";
        text.textContent = "API connected";
        state.answererMode = data.answerer || "extractive";
        const ragLabel = data.answerer === "llm" ? "Full RAG (LLM)" : "Extractive RAG";
        meta.hidden = false;
        meta.textContent = `${data.embedder} · ${ragLabel} · ${data.docs_count} doc${data.docs_count === 1 ? "" : "s"}`;
      } else {
        badge.className = "api-status is-err";
        text.textContent = "API unreachable";
      }
    } catch (_err) {
      badge.className = "api-status is-err";
      text.textContent = "API unreachable";
    }
  }

  async function refreshDocs() {
    try {
      const res = await fetch("/ui/api/workspace");
      if (!res.ok) return;
      const data = await res.json();
      state.documents = data.documents || [];
      state.suggestedQueries = data.suggested_queries || [];
      renderSuggestions();
      renderLoadedDocs();
    } catch (_err) {
      // Non-fatal on startup
    }
  }

  function renderSuggestions() {
    const bar = $("suggestions-bar");
    if (!bar) return;
    if (!state.suggestedQueries.length) {
      bar.innerHTML = `<span class="suggestions-empty">Upload a document below to generate live queries.</span>`;
      return;
    }
    const links = state.suggestedQueries
      .map((q) => `<button type="button" class="suggestion-link" data-suggest="${esc(q)}">${esc(q)}</button>`)
      .join(" · ");
    bar.innerHTML = `<span>Try from your docs:</span> ${links}`;
  }

  function renderLoadedDocs() {
    const bar = $("loaded-docs-bar");
    if (!bar) return;
    if (!state.documents.length) {
      bar.hidden = true;
      bar.innerHTML = "";
      return;
    }
    bar.hidden = false;
    bar.innerHTML = state.documents
      .map(
        (doc) => `
        <span class="doc-chip">
          <span>${esc(doc.doc_id)} (${doc.chunk_count} chunks)</span>
          <button type="button" class="doc-chip-remove" data-delete-doc="${esc(doc.doc_id)}" title="Remove document">&times;</button>
        </span>`
      )
      .join("");
  }

  function updateModeHint() {
    const el = $("mode-hint");
    if (el) el.textContent = MODE_HINTS[state.mode] || MODE_HINTS.hybrid;
  }

  async function runAnswer(query) {
    const panel = $("answer-panel");
    const out = $("answer-output");
    const btn = $("answer-btn");
    const tag = $("answer-mode-tag");

    panel.hidden = false;
    btn.disabled = true;
    tag.textContent = state.answererMode === "llm" ? "Synthesizing with LLM..." : "Grounded extractive answer";
    out.textContent = "Generating grounded answer from retrieved passages...";

    try {
      const res = await fetch("/ui/api/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, mode: state.mode, k: 5 }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `Answer failed (${res.status})`);

      const data = body.data || body;
      const answerText = data.answer || data.text || "No grounded answer could be generated from the uploaded documents.";
      const citations = data.citations || [];
      const citeHtml = citations.length
        ? `<div class="citations-row">${citations
            .map((c) => {
              const label = typeof c === "string" ? c : c.doc_id || c.chunk_id || "source";
              return `<span class="tag">[${esc(label)}]</span>`;
            })
            .join("")}</div>`
        : "";

      tag.textContent = state.answererMode === "llm" ? "LLM Grounded RAG" : "Extractive RAG";
      out.innerHTML = `<div>${esc(answerText)}</div>${citeHtml}`;
    } catch (err) {
      out.innerHTML = `<span style="color:#b91c1c;">${esc(err.message || "Answer generation failed.")}</span>`;
    } finally {
      btn.disabled = false;
    }
  }

  async function runSearch(overrideQuery) {
    const input = $("search-input");
    const query = (overrideQuery !== undefined ? overrideQuery : input.value).trim();
    if (!query) return;
    input.value = query;
    state.lastQuery = query;

    const searchBtn = $("search-btn");
    const resultsEl = $("search-results");
    const metaEl = $("results-meta");
    const answerPanel = $("answer-panel");

    searchBtn.disabled = true;
    metaEl.textContent = "";
    resultsEl.innerHTML = `<div class="empty-card">Searching indexed documents...</div>`;

    try {
      const t0 = performance.now();
      const res = await fetch("/ui/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query, mode: state.mode, k: 5 }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `Search failed (${res.status})`);

      const payload = body.data || body;
      const results = payload.results || payload.chunks || [];
      const elapsed = Math.round(performance.now() - t0);

      if (!results.length) {
        answerPanel.hidden = true;
        metaEl.textContent = `0 matches · ${elapsed} ms`;
        resultsEl.innerHTML = `
          <div class="empty-card">
            No matching passages found for <strong>"${esc(query)}"</strong>. Upload a document above or try another phrase.
          </div>`;
        return;
      }

      metaEl.textContent = `${results.length} passage${results.length === 1 ? "" : "s"} · ${elapsed} ms`;
      resultsEl.innerHTML = results
        .map((item, idx) => {
          const docId = item.doc_id || item.document_id || "document";
          const score = typeof item.score === "number" ? item.score.toFixed(4) : (item.score ?? "");
          const text = item.text || item.content || "";
          return `
            <article class="result-card">
              <div class="result-head">
                <div><span class="result-rank">#${idx + 1}</span> <strong>${esc(docId)}</strong></div>
                <span class="mono-muted">score: ${esc(score)}</span>
              </div>
              <p class="result-text">${esc(text)}</p>
            </article>`;
        })
        .join("");

      // Automatically produce the grounded answer right above the passages
      await runAnswer(query);
    } catch (err) {
      answerPanel.hidden = true;
      resultsEl.innerHTML = `<div class="status-banner is-err">${esc(err.message || "Search failed.")}</div>`;
    } finally {
      searchBtn.disabled = false;
    }
  }

  async function handleUpload() {
    const btn = $("upload-submit-btn");
    btn.disabled = true;
    btn.textContent = "Indexing...";

    try {
      let data;
      if (state.uploadTab === "file") {
        if (!state.selectedFile) throw new Error("Drop or choose a PDF, TXT, MD, or HTML file first.");
        const fd = new FormData();
        fd.append("file", state.selectedFile);
        const res = await fetch("/ui/api/upload-file", { method: "POST", body: fd });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || `Upload failed (${res.status})`);
        data = body;
        state.selectedFile = null;
        $("file-input").value = "";
        $("selected-file-pill").hidden = true;
      } else if (state.uploadTab === "paste") {
        const text = ($("paste-input").value || "").trim();
        if (!text) throw new Error("Paste some text first.");
        const docId = `note-${Date.now().toString(36)}`;
        const res = await fetch("/ui/api/upload-text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ doc_id: docId, text }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || `Ingest failed (${res.status})`);
        data = body;
        $("paste-input").value = "";
      } else {
        const url = ($("url-input").value || "").trim();
        if (!url) throw new Error("Enter a public http:// or https:// document URL first.");
        const res = await fetch("/ui/api/upload-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || `URL import failed (${res.status})`);
        data = body;
        $("url-input").value = "";
      }

      const chunks = data.chunks_indexed ?? 1;
      setUploadStatus("ok", `Ready — ${chunks} chunk${chunks === 1 ? "" : "s"} indexed`);
      await Promise.all([refreshDocs(), refreshStatus()]);
      if (state.lastQuery) await runSearch(state.lastQuery);
    } catch (err) {
      setUploadStatus("err", err.message || "Failed to index document.");
    } finally {
      btn.disabled = false;
      btn.textContent = "Index & Analyze Document";
    }
  }

  async function deleteDoc(docId) {
    const res = await fetch(`/ui/api/docs/${encodeURIComponent(docId)}`, { method: "DELETE" });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      setUploadStatus("err", body.detail || "Could not remove document.");
      return;
    }
    setUploadStatus("ok", `Removed "${docId}"`);
    await Promise.all([refreshDocs(), refreshStatus()]);
    if (state.lastQuery) await runSearch(state.lastQuery);
  }

  // Event Wiring
  $("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  $("answer-btn").addEventListener("click", () => {
    if (state.lastQuery) runAnswer(state.lastQuery);
  });

  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.mode = pill.dataset.mode;
      document.querySelectorAll(".mode-pill").forEach((p) => p.classList.toggle("is-active", p === pill));
      updateModeHint();
      if (state.lastQuery) runSearch(state.lastQuery);
    });
  });

  $("suggestions-bar").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-suggest]");
    if (btn) runSearch(btn.dataset.suggest);
  });

  document.querySelectorAll("[data-upload-tab]").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.uploadTab = btn.dataset.uploadTab;
      document.querySelectorAll("[data-upload-tab]").forEach((b) => b.classList.toggle("is-active", b === btn));
      document.querySelectorAll("[data-upload-pane]").forEach((pane) => {
        pane.hidden = pane.dataset.uploadPane !== state.uploadTab;
      });
    });
  });

  const dropzone = $("dropzone");
  const fileInput = $("file-input");

  function selectFile(f) {
    state.selectedFile = f;
    const pill = $("selected-file-pill");
    if (f) {
      pill.hidden = false;
      pill.textContent = `${f.name} (${Math.max(1, Math.round(f.size / 1024))} KB)`;
    } else {
      pill.hidden = true;
    }
  }

  dropzone.addEventListener("click", () => fileInput.click());
  dropzone.addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      fileInput.click();
    }
  });
  fileInput.addEventListener("change", (e) => {
    if (e.target.files?.[0]) selectFile(e.target.files[0]);
  });
  dropzone.addEventListener("dragover", (e) => {
    e.preventDefault();
    dropzone.classList.add("is-dragover");
  });
  dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-dragover"));
  dropzone.addEventListener("drop", (e) => {
    e.preventDefault();
    dropzone.classList.remove("is-dragover");
    if (e.dataTransfer?.files?.[0]) selectFile(e.dataTransfer.files[0]);
  });

  $("upload-submit-btn").addEventListener("click", handleUpload);

  $("loaded-docs-bar").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-delete-doc]");
    if (btn) deleteDoc(btn.dataset.deleteDoc);
  });

  updateModeHint();
  refreshStatus();
  refreshDocs();
})();
