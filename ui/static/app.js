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

  const CSRF_HEADERS = { "X-HRE-Request": "1" };

  function formatErrorDetail(body, fallback) {
    const detail = body?.detail;
    if (typeof detail === "string" && detail.trim()) return detail;
    if (Array.isArray(detail) && detail.length) {
      return detail.map((item) => item?.msg || JSON.stringify(item)).join("; ");
    }
    return fallback;
  }

  function clearNode(el) {
    if (el) el.replaceChildren();
  }

  function textNode(text) {
    return document.createTextNode(String(text));
  }

  function setUploadStatus(kind, message) {
    const el = $("upload-status");
    if (!el) return;
    el.hidden = false;
    el.className = "status-banner " + (kind === "ok" ? "is-ok" : "is-err");
    el.textContent = message;
  }

  async function refreshStatus() {
    try {
      const res = await fetch("/ui/api/status");
      if (!res.ok) return;
      const data = await res.json();
      if (data.ok && data.answerer) {
        state.answererMode = data.answerer;
      }
    } catch (_err) {
      // Non-fatal on startup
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
      clearNode(bar);
      const empty = document.createElement("span");
      empty.className = "suggestions-empty";
      empty.textContent = "Upload a document below to generate live queries.";
      bar.appendChild(empty);
      return;
    }
    clearNode(bar);
    bar.appendChild(textNode("Try from your docs: "));
    state.suggestedQueries.forEach((query, idx) => {
      if (idx > 0) bar.appendChild(textNode(" · "));
      const link = document.createElement("button");
      link.type = "button";
      link.className = "suggestion-link";
      link.dataset.suggest = query;
      link.textContent = query;
      bar.appendChild(link);
    });
  }

  function renderLoadedDocs() {
    const bar = $("loaded-docs-bar");
    if (!bar) return;
    if (!state.documents.length) {
      bar.hidden = true;
      clearNode(bar);
      return;
    }
    bar.hidden = false;
    clearNode(bar);
    state.documents.forEach((doc) => {
      const chip = document.createElement("span");
      chip.className = "doc-chip";
      const label = document.createElement("span");
      label.textContent = `${doc.doc_id} (${doc.chunk_count} chunks)`;
      const remove = document.createElement("button");
      remove.type = "button";
      remove.className = "doc-chip-remove";
      remove.dataset.deleteDoc = doc.doc_id;
      remove.title = "Remove document";
      remove.textContent = "×";
      chip.append(label, remove);
      bar.appendChild(chip);
    });
  }

  function updateModeHint() {
    const el = $("mode-hint");
    if (el) el.textContent = MODE_HINTS[state.mode] || MODE_HINTS.hybrid;
  }

  let answerSeq = 0;
  let answerAbortController = null;

  async function runAnswer(query) {
    const panel = $("answer-panel");
    const out = $("answer-output");
    const btn = $("answer-btn");
    const tag = $("answer-mode-tag");

    if (answerAbortController) {
      answerAbortController.abort();
    }
    answerAbortController = new AbortController();
    const seq = ++answerSeq;
    const signal = answerAbortController.signal;

    panel.hidden = false;
    btn.disabled = true;
    tag.textContent = state.answererMode === "llm" ? "Synthesizing with LLM..." : "Grounded extractive answer";
    out.textContent = "Generating grounded answer from retrieved passages...";

    try {
      const res = await fetch("/ui/api/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...CSRF_HEADERS },
        body: JSON.stringify({ query, mode: state.mode, k: 5 }),
        signal,
      });
      if (seq !== answerSeq) return;
      const body = await res.json().catch(() => ({}));
      if (seq !== answerSeq) return;
      if (!res.ok) throw new Error(formatErrorDetail(body, `Answer failed (${res.status})`));

      const data = body.data || body;
      const answerText = data.answer || data.text || "No grounded answer could be generated from the uploaded documents.";
      const citations = data.citations || [];

      const notes = data.trace?.notes || [];
      const fellBack = notes.includes("answer model failed; used extractive fallback");
      tag.textContent = fellBack
        ? "Extractive fallback (LLM unavailable)"
        : state.answererMode === "llm"
          ? "LLM Grounded RAG"
          : "Extractive RAG";
      clearNode(out);
      const answer = document.createElement("div");
      answer.textContent = answerText;
      out.appendChild(answer);
      if (citations.length) {
        const row = document.createElement("div");
        row.className = "citations-row";
        citations.forEach((citation) => {
          const label = typeof citation === "string" ? citation : citation.doc_id || citation.chunk_id || "source";
          const tagNode = document.createElement("span");
          tagNode.className = "tag";
          tagNode.textContent = `[${label}]`;
          row.appendChild(tagNode);
        });
        out.appendChild(row);
      }
    } catch (err) {
      if (err?.name === "AbortError" || seq !== answerSeq) return;
      clearNode(out);
      const error = document.createElement("span");
      error.style.color = "#b91c1c";
      error.textContent = err.message || "Answer generation failed.";
      out.appendChild(error);
    } finally {
      if (seq === answerSeq) {
        btn.disabled = false;
      }
    }
  }

  let searchSeq = 0;
  let searchAbortController = null;

  async function runSearch(overrideQuery) {
    const input = $("search-input");
    const query = (overrideQuery !== undefined ? overrideQuery : input.value).trim();
    if (!query) return;
    input.value = query;
    state.lastQuery = query;

    if (searchAbortController) {
      searchAbortController.abort();
    }
    if (answerAbortController) {
      answerAbortController.abort();
      answerAbortController = null;
    }
    answerSeq += 1;
    searchAbortController = new AbortController();
    const seq = ++searchSeq;
    const signal = searchAbortController.signal;

    const searchBtn = $("search-btn");
    const resultsEl = $("search-results");
    const metaEl = $("results-meta");
    const answerPanel = $("answer-panel");

    searchBtn.disabled = true;
    metaEl.textContent = "";
    clearNode(resultsEl);
    const searching = document.createElement("div");
    searching.className = "empty-card";
    searching.textContent = "Searching indexed documents...";
    resultsEl.appendChild(searching);

    try {
      const t0 = performance.now();
      const res = await fetch("/ui/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json", ...CSRF_HEADERS },
        body: JSON.stringify({ query, mode: state.mode, k: 5 }),
        signal,
      });
      if (seq !== searchSeq) return;
      const body = await res.json().catch(() => ({}));
      if (seq !== searchSeq) return;
      if (!res.ok) throw new Error(formatErrorDetail(body, `Search failed (${res.status})`));

      const payload = body.data || body;
      const results = payload.results || payload.chunks || [];
      const elapsed = Math.round(performance.now() - t0);

      if (!results.length) {
        answerPanel.hidden = true;
        metaEl.textContent = `0 matches · ${elapsed} ms`;
        clearNode(resultsEl);
        const empty = document.createElement("div");
        empty.className = "empty-card";
        empty.append(textNode("No matching passages found for "));
        const quote = document.createElement("strong");
        quote.textContent = `"${query}"`;
        empty.append(quote, textNode(". Upload a document above or try another phrase."));
        resultsEl.appendChild(empty);
        return;
      }

      metaEl.textContent = `${results.length} passage${results.length === 1 ? "" : "s"} · ${elapsed} ms`;
      clearNode(resultsEl);
      results.forEach((item, idx) => {
        const docId = item.doc_id || item.document_id || "document";
        const score = typeof item.score === "number" ? item.score.toFixed(4) : (item.score ?? "");
        const text = item.text || item.content || "";
        const card = document.createElement("article");
        card.className = "result-card";
        const head = document.createElement("div");
        head.className = "result-head";
        const identity = document.createElement("div");
        const rank = document.createElement("span");
        rank.className = "result-rank";
        rank.textContent = `#${idx + 1}`;
        const name = document.createElement("strong");
        name.textContent = docId;
        identity.append(rank, textNode(" "), name);
        const scoreNode = document.createElement("span");
        scoreNode.className = "mono-muted";
        scoreNode.textContent = `score: ${score}`;
        head.append(identity, scoreNode);
        const body = document.createElement("p");
        body.className = "result-text";
        body.textContent = text;
        card.append(head, body);
        resultsEl.appendChild(card);
      });

      // Automatically produce the grounded answer right above the passages
      await runAnswer(query);
    } catch (err) {
      if (err?.name === "AbortError" || seq !== searchSeq) return;
      answerPanel.hidden = true;
      clearNode(resultsEl);
      const error = document.createElement("div");
      error.className = "status-banner is-err";
      error.textContent = err.message || "Search failed.";
      resultsEl.appendChild(error);
    } finally {
      if (seq === searchSeq) {
        searchBtn.disabled = false;
      }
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
        const res = await fetch("/ui/api/upload-file", { method: "POST", headers: CSRF_HEADERS, body: fd });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(formatErrorDetail(body, `Upload failed (${res.status})`));
        data = body;
        state.selectedFile = null;
        $("file-input").value = "";
        $("selected-file-pill").hidden = true;
      } else if (state.uploadTab === "paste") {
        const text = ($("paste-input").value || "").trim();
        if (!text) throw new Error("Paste some text first.");
        const suffix = typeof crypto?.randomUUID === "function" ? crypto.randomUUID().slice(0, 8) : Math.random().toString(36).slice(2, 10);
        const docId = `note-${Date.now().toString(36)}-${suffix}`;
        const res = await fetch("/ui/api/upload-text", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...CSRF_HEADERS },
          body: JSON.stringify({ doc_id: docId, text }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(formatErrorDetail(body, `Ingest failed (${res.status})`));
        data = body;
        $("paste-input").value = "";
      } else {
        const url = ($("url-input").value || "").trim();
        if (!url) throw new Error("Enter a public http:// or https:// document URL first.");
        const res = await fetch("/ui/api/upload-url", {
          method: "POST",
          headers: { "Content-Type": "application/json", ...CSRF_HEADERS },
          body: JSON.stringify({ url }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(formatErrorDetail(body, `URL import failed (${res.status})`));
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
    try {
      const res = await fetch(`/ui/api/docs/${encodeURIComponent(docId)}`, { method: "DELETE", headers: CSRF_HEADERS });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setUploadStatus("err", formatErrorDetail(body, "Could not remove document."));
        return;
      }
      setUploadStatus("ok", `Removed "${docId}"`);
      await Promise.all([refreshDocs(), refreshStatus()]);
      if (state.lastQuery) await runSearch(state.lastQuery);
    } catch (err) {
      setUploadStatus("err", err?.message || "Could not remove document.");
    }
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
