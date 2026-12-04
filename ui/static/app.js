/**
 * Hybrid Retrieval Engine — Real-Time Workspace Console
 * Zero pre-seeded people, zero pre-seeded companies, zero fake corpus.
 * Starts clean with "Ask the documents" and dynamically updates from uploads.
 */
(function () {
  "use strict";

  const state = {
    mode: "hybrid",
    uploadTab: "file",
    selectedFile: null,
    lastQuery: "",
    showRoute: true,
    documents: [],
    tenants: [],
    groups: [],
    suggestedQueries: [],
    viewers: [
      {
        id: "viewer-default",
        label: "Workspace Owner",
        user_id: "owner",
        tenant_id: "default",
        groups: ["public"],
        removable: false,
      },
    ],
    activeViewerId: "viewer-default",
  };

  const $ = (id) => document.getElementById(id);
  const el = (tag, props = {}, ...kids) => {
    const node = Object.assign(document.createElement(tag), props);
    for (const k of kids) {
      if (k !== null && k !== undefined && k !== false) node.append(k);
    }
    return node;
  };

  function esc(str) {
    return String(str ?? "")
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function activeViewer() {
    return state.viewers.find((v) => v.id === state.activeViewerId) || state.viewers[0];
  }

  function parseGroupsCsv(raw) {
    return Array.from(
      new Set(
        String(raw || "")
          .split(",")
          .map((s) => s.trim().toLowerCase())
          .filter(Boolean)
      )
    );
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
        meta.hidden = false;
        meta.textContent = `${data.embedder} · ${data.reranker} · ${data.docs_count} doc${data.docs_count === 1 ? "" : "s"}`;
      } else {
        badge.className = "api-status is-err";
        text.textContent = "API unreachable";
      }
    } catch (_err) {
      badge.className = "api-status is-err";
      text.textContent = "API unreachable";
    }
  }

  async function refreshWorkspace() {
    const viewer = activeViewer();
    const qs = new URLSearchParams({
      tenant_id: viewer.tenant_id,
      groups: viewer.groups.join(","),
    });
    try {
      const res = await fetch(`/ui/api/workspace?${qs.toString()}`);
      if (!res.ok) return;
      const data = await res.json();
      state.documents = data.documents || [];
      state.tenants = data.tenants || [];
      state.groups = data.groups || [];
      state.suggestedQueries = data.suggested_queries || [];
      renderAll();
    } catch (_err) {
      // Ignore transient startup failure
    }
  }

  function renderSuggestions() {
    const bar = $("suggestions-bar");
    if (!bar) return;
    if (!state.suggestedQueries.length) {
      bar.replaceChildren(el("span", { className: "suggestions-empty" }, "Upload a document below to generate live queries."));
      return;
    }
    const kids = [el("span", {}, "Try from your docs: "), ];
    state.suggestedQueries.forEach((q, idx) => {
      if (idx > 0) kids.push(" · ");
      const btn = el("button", { type: "button", className: "suggestion-link" }, q);
      btn.dataset.suggest = q;
      kids.push(btn);
    });
    bar.replaceChildren(...kids);
  }

  function renderDatalistAndQuickTags() {
    const dl = $("known-tenants-list");
    if (dl) {
      const uniqueTenants = Array.from(new Set(["default", ...state.tenants]));
      dl.replaceChildren(...uniqueTenants.map((t) => el("option", { value: t })));
    }
    const chipBox = $("upload-group-chips");
    if (chipBox) {
      const known = Array.from(new Set(["public", ...state.groups]));
      const current = new Set(parseGroupsCsv($("upload-groups-input")?.value));
      chipBox.replaceChildren(
        ...known.map((g) => {
          const btn = el("button", { type: "button", className: `mini-btn ${current.has(g) ? "is-active" : ""}` }, g);
          btn.dataset.quickGroup = g;
          return btn;
        })
      );
    }
  }

  function renderViewers() {
    const list = $("viewers-list");
    const count = $("viewer-count");
    const viewer = activeViewer();
    if (count) count.textContent = String(state.viewers.length);
    if (!list) return;

    list.replaceChildren(
      ...state.viewers.map((v) => {
        const isActive = v.id === viewer.id;
        const groupTags = v.groups.length
          ? v.groups.map((g) => el("span", { className: "tag" }, g))
          : [el("span", { className: "tag is-dashed" }, "no groups")];
        const delBtn = v.removable
          ? (() => {
              const b = el("button", { type: "button", className: "mini-btn is-danger", title: "Remove viewer" }, "x");
              b.dataset.removeViewer = v.id;
              return b;
            })()
          : null;
        const right = el("div", { style: "text-align:right;display:flex;flex-direction:column;align-items:flex-end;gap:5px;" },
          el("span", { className: "mono-muted" }, v.tenant_id.toUpperCase()),
          delBtn,
        );
        const row = el("div", { className: `viewer-row ${isActive ? "is-active" : ""}` },
          el("div", {}, el("div", { className: "viewer-name" }, v.label), el("div", { className: "tag-row" }, ...groupTags)),
          right,
        );
        row.dataset.selectViewer = v.id;
        return row;
      })
    );

    const resultsHeading = $("results-heading");
    if (resultsHeading) resultsHeading.textContent = `Results for ${viewer.label}`;
    const answerHeading = $("answer-heading");
    if (answerHeading) answerHeading.textContent = `Answer for ${viewer.label}`;
    const docsNote = $("docs-viewer-note");
    if (docsNote) docsNote.textContent = `Shown for ${viewer.label}`;
  }

  function renderDocuments() {
    const list = $("documents-list");
    const count = $("doc-count");
    if (count) count.textContent = String(state.documents.length);
    if (!list) return;

    if (!state.documents.length) {
      list.replaceChildren(
        el("div", { className: "empty-card" }, "No documents indexed yet. Upload a PDF, TXT, MD, HTML, or URL above to populate the corpus in real time.")
      );
      return;
    }

    const allKnownGroups = Array.from(new Set(["public", ...state.groups]));

    list.replaceChildren(
      ...state.documents.map((doc) => {
        const docGroups = new Set(doc.acl_groups || []);
        const groupToggleButtons = Array.from(new Set([...allKnownGroups, ...docGroups])).map((g) => {
          const active = docGroups.has(g);
          const btn = el("button", { type: "button", className: `mini-btn ${active ? "is-active" : ""}` }, g);
          if (!active) btn.style.opacity = "0.45";
          btn.dataset.toggleAclDoc = doc.doc_id;
          btn.dataset.tenant = doc.tenant_id;
          btn.dataset.group = g;
          return btn;
        });

        const kwTags = (doc.top_keywords || []).slice(0, 5).map((kw) => el("span", { className: "tag is-kw" }, `#${kw}`));
        const accessBadge = doc.can_read
          ? el("span", { className: "badge-read" }, "CAN READ")
          : el("span", { className: "badge-locked" }, "LOCKED");
        const delBtn = el("button", { type: "button", className: "mini-btn is-danger" }, "delete");
        delBtn.dataset.deleteDoc = doc.doc_id;
        delBtn.dataset.tenant = doc.tenant_id;

        const left = el("div", { style: "min-width:0;flex:1;" },
          el("div", { className: "doc-id" }, doc.doc_id),
          el("div", { className: "doc-meta" }, `${doc.chunk_count} chunk${doc.chunk_count === 1 ? "" : "s"} · ${doc.word_count.toLocaleString()} words · ~${doc.est_read_minutes} min read`),
          el("div", { className: "tag-row" }, ...groupToggleButtons),
          kwTags.length ? el("div", { className: "tag-row" }, ...kwTags) : null,
        );
        const right = el("div", { style: "text-align:right;white-space:nowrap;display:flex;flex-direction:column;align-items:flex-end;gap:4px;" },
          el("span", { className: "mono-muted" }, doc.tenant_id.toUpperCase()),
          accessBadge,
          delBtn,
        );
        return el("div", { className: "doc-row" }, left, right);
      })
    );
  }

  function renderAll() {
    renderSuggestions();
    renderDatalistAndQuickTags();
    renderViewers();
    renderDocuments();
  }

  async function runSearch(overrideQuery) {
    const input = $("search-input");
    const query = (overrideQuery !== undefined ? overrideQuery : input.value).trim();
    if (!query) return;
    input.value = query;
    state.lastQuery = query;

    const viewer = activeViewer();
    const resultsEl = $("search-results");
    const routeEl = $("route-trace");
    const routeBtn = $("toggle-route-btn");
    const answerBtn = $("answer-btn");
    const answerOut = $("answer-output");

    answerOut.hidden = true;
    resultsEl.replaceChildren(
      el("div", { className: "empty-card" }, "Searching indexed documents as ", el("strong", {}, viewer.label), "...")
    );

    try {
      const res = await fetch("/ui/api/search", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mode: state.mode,
          k: 5,
          tenant_id: viewer.tenant_id,
          user_id: viewer.user_id,
          groups: viewer.groups,
        }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `Search failed (${res.status})`);

      const payload = body.data || {};
      const results = payload.results || payload.chunks || [];
      const trace = payload.trace || payload.stages || null;

      if (trace) {
        routeBtn.hidden = false;
        routeEl.hidden = !state.showRoute;
        const entries = Array.isArray(trace)
          ? trace.map((s) => el("span", { className: "trace-chip" }, `${s.stage || s.name || "stage"}: ${s.ms ?? s.latency_ms ?? ""}ms`))
          : Object.entries(trace).map(([k, v]) => el("span", { className: "trace-chip" }, el("strong", {}, k), `: ${typeof v === "object" ? JSON.stringify(v) : v}`));
        routeEl.replaceChildren(...(entries.length ? entries : [el("span", { className: "trace-chip" }, `mode: ${state.mode}`)]));
      } else {
        routeBtn.hidden = true;
        routeEl.hidden = true;
      }

      if (!results.length) {
        answerBtn.disabled = true;
        resultsEl.replaceChildren(
          el("div", { className: "empty-card" },
            "No readable chunks matched ",
            el("strong", {}, `"${query}"`),
            " for ",
            el("strong", {}, viewer.label),
            " (workspace ",
            el("code", {}, viewer.tenant_id),
            ", groups ",
            el("code", {}, `[${viewer.groups.join(", ")}]`),
            ").",
          )
        );
        return;
      }

      answerBtn.disabled = false;
      resultsEl.replaceChildren(
        ...results.map((item, idx) => {
          const docId = item.doc_id || item.document_id || "unknown";
          const score = typeof item.score === "number" ? item.score.toFixed(4) : (item.score ?? "");
          const text = item.text || item.content || "";
          return el("article", { className: "result-card" },
            el("div", { className: "result-head" },
              el("div", {}, el("span", { className: "result-rank" }, `#${idx + 1}`), " ", el("strong", {}, docId)),
              el("span", { className: "mono-muted" }, `score: ${score}`),
            ),
            el("p", { className: "result-text" }, text),
          );
        })
      );
    } catch (err) {
      answerBtn.disabled = true;
      resultsEl.replaceChildren(el("div", { className: "status-banner is-err" }, err.message || "Search failed."));
    }
  }

  async function runAnswer() {
    const query = (state.lastQuery || $("search-input").value).trim();
    if (!query) return;

    const viewer = activeViewer();
    const out = $("answer-output");
    const btn = $("answer-btn");
    btn.disabled = true;
    out.hidden = false;
    out.textContent = "Generating grounded answer from readable chunks...";

    try {
      const res = await fetch("/ui/api/answer", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          query,
          mode: state.mode,
          k: 5,
          tenant_id: viewer.tenant_id,
          user_id: viewer.user_id,
          groups: viewer.groups,
        }),
      });
      const body = await res.json().catch(() => ({}));
      if (!res.ok) throw new Error(body.detail || `Answer failed (${res.status})`);

      const data = body.data || {};
      const answerText = data.answer || data.text || "No grounded answer returned.";
      const citations = data.citations || [];
      const citeRow = citations.length
        ? el("div", { className: "citations-row" }, ...citations.map((c) => el("span", { className: "tag" }, `[${typeof c === "string" ? c : c.doc_id || c.chunk_id || JSON.stringify(c)}]`)))
        : null;
      out.replaceChildren(el("div", {}, answerText), citeRow);
    } catch (err) {
      out.replaceChildren(el("span", { style: "color:#b91c1c;" }, err.message || "Answer generation failed."));
    } finally {
      btn.disabled = false;
    }
  }

  async function handleUpload() {
    const btn = $("upload-submit-btn");
    const tenant = ($("upload-tenant-input").value || "default").trim().toLowerCase() || "default";
    const groups = parseGroupsCsv($("upload-groups-input").value);
    const customDocId = ($("doc-id-input").value || "").trim();

    btn.disabled = true;
    btn.textContent = "Indexing & Analyzing...";

    try {
      let data;
      if (state.uploadTab === "file") {
        if (!state.selectedFile) throw new Error("Drop or choose a PDF, TXT, MD, or HTML file first.");
        const fd = new FormData();
        fd.append("file", state.selectedFile);
        fd.append("tenant_id", tenant);
        fd.append("acl_groups", groups.join(","));
        if (customDocId) fd.append("doc_id", customDocId);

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
        const docId = customDocId || `note-${Date.now().toString(36)}`;
        const res = await fetch("/ui/api/upload-text", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ tenant_id: tenant, doc_id: docId, text, acl_groups: groups }),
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
          body: JSON.stringify({
            tenant_id: tenant,
            url,
            doc_id: customDocId || null,
            acl_groups: groups,
          }),
        });
        const body = await res.json().catch(() => ({}));
        if (!res.ok) throw new Error(body.detail || `URL import failed (${res.status})`);
        data = body;
        $("url-input").value = "";
      }

      $("doc-id-input").value = "";

      const viewer = activeViewer();
      if (viewer.id === "viewer-default") {
        viewer.tenant_id = data.tenant_id || tenant;
        const merged = new Set([...viewer.groups, ...(data.acl_groups || [])]);
        viewer.groups = Array.from(merged);
      }

      setUploadStatus(
        "ok",
        `Indexed "${data.doc_id}" (${data.chunks_indexed} chunks, ${data.word_count} words in ${data.ingest_ms} ms) under workspace "${data.tenant_id}" [${(data.acl_groups || []).join(", ") || "locked"}]. Keywords: ${(data.top_keywords || []).slice(0, 4).join(", ") || "n/a"}.`
      );

      await Promise.all([refreshWorkspace(), refreshStatus()]);
      if (state.lastQuery) await runSearch(state.lastQuery);
    } catch (err) {
      setUploadStatus("err", err.message || "Failed to index document.");
    } finally {
      btn.disabled = false;
      btn.textContent = "Index & Analyze Document";
    }
  }

  async function toggleDocAcl(docId, tenantId, group) {
    const target = state.documents.find((d) => d.doc_id === docId && d.tenant_id === tenantId);
    if (!target) return;
    const next = new Set(target.acl_groups || []);
    if (next.has(group)) next.delete(group);
    else next.add(group);

    const res = await fetch(`/ui/api/docs/${encodeURIComponent(docId)}/acl`, {
      method: "PUT",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ tenant_id: tenantId, acl_groups: Array.from(next), acl_users: [] }),
    });
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      setUploadStatus("err", body.detail || "ACL update failed.");
      return;
    }
    setUploadStatus("ok", `Updated ACL for "${docId}" -> [${Array.from(next).join(", ") || "empty (locked)"}].`);
    await refreshWorkspace();
    if (state.lastQuery) await runSearch(state.lastQuery);
  }

  async function deleteDoc(docId, tenantId) {
    const res = await fetch(
      `/ui/api/docs/${encodeURIComponent(docId)}?tenant_id=${encodeURIComponent(tenantId)}`,
      { method: "DELETE" }
    );
    if (!res.ok) {
      const body = await res.json().catch(() => ({}));
      setUploadStatus("err", body.detail || "Delete failed.");
      return;
    }
    setUploadStatus("ok", `Deleted "${docId}" from workspace "${tenantId}" (dense + BM25).`);
    await Promise.all([refreshWorkspace(), refreshStatus()]);
    if (state.lastQuery) await runSearch(state.lastQuery);
  }

  async function loadEvalSummary() {
    const container = $("eval-container");
    const label = $("eval-source-label");
    try {
      const res = await fetch("/ui/api/eval-summary");
      const body = await res.json();
      if (!body.available || !body.data) {
        container.className = "empty-card";
        container.replaceChildren(
          "No measured ablation report found in ",
          el("code", {}, "results/"),
          " yet. Run ",
          el("code", {}, "python -m eval.run_ablation --all --out results/scifact"),
          " on your GPU to populate real BEIR metrics here.",
        );
        return;
      }
      label.textContent = body.source || "";
      const rows = Array.isArray(body.data) ? body.data : body.data.steps || body.data.runs || [];
      if (!rows.length) {
        container.className = "empty-card";
        container.textContent = JSON.stringify(body.data);
        return;
      }
      container.className = "";
      container.replaceChildren(
        el("table", { className: "eval-table" },
          el("thead", {}, el("tr", {}, ...["Step", "Recall@10", "MRR@10", "nDCG@10", "p95 (ms)", "Leakage"].map((h) => el("th", {}, h)))),
          el("tbody", {}, ...rows.map((r) => el("tr", {},
            el("td", {}, el("strong", {}, String(r.id || r.step || r.mode || ""))),
            el("td", {}, String(r.recall_at_10 ?? r.recall10 ?? "-")),
            el("td", {}, String(r.mrr_at_10 ?? r.mrr10 ?? "-")),
            el("td", {}, String(r.ndcg_at_10 ?? r.ndcg10 ?? "-")),
            el("td", {}, String(r.p95_ms ?? r.p95_latency_ms ?? "-")),
            el("td", {}, String(r.leakage_rate ?? "0")),
          )))
        )
      );
    } catch (_err) {
      container.className = "empty-card";
      container.textContent = "Could not load evaluation summary.";
    }
  }

  $("search-form").addEventListener("submit", (e) => {
    e.preventDefault();
    runSearch();
  });

  const MODE_HINTS = {
    vector: "Finds passages with a similar meaning, even if the exact words differ (fastest baseline).",
    hybrid: "Searches by meaning and exact words together — best everyday default.",
    hybrid_rerank: "Searches by meaning + exact words, then double-checks and puts the closest match first.",
    hybrid_rerank_rewrite: "Rewrites short or unclear questions into better search terms, then finds and ranks the best match.",
  };

  document.querySelectorAll(".mode-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.mode = pill.dataset.mode;
      document.querySelectorAll(".mode-pill").forEach((p) => p.classList.toggle("is-active", p === pill));
      const hint = $("mode-hint");
      if (hint) hint.textContent = MODE_HINTS[state.mode] || "";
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

  $("upload-group-chips").addEventListener("click", (e) => {
    const btn = e.target.closest("[data-quick-group]");
    if (!btn) return;
    const group = btn.dataset.quickGroup;
    const input = $("upload-groups-input");
    const set = new Set(parseGroupsCsv(input.value));
    if (set.has(group)) set.delete(group);
    else set.add(group);
    input.value = Array.from(set).join(", ");
    renderDatalistAndQuickTags();
  });

  $("upload-submit-btn").addEventListener("click", handleUpload);
  $("answer-btn").addEventListener("click", runAnswer);

  $("toggle-route-btn").addEventListener("click", () => {
    state.showRoute = !state.showRoute;
    $("route-trace").hidden = !state.showRoute;
    $("toggle-route-btn").textContent = state.showRoute ? "Hide route" : "Show route";
  });

  $("open-viewer-form-btn").addEventListener("click", () => {
    $("add-viewer-form").hidden = false;
    $("new-viewer-name").focus();
  });
  $("cancel-viewer-btn").addEventListener("click", () => {
    $("add-viewer-form").hidden = true;
  });

  $("add-viewer-form").addEventListener("submit", async (e) => {
    e.preventDefault();
    const label = $("new-viewer-name").value.trim();
    const tenant = ($("new-viewer-tenant").value.trim().toLowerCase() || "default").replace(/[^a-z0-9-]+/g, "-");
    const groups = parseGroupsCsv($("new-viewer-groups").value);
    if (!label) return;

    const id = "viewer-" + Date.now().toString(36);
    state.viewers.push({
      id,
      label,
      user_id: label.toLowerCase().replace(/[^a-z0-9]+/g, "-") || id,
      tenant_id: tenant,
      groups,
      removable: true,
    });
    state.activeViewerId = id;
    $("new-viewer-name").value = "";
    $("new-viewer-groups").value = "";
    $("add-viewer-form").hidden = true;

    await refreshWorkspace();
    if (state.lastQuery) await runSearch(state.lastQuery);
  });

  $("viewers-list").addEventListener("click", async (e) => {
    const del = e.target.closest("[data-remove-viewer]");
    if (del) {
      e.stopPropagation();
      const targetId = del.dataset.removeViewer;
      state.viewers = state.viewers.filter((v) => v.id !== targetId);
      if (state.activeViewerId === targetId) state.activeViewerId = state.viewers[0].id;
      await refreshWorkspace();
      if (state.lastQuery) await runSearch(state.lastQuery);
      return;
    }
    const row = e.target.closest("[data-select-viewer]");
    if (row) {
      state.activeViewerId = row.dataset.selectViewer;
      await refreshWorkspace();
      if (state.lastQuery) await runSearch(state.lastQuery);
    }
  });

  $("documents-list").addEventListener("click", (e) => {
    const aclBtn = e.target.closest("[data-toggle-acl-doc]");
    if (aclBtn) {
      toggleDocAcl(aclBtn.dataset.toggleAclDoc, aclBtn.dataset.tenant, aclBtn.dataset.group);
      return;
    }
    const delBtn = e.target.closest("[data-delete-doc]");
    if (delBtn) {
      deleteDoc(delBtn.dataset.deleteDoc, delBtn.dataset.tenant);
    }
  });

  renderAll();
  refreshStatus();
  refreshWorkspace();
  loadEvalSummary();
})();
