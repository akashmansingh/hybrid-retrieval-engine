/**
 * Hybrid Retrieval Engine - Live Document Upload & ACL Manager
 *
 * Drop-in widget for ui/static/index.html.
 * Talks exclusively to /ui/api/* (which signs real HS256 JWTs for the chosen
 * demo company admin and hits /ingest/file, /ingest, /docs, /docs/{id}/acl,
 * and DELETE /docs/{id}).
 */
(function (global) {
  "use strict";

  const ALL_GROUPS = ["staff", "finance", "execs"];

  function escapeHtml(str) {
    return String(str)
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function createUploadPanel(options) {
    const opts = Object.assign(
      {
        rootSelector: "#hre-upload-root",
        apiPrefix: "/ui/api",
        getActivePersona: () => "elena",
        onCorpusChanged: null, // callback(eventInfo) -> trigger re-search & doc list refresh
      },
      options || {}
    );

    const root = document.querySelector(opts.rootSelector);
    if (!root) return null;

    let activeTab = "file";
    let selectedFile = null;
    let liveDocs = [];

    const els = {
      tabFile: root.querySelector('[data-hre-tab="file"]'),
      tabPaste: root.querySelector('[data-hre-tab="paste"]'),
      paneFile: root.querySelector('[data-hre-pane="file"]'),
      panePaste: root.querySelector('[data-hre-pane="paste"]'),
      dropzone: root.querySelector("[data-hre-dropzone]"),
      fileInput: root.querySelector("[data-hre-file-input]"),
      fileBadge: root.querySelector("[data-hre-file-badge]"),
      pasteInput: root.querySelector("[data-hre-paste-input]"),
      docIdInput: root.querySelector("[data-hre-doc-id]"),
      tenantRadios: root.querySelectorAll('input[name="hre-upload-tenant"]'),
      groupChecks: root.querySelectorAll('input[name="hre-upload-group"]'),
      submitBtn: root.querySelector("[data-hre-submit]"),
      statusBar: root.querySelector("[data-hre-status]"),
      liveList: root.querySelector("[data-hre-live-docs]"),
    };

    function setStatus(kind, msg) {
      if (!els.statusBar) return;
      els.statusBar.className = "hre-status-bar " + (kind === "ok" ? "is-ok" : "is-err");
      els.statusBar.textContent = msg;
    }

    function clearStatus() {
      if (!els.statusBar) return;
      els.statusBar.className = "hre-status-bar";
      els.statusBar.textContent = "";
    }

    function selectedTenant() {
      for (const r of els.tenantRadios) {
        if (r.checked) return r.value;
      }
      return "acme";
    }

    function selectedGroups() {
      return Array.from(els.groupChecks)
        .filter((cb) => cb.checked)
        .map((cb) => cb.value);
    }

    function syncChipStyles() {
      root.querySelectorAll(".hre-acl-chip").forEach((chip) => {
        const input = chip.querySelector("input");
        if (input) chip.classList.toggle("is-checked", input.checked);
      });
    }

    function switchTab(tab) {
      activeTab = tab;
      clearStatus();
      if (els.tabFile) els.tabFile.classList.toggle("is-active", tab === "file");
      if (els.tabPaste) els.tabPaste.classList.toggle("is-active", tab === "paste");
      if (els.paneFile) els.paneFile.hidden = tab !== "file";
      if (els.panePaste) els.panePaste.hidden = tab !== "paste";
    }

    function setSelectedFile(file) {
      selectedFile = file;
      if (!els.fileBadge) return;
      if (file) {
        const kb = Math.max(1, Math.round(file.size / 1024));
        els.fileBadge.hidden = false;
        els.fileBadge.textContent = `${file.name} (${kb} KB)`;
        if (els.docIdInput && !els.docIdInput.value.trim()) {
          const stem = file.name.replace(/\.[^.]+$/, "").toLowerCase().replace(/[^a-z0-9]+/g, "-").replace(/^-|-$/g, "");
          els.docIdInput.placeholder = stem || "auto-from-filename";
        }
      } else {
        els.fileBadge.hidden = true;
        els.fileBadge.textContent = "";
      }
    }

    async function refreshDocs() {
      if (!els.liveList) return;
      const persona = encodeURIComponent(opts.getActivePersona() || "elena");
      try {
        const res = await fetch(`${opts.apiPrefix}/docs?persona=${persona}`);
        if (!res.ok) return;
        const data = await res.json();
        liveDocs = data.documents || [];
        renderDocs();
      } catch (_err) {
        // Non-fatal during initial boot
      }
    }

    function renderDocs() {
      if (!els.liveList) return;
      if (!liveDocs.length) {
        els.liveList.innerHTML = "";
        return;
      }

      els.liveList.innerHTML = liveDocs
        .map((doc) => {
          const groups = new Set(doc.acl_groups || []);
          const groupButtons = ALL_GROUPS.map((g) => {
            const active = groups.has(g);
            return `<button type="button" class="hre-mini-btn" data-hre-toggle-acl="${escapeHtml(doc.doc_id)}" data-tenant="${escapeHtml(doc.tenant_id)}" data-group="${g}" style="${active ? "background:#f5c400;font-weight:700;" : "opacity:0.45;"}">${g}</button>`;
          }).join(" ");

          const accessBadge = doc.can_read
            ? `<span class="hre-can-read">CAN READ</span>`
            : `<span class="hre-locked">LOCKED</span>`;

          return `
            <div class="hre-live-doc-row">
              <div>
                <div class="hre-live-doc-id">${escapeHtml(doc.doc_id)}</div>
                <div class="hre-live-doc-meta">
                  ${doc.chunk_count} chunk${doc.chunk_count === 1 ? "" : "s"} · toggle ACL: ${groupButtons}
                </div>
              </div>
              <div style="text-align:right;white-space:nowrap;">
                <div class="hre-live-doc-meta" style="margin:0 0 3px;">${escapeHtml(doc.tenant_id.toUpperCase())}</div>
                ${accessBadge}
                <span class="hre-doc-actions">
                  <button type="button" class="hre-mini-btn is-danger" data-hre-delete="${escapeHtml(doc.doc_id)}" data-tenant="${escapeHtml(doc.tenant_id)}" title="Delete document">del</button>
                </span>
              </div>
            </div>
          `;
        })
        .join("");
    }

    async function handleUpload() {
      clearStatus();
      const tenant = selectedTenant();
      const groups = selectedGroups();
      const customDocId = (els.docIdInput?.value || "").trim();

      if (els.submitBtn) {
        els.submitBtn.disabled = true;
        els.submitBtn.textContent = "Indexing...";
      }

      try {
        let data;
        if (activeTab === "file") {
          if (!selectedFile) {
            throw new Error("Choose or drop a PDF, TXT, MD, or HTML file first.");
          }
          const fd = new FormData();
          fd.append("file", selectedFile);
          fd.append("tenant", tenant);
          fd.append("acl_groups", groups.join(","));
          if (customDocId) fd.append("doc_id", customDocId);

          const res = await fetch(`${opts.apiPrefix}/upload-file`, { method: "POST", body: fd });
          const body = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(body.detail || `Upload failed (${res.status})`);
          data = body;
          setSelectedFile(null);
          if (els.fileInput) els.fileInput.value = "";
        } else {
          const text = (els.pasteInput?.value || "").trim();
          if (!text) throw new Error("Paste some document text first.");
          const docId = customDocId || `note-${Date.now().toString(36)}`;
          const res = await fetch(`${opts.apiPrefix}/upload-text`, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ tenant, doc_id: docId, text, acl_groups: groups }),
          });
          const body = await res.json().catch(() => ({}));
          if (!res.ok) throw new Error(body.detail || `Ingest failed (${res.status})`);
          data = body;
          if (els.pasteInput) els.pasteInput.value = "";
        }

        if (els.docIdInput) els.docIdInput.value = "";
        const aclLabel = groups.length ? groups.join(", ") : "empty ACL (locked to everyone)";
        setStatus(
          "ok",
          `Indexed "${data.doc_id}" (${data.chunks_indexed} chunks in ${data.ingest_ms} ms) under ${tenant.toUpperCase()} [${aclLabel}] — searchable immediately.`
        );
        await refreshDocs();
        if (typeof opts.onCorpusChanged === "function") {
          opts.onCorpusChanged({ action: "upload", doc: data });
        }
      } catch (err) {
        setStatus("err", err.message || "Upload failed.");
      } finally {
        if (els.submitBtn) {
          els.submitBtn.disabled = false;
          els.submitBtn.textContent = "Index & Make Searchable";
        }
      }
    }

    async function toggleAcl(docId, tenant, group) {
      const target = liveDocs.find((d) => d.doc_id === docId && d.tenant_id === tenant);
      if (!target) return;
      const next = new Set(target.acl_groups || []);
      if (next.has(group)) next.delete(group);
      else next.add(group);

      const res = await fetch(`${opts.apiPrefix}/docs/${encodeURIComponent(docId)}/acl`, {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ tenant, acl_groups: Array.from(next), acl_users: [] }),
      });
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setStatus("err", body.detail || "Failed to update ACL.");
        return;
      }
      setStatus("ok", `Updated ACL for "${docId}" -> [${Array.from(next).join(", ") || "none"}]. Cache busted immediately.`);
      await refreshDocs();
      if (typeof opts.onCorpusChanged === "function") {
        opts.onCorpusChanged({ action: "acl", docId, tenant });
      }
    }

    async function deleteDoc(docId, tenant) {
      const res = await fetch(
        `${opts.apiPrefix}/docs/${encodeURIComponent(docId)}?tenant=${encodeURIComponent(tenant)}`,
        { method: "DELETE" }
      );
      if (!res.ok) {
        const body = await res.json().catch(() => ({}));
        setStatus("err", body.detail || "Failed to delete document.");
        return;
      }
      setStatus("ok", `Deleted "${docId}" from ${tenant.toUpperCase()} dense + BM25 indexes.`);
      await refreshDocs();
      if (typeof opts.onCorpusChanged === "function") {
        opts.onCorpusChanged({ action: "delete", docId, tenant });
      }
    }

    // Wire DOM events
    els.tabFile?.addEventListener("click", () => switchTab("file"));
    els.tabPaste?.addEventListener("click", () => switchTab("paste"));

    els.dropzone?.addEventListener("click", () => els.fileInput?.click());
    els.fileInput?.addEventListener("change", (e) => {
      const f = e.target.files && e.target.files[0];
      if (f) setSelectedFile(f);
    });

    els.dropzone?.addEventListener("dragover", (e) => {
      e.preventDefault();
      els.dropzone.classList.add("is-dragover");
    });
    els.dropzone?.addEventListener("dragleave", () => {
      els.dropzone.classList.remove("is-dragover");
    });
    els.dropzone?.addEventListener("drop", (e) => {
      e.preventDefault();
      els.dropzone.classList.remove("is-dragover");
      const f = e.dataTransfer?.files && e.dataTransfer.files[0];
      if (f) setSelectedFile(f);
    });

    root.addEventListener("change", (e) => {
      if (e.target.matches('input[name="hre-upload-tenant"], input[name="hre-upload-group"]')) {
        syncChipStyles();
      }
    });

    els.submitBtn?.addEventListener("click", handleUpload);

    els.liveList?.addEventListener("click", (e) => {
      const aclBtn = e.target.closest("[data-hre-toggle-acl]");
      if (aclBtn) {
        toggleAcl(aclBtn.dataset.hreToggleAcl, aclBtn.dataset.tenant, aclBtn.dataset.group);
        return;
      }
      const delBtn = e.target.closest("[data-hre-delete]");
      if (delBtn) {
        deleteDoc(delBtn.dataset.hreDelete, delBtn.dataset.tenant);
      }
    });

    syncChipStyles();
    refreshDocs();

    return { refreshDocs };
  }

  global.HREUploadPanel = { init: createUploadPanel };
})(window);
