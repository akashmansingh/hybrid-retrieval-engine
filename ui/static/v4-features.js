/**
 * Hybrid Retrieval Engine — Live Web Search, SSE Streaming & OIDC UI Enhancer
 */
(function (global) {
  "use strict";

  async function streamSSEAnswer({ url, payload, token, onCitations, onDelta, onDone, onError }) {
    const headers = { "Content-Type": "application/json", Accept: "text/event-stream" };
    if (token) headers.Authorization = `Bearer ${token}`;

    const resp = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
    });

    if (!resp.ok || !resp.body) {
      const detail = await resp.text().catch(() => `HTTP ${resp.status}`);
      if (onError) onError(new Error(detail));
      return;
    }

    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split("\n\n");
      buffer = frames.pop() || "";

      for (const frame of frames) {
        let currentEvent = "message";
        let dataLine = "";
        for (const line of frame.split("\n")) {
          if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
          else if (line.startsWith("data:")) dataLine += line.slice(5).trim();
        }
        if (!dataLine) continue;
        let parsed;
        try {
          parsed = JSON.parse(dataLine);
        } catch {
          continue;
        }
        if (currentEvent === "citations" && onCitations) onCitations(parsed.citations || []);
        else if (currentEvent === "token" && onDelta) onDelta(parsed.delta || "");
        else if (currentEvent === "done" && onDone) onDone(parsed);
        else if (currentEvent === "error" && onError) onError(new Error(parsed.detail || "Stream error"));
      }
    }
  }

  async function initAuthBar(containerSelector) {
    const el = document.querySelector(containerSelector);
    if (!el) return;
    try {
      const cfg = await fetch("/auth/config").then((r) => r.json());
      if (!cfg.oidc_enabled) return;

      const meResp = await fetch("/auth/me");
      if (meResp.ok) {
        const user = await meResp.json();
        el.innerHTML = `
          <span>${user.user_id} (${user.tenant_id})</span>
          <button type="button" class="mini-dark-btn" id="hre-logout-btn">Sign out</button>
        `;
        el.querySelector("#hre-logout-btn")?.addEventListener("click", async () => {
          await fetch("/auth/logout", { method: "POST" });
          window.location.reload();
        });
      } else {
        el.innerHTML = `<a href="/auth/login" class="mini-dark-btn" style="text-decoration:none;">Sign in (OIDC)</a>`;
      }
    } catch {
      // Optional when auth router is not mounted
    }
  }

  function wireWebToggle(checkboxSelector, labelSelector, onToggle) {
    const cb = document.querySelector(checkboxSelector);
    const lbl = document.querySelector(labelSelector);
    if (!cb) return () => false;
    const sync = () => {
      if (lbl) lbl.classList.toggle("is-on", cb.checked);
      if (onToggle) onToggle(cb.checked);
    };
    cb.addEventListener("change", sync);
    sync();
    return () => Boolean(cb.checked);
  }

  global.HREV4 = {
    streamSSEAnswer,
    initAuthBar,
    wireWebToggle,
  };
})(window);
