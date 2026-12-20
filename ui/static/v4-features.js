/**
 * Hybrid Retrieval Engine — Live Web Search, SSE Streaming & OIDC UI Enhancer
 */
(function (global) {
  "use strict";

  function _dispatchFrame(frame, handlers) {
    let currentEvent = "message";
    const dataLines = [];
    for (const line of frame.split(/\r?\n/)) {
      if (line.startsWith("event:")) currentEvent = line.slice(6).trim();
      else if (line.startsWith("data:")) dataLines.push(line.slice(5).trimStart());
    }
    if (!dataLines.length) return;
    let parsed;
    try {
      parsed = JSON.parse(dataLines.join("\n"));
    } catch {
      return;
    }
    if (currentEvent === "citations" && handlers.onCitations) handlers.onCitations(parsed.citations || []);
    else if (currentEvent === "token" && handlers.onDelta) handlers.onDelta(parsed.delta || "");
    else if (currentEvent === "meta" && handlers.onMeta) handlers.onMeta(parsed);
    else if (currentEvent === "done" && handlers.onDone) handlers.onDone(parsed);
    else if (currentEvent === "error" && handlers.onError) {
      handlers.onError(new Error(parsed.detail || parsed.reason || "Stream error"));
    }
  }

  async function streamSSEAnswer({ url, payload, token, signal, onCitations, onDelta, onMeta, onDone, onError }) {
    const headers = { "Content-Type": "application/json", Accept: "text/event-stream" };
    if (token) headers.Authorization = `Bearer ${token}`;

    const resp = await fetch(url, {
      method: "POST",
      headers,
      body: JSON.stringify(payload),
      signal,
    });

    if (!resp.ok || !resp.body) {
      const detail = await resp.text().catch(() => `HTTP ${resp.status}`);
      if (onError) onError(new Error(detail));
      return;
    }

    const handlers = { onCitations, onDelta, onMeta, onDone, onError };
    const reader = resp.body.getReader();
    const decoder = new TextDecoder("utf-8");
    let buffer = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });

      const frames = buffer.split(/\r?\n\r?\n/);
      buffer = frames.pop() || "";

      for (const frame of frames) {
        _dispatchFrame(frame, handlers);
      }
    }
    buffer += decoder.decode();
    if (buffer.trim()) {
      _dispatchFrame(buffer, handlers);
    }
  }

  async function initAuthBar(containerSelector) {
    const el = document.querySelector(containerSelector);
    if (!el) return;
    try {
      const cfg = await fetch("/auth/config").then((r) => r.json());
      if (!cfg.oidc_enabled) return;

      const meResp = await fetch("/auth/me");
      el.replaceChildren();
      if (meResp.ok) {
        const user = await meResp.json();
        const span = document.createElement("span");
        span.textContent = `${String(user.user_id || "")} (${String(user.tenant_id || "")})`;
        const btn = document.createElement("button");
        btn.type = "button";
        btn.className = "mini-dark-btn";
        btn.id = "hre-logout-btn";
        btn.textContent = "Sign out";
        btn.addEventListener("click", async () => {
          await fetch("/auth/logout", { method: "POST" });
          await initAuthBar(containerSelector);
        });
        el.append(span, btn);
      } else {
        const link = document.createElement("a");
        link.href = "/auth/login";
        link.className = "mini-dark-btn";
        link.style.textDecoration = "none";
        link.textContent = "Sign in (OIDC)";
        el.appendChild(link);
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
