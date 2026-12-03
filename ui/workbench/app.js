"use strict";

const IDEAS = [
  "What is the refund window?",
  "How long does shipping take?",
  "When does my laptop arrive?",
  "Will the refund window change?",
];
const STAGE_NAME = new Map(Object.entries({ rewrite: "Query rewrite", dense: "Vector search", bm25: "Keyword search", rrf: "Rank fusion", rerank: "Rerank", generate: "Answer" }));
const NOTE_TEXT = new Map(Object.entries({
  cache_hit: "Served from the cache for this person.",
  no_results: "No readable documents matched this question.",
  "acl recheck adjusted results": "A final access check removed results this person can no longer read.",
}));

const state = { personas: [], persona: null, apiUp: false, seeded: false, benchmarks: null, chats: {}, active: {}, selected: null, tab: "sources", busy: false };
const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => append(Object.assign(document.createElement(tag), props), kids);
function append(node, kids) { node.append(...kids.filter((k) => k !== null && k !== undefined && k !== false)); return node; }

async function api(path, payload) {
  const res = await fetch(path, payload === undefined ? {} : { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload) });
  let body = null;
  try { body = await res.json(); } catch { /* not JSON */ }
  return { ok: res.ok, status: res.status, body };
}

/* ------------------------------------------------------------------- chats */

const chatsOf = (pid) => (state.chats[pid] ??= []);
const activeChat = () => chatsOf(state.persona.id).find((c) => c.id === state.active[state.persona.id]);
function newChat() {
  const id = `chat-${Date.now().toString(36)}${Math.random().toString(36).slice(2, 6)}`;
  chatsOf(state.persona.id).unshift({ id, title: "New chat", turns: [] });
  state.active[state.persona.id] = id;
  state.selected = null;
  renderAll();
  $("ask").focus();
}
const selectedTurn = () => {
  const chat = activeChat();
  if (!chat) return null;
  return chat.turns.find((t) => t.id === state.selected) ?? chat.turns[chat.turns.length - 1] ?? null;
};

/* ---------------------------------------------------------------- rendering */

function renderSide() {
  const p = state.persona;
  $("who").replaceChildren(
    el("strong", {}, p.name),
    el("span", {}, `${p.tenant === "meridian" ? "Meridian Retail" : "Northstar Financial"} workspace`),
    el("ul", { className: "groups" },
      ...(p.groups.length ? p.groups.map((g) => el("li", {}, g)) : [el("li", { className: "none" }, "no groups")])),
  );
  const list = chatsOf(p.id);
  $("history").replaceChildren(...(list.length ? list.map((c) => {
    const b = el("button", { type: "button" }, c.title);
    b.setAttribute("aria-current", String(c.id === state.active[p.id]));
    b.addEventListener("click", () => { state.active[p.id] = c.id; state.selected = null; renderAll(); });
    return el("li", {}, b);
  }) : [el("li", { className: "empty" }, "No chats yet")]));
}

function banner() {
  if (!state.apiUp) {
    return el("div", { className: "banner" }, el("h2", {}, "The retrieval API is not running."),
      el("p", {}, "Start it in another terminal with ", el("code", {}, "make serve"), ", using the same HRE_JWT_SECRET as this workbench, then reload."));
  }
  if (!state.seeded) {
    const b = el("button", { type: "button", className: "primary" }, "Load demo documents");
    b.addEventListener("click", seed);
    return el("div", { className: "banner" }, el("h2", {}, "No documents are loaded yet."),
      el("p", {}, state.seedError ? state.seedError : "Loads six documents across Northstar Financial and Meridian Retail so you can test group ACLs, tenant isolation, citations, and follow-up memory. Check the Benchmarks tab for measured backend SciFact and leakage results."), b);
  }
  return null;
}

function renderThread() {
  const chat = activeChat();
  $("chat-title").textContent = chat && chat.turns.length ? chat.title : "New chat";
  const column = el("div", { className: "column" });
  const note = banner();
  if (!chat || !chat.turns.length) {
    const ideas = el("ul", { className: "ideas" }, ...IDEAS.map((q) => {
      const b = el("button", { type: "button" }, q);
      b.addEventListener("click", () => ask(q));
      return el("li", {}, b);
    }));
    column.append(el("section", { className: "welcome" },
      el("h2", {}, "Ask the documents"),
      el("p", {}, `Answers are written only from documents ${state.persona.name} is allowed to read, and each one lists the passages it came from.`),
      ideas));
    if (note) column.prepend(note);
  } else {
    chat.turns.forEach((t) => column.append(renderTurn(t)));
    if (note) column.append(note);
  }
  $("thread").replaceChildren(column);
  const t = $("thread");
  t.scrollTop = t.scrollHeight;
}

function renderTurn(t) {
  const body = [];
  if (t.status === "loading") body.push(el("p", { className: "answer muted" }, "Searching the documents"), el("div", { className: "pending" }));
  else if (t.status === "error") body.push(el("p", { className: "problem" }, t.error));
  else {
    body.push(el("p", { className: "answer" }, t.answer));
    if (t.sources.length) {
      body.push(el("div", { className: "cites" }, ...t.sources.map((s) => {
        const chip = el("button", { type: "button", className: "chip" }, el("b", {}, String(s.n)), s.doc_id);
        chip.addEventListener("click", (e) => { e.stopPropagation(); pick(t.id, "sources", s.n); });
        return chip;
      })));
    } else body.push(el("p", { className: "nocite" }, "No documents were cited."));
  }
  const node = el("article", { className: `turn${selectedTurn()?.id === t.id ? " selected" : ""}` }, el("h3", {}, t.q), ...body);
  node.addEventListener("click", () => pick(t.id, state.tab));
  return node;
}

function pick(turnId, tab, flashN) {
  state.selected = turnId;
  state.tab = tab;
  renderThread();
  renderInspector(true);
  if (flashN) {
    const target = [...document.querySelectorAll("[data-source]")].find((n) => n.dataset.source === String(flashN));
    if (target) { target.scrollIntoView({ block: "nearest" }); target.classList.add("flash"); }
  }
}

function renderInspector(animate = false) {
  const sources = state.tab === "sources";
  const trace = state.tab === "trace";
  const benchmarks = state.tab === "benchmarks";
  $("tab-sources").setAttribute("aria-selected", String(sources));
  $("tab-trace").setAttribute("aria-selected", String(trace));
  $("tab-benchmarks").setAttribute("aria-selected", String(benchmarks));
  $("panel-sources").hidden = !sources;
  $("panel-trace").hidden = !trace;
  $("panel-benchmarks").hidden = !benchmarks;
  renderBenchmarks();
  const t = selectedTurn();
  const empty = (text) => [el("p", { className: "empty" }, text)];
  if (!t || t.status !== "ok") {
    const text = !t ? "Ask a question to see where the answer came from." : t.status === "loading" ? "Collecting sources." : "No sources for this question.";
    $("panel-sources").replaceChildren(...empty(text));
    $("panel-trace").replaceChildren(...empty(!t ? "Ask a question to see what the pipeline did." : t.status === "loading" ? "Waiting for the pipeline." : "No trace for this question."));
    return;
  }
  renderSources(t);
  renderTrace(t, animate);
}

function renderBenchmarks() {
  const data = state.benchmarks;
  if (!data) {
    $("panel-benchmarks").replaceChildren(el("p", { className: "empty" }, "Loading backend benchmark results…"));
    return;
  }
  const out = [el("h2", {}, "Measured backend outcomes")];
  if (data.leakage) {
    const l = data.leakage;
    out.push(el("p", { className: "bench-gate" },
      el("b", {}, "Leakage gate: "),
      `${l.violations} violations across ${l.queries} queries and ${l.tenants} tenants (${Number(l.leakage_rate ?? 0).toFixed(4)} rate).`));
  }
  const runs = data.runs ?? [];
  if (runs.length) {
    const fmt = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : "n/a");
    for (const r of runs) {
      out.push(el("section", { className: "source" },
        el("header", {}, el("b", {}, String(r.step ?? "").toUpperCase()), el("span", { className: "id" }, `${r.dataset} · ${r.mode}${r.smoke ? " · smoke" : ""}`), el("span", { className: "score" }, `nDCG@10 ${fmt(r.ndcg_at_10)}`)),
        el("p", {}, `Recall@10 ${fmt(r.recall_at_10)} · Recall@50 ${fmt(r.recall_at_50)} · p95 ${fmt(r.p95_latency_ms, 1)} ms · ${fmt(r.throughput_qps, 1)} QPS (${r.embedder ?? ""})`)));
    }
  } else {
    out.push(el("p", { className: "empty" }, "No ablation runs in results/ yet. Run python -m eval.run_ablation --all."));
  }
  $("panel-benchmarks").replaceChildren(...out);
}

function sourceItem(s, extra) {
  const head = el("header", {},
    extra ? null : el("b", {}, String(s.n)),
    el("span", { className: "id" }, s.doc_id),
    s.score === undefined ? null : el("span", { className: "score" }, s.score.toFixed(3)));
  const item = el("section", { className: `source${extra ? " extra" : ""}` }, head,
    el("p", {}, s.text ?? "Passage text is not available for this source."));
  if (!extra) item.dataset.source = String(s.n);
  return item;
}

function renderSources(t) {
  const out = [];
  if (t.sources.length) out.push(el("h2", {}, "Used in the answer"), ...t.sources.map((s) => sourceItem(s, false)));
  else out.push(el("p", { className: "empty" }, "The answer cites no documents."));
  if (t.others.length) out.push(el("h2", {}, "Also retrieved"), ...t.others.map((s) => sourceItem(s, true)));
  $("panel-sources").replaceChildren(...out);
}

function renderTrace(t, animate) {
  const stages = t.trace?.stages ?? [];
  const max = Math.max(1, ...stages.map((s) => Number(s.ms)));
  const rows = stages.map((s, i) => {
    const bad = s.status && s.status !== "ok";
    const bar = el("span", { className: `bar${bad ? " warn" : ""}` });
    bar.style.width = `${Math.max(1, (Number(s.ms) / max) * 100)}%`;
    bar.style.setProperty("--i", String(i));
    return el("tr", {},
      el("td", { className: "name" }, STAGE_NAME.get(s.name) ?? s.name, bad ? el("span", { className: "flag" }, "fallback") : null),
      el("td", { className: "items" }, String(s.count)),
      el("td", {}, bar),
      el("td", { className: "time" }, `${Number(s.ms).toFixed(1)} ms`));
  });
  const table = el("table", { className: `wf${animate ? " play" : ""}` },
    el("thead", {}, el("tr", {}, el("th", {}, "Stage"), el("th", {}, "Items"), el("th", {}, "Duration"), el("th", {}))),
    el("tbody", {}, ...rows));
  const notes = (t.trace?.notes ?? []).map((n) => el("li", {}, NOTE_TEXT.get(n) ?? n));
  $("panel-trace").replaceChildren(...[
    el("h2", {}, "What the pipeline did"),
    table,
    notes.length ? el("ul", { className: "notes" }, ...notes) : null,
    el("p", { className: "fine-print" }, "Times are measured per stage; the two searches run in parallel, so they do not add up to the total."),
  ].filter(Boolean));
}

function renderAll() { renderSide(); renderThread(); renderInspector(); }

/* -------------------------------------------------------------------- flows */

async function ask(question) {
  const q = (question ?? $("ask").value).trim();
  if (!q || state.busy || !state.apiUp || !state.seeded) return;
  if (!activeChat()) newChat();
  const chat = activeChat();
  const turn = { id: `t${Date.now()}${chat.turns.length}`, q, status: "loading" };
  if (!chat.turns.length) chat.title = q.length > 44 ? `${q.slice(0, 43)}…` : q;
  chat.turns.push(turn);
  state.selected = turn.id;
  state.busy = true;
  $("ask").value = "";
  fitInput();
  $("send").disabled = true;
  renderAll();
  const pid = state.persona.id;
  try {
    const [answer, found] = await Promise.all([
      api("/dev/answer", { persona: pid, query: q, session_id: chat.id }),
      api("/dev/search", { persona: pid, query: q, mode: "hybrid_rerank_rewrite", k: 6 }),
    ]);
    if (!answer.ok) {
      const why = answer.body?.error;
      throw new Error(typeof why === "string" ? why : "The API could not answer this question.");
    }
    const hits = found.ok ? found.body.results : [];
    const byChunk = new Map(hits.map((h) => [h.chunk_id, h]));
    const cited = [];
    for (const c of answer.body.citations) if (!cited.some((x) => x.chunk_id === c.chunk_id)) cited.push(c);
    turn.sources = cited.map((c, i) => ({ ...c, ...(byChunk.get(c.chunk_id) ?? {}), n: i + 1 }));
    turn.others = hits.filter((h) => !cited.some((c) => c.chunk_id === h.chunk_id));
    turn.answer = answer.body.answer;
    turn.trace = answer.body.trace;
    turn.status = "ok";
  } catch (err) {
    turn.status = "error";
    turn.error = err instanceof TypeError ? "The request did not reach the workbench server." : err.message;
  }
  state.busy = false;
  $("send").disabled = !$("ask").value.trim();
  if (state.persona.id === pid) { renderAll(); renderInspector(true); }
}

async function seed() {
  const { ok, body } = await api("/dev/seed", {});
  if (!ok) { state.seedError = body?.error; }
  await refreshStatus();
}

async function refreshStatus() {
  const { ok, body } = await api("/dev/status").catch(() => ({ ok: false, body: null }));
  state.apiUp = Boolean(ok && body?.api);
  state.seeded = Boolean(ok && body?.seeded);
  const s = $("status");
  s.className = `status ${state.apiUp ? "up" : "down"}`;
  s.textContent = state.apiUp ? "API connected" : "API not reachable";
  if (state.persona) renderAll();
}

function fitInput() {
  const t = $("ask");
  t.style.height = "auto";
  t.style.height = `${Math.min(t.scrollHeight, 140)}px`;
}

function wire() {
  $("composer").addEventListener("submit", (e) => { e.preventDefault(); ask(); });
  const ta = $("ask");
  ta.addEventListener("input", () => { fitInput(); $("send").disabled = state.busy || !ta.value.trim(); });
  ta.addEventListener("keydown", (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); ask(); } });
  $("new-chat").addEventListener("click", newChat);
  $("new-chat-2").addEventListener("click", newChat);
  $("tab-sources").addEventListener("click", () => { state.tab = "sources"; renderInspector(); });
  $("tab-trace").addEventListener("click", () => { state.tab = "trace"; renderInspector(true); });
  $("tab-benchmarks").addEventListener("click", () => { state.tab = "benchmarks"; renderInspector(); });
  $("persona").addEventListener("change", (e) => {
    state.persona = state.personas.find((p) => p.id === e.target.value);
    state.selected = null;
    ta.value = "";
    fitInput();
    $("send").disabled = true;
    if (!activeChat()) state.active[state.persona.id] = chatsOf(state.persona.id)[0]?.id;
    renderAll();
  });
}

async function boot() {
  wire();
  $("send").disabled = true;
  const [{ body }, { body: benchmarks }] = await Promise.all([
    api("/dev/personas").catch(() => ({ body: [] })),
    api("/dev/benchmarks").catch(() => ({ body: null })),
  ]);
  state.personas = body ?? [];
  state.benchmarks = benchmarks;
  if (!state.personas.length) { $("status").textContent = "Could not load people from the console server."; return; }
  state.persona = state.personas[0];
  $("persona").replaceChildren(...state.personas.map((p) => el("option", { value: p.id }, `${p.name}, ${p.summary.split(",")[0]}`)));
  await refreshStatus();
}

boot();
