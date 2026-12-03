"use strict";

const SVG = "http://www.w3.org/2000/svg";
const state = { personas: [], docs: [], mode: "hybrid", focus: "staff", ran: false, results: {}, seeded: false, apiUp: false };

const $ = (id) => document.getElementById(id);
const el = (tag, props = {}, ...kids) => {
  const node = Object.assign(document.createElement(tag), props);
  node.append(...kids);
  return node;
};

async function api(path, payload) {
  const res = await fetch(path, payload === undefined ? {} : {
    method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(payload),
  });
  let body = null;
  try { body = await res.json(); } catch { /* non-JSON body */ }
  return { ok: res.ok, status: res.status, body };
}

/* ---------------------------------------------------------------- route map */

const STAGE_LABEL = { rewrite: "Rewrite", dense: "Dense search", bm25: "Keyword search", rrf: "Fusion", rerank: "Rerank" };
const STAGE_NOUN = { rewrite: "queries", dense: "found", bm25: "found", rrf: "fused", rerank: "reordered" };

function plan(mode) {
  const cols = [{ key: "question", kind: "end" }];
  if (mode === "hybrid_rerank_rewrite") cols.push({ key: "rewrite", kind: "stop", lane: "main", line: "main" });
  if (mode === "vector") cols.push({ key: "dense", kind: "stop", lane: "main", line: "dense" });
  else cols.push({ key: "fork", kind: "fork" }, { key: "rrf", kind: "merge", lane: "main", line: "main" });
  if (mode === "hybrid_rerank" || mode === "hybrid_rerank_rewrite") cols.push({ key: "rerank", kind: "stop", lane: "main", line: "main" });
  cols.push({ key: "check", kind: "stop", lane: "main", line: "main" }, { key: "returned", kind: "end" });
  return cols;
}

function svgNode(tag, attrs = {}, text) {
  const n = document.createElementNS(SVG, tag);
  for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, v);
  if (text !== undefined) n.textContent = text;
  return n;
}

function renderMap(mode, trace, returned, animate) {
  const W = 1200, MAIN = 150, TOP = 84, BOTTOM = 216, PAD = 96;
  const cols = plan(mode);
  const step = (W - PAD * 2) / (cols.length - 1);
  const x = (i) => PAD + i * step;
  const lane = { main: MAIN, top: TOP, bottom: BOTTOM };
  const stages = Object.fromEntries((trace?.stages ?? []).map((s) => [s.name, s]));
  const svg = $("map");
  svg.replaceChildren();
  svg.setAttribute("class", `${trace ? "live" : ""} ${animate ? "play" : ""}`);
  const tracks = svgNode("g"), stations = svgNode("g");
  svg.append(tracks, stations);

  let idx = 0;
  const track = (cls, d) => {
    const p = svgNode("path", { class: `track ${cls}`, d, pathLength: 1 });
    p.style.setProperty("--i", String(idx++));
    tracks.append(p);
  };
  const hv = (x1, y1, x2, y2, reach) => {  // flat, then an S-bend inside the last `reach` pixels
    const bx = x2 - reach;
    return `M${x1} ${y1} H${bx} C${bx + reach / 2} ${y1} ${bx + reach / 2} ${y2} ${x2} ${y2}`;
  };
  const fh = (x1, y1, x2, y2, reach) => {  // S-bend inside the first `reach` pixels, then flat
    const bx = x1 + reach;
    return `M${x1} ${y1} C${x1 + reach / 2} ${y1} ${x1 + reach / 2} ${y2} ${bx} ${y2} H${x2}`;
  };

  cols.forEach((c, i) => {
    const px = i ? x(i - 1) : 0, cx = x(i), reach = Math.min(110, step * 0.6);
    if (c.kind === "fork") {
      track("dense", fh(px, MAIN, cx, TOP, reach));
      track("keyword", fh(px, MAIN, cx, BOTTOM, reach));
    } else if (c.kind === "merge") {
      track("dense", hv(px, TOP, cx, MAIN, reach));
      track("keyword", hv(px, BOTTOM, cx, MAIN, reach));
    } else if (i) {
      track(c.line === "dense" ? "dense" : "main", `M${px} ${MAIN} H${cx}`);
    }
  });
  // the run of ink from the last station out to the terminus is drawn by the loop above; stations go on top

  const station = (cx, cy, cls, ring, i, name, lines, pos, status) => {
    const g = svgNode("g", { class: "station" });
    g.style.setProperty("--i", String(i));
    if (cls === "interchange") {
      g.append(svgNode("circle", { class: "ring", cx, cy, r: 17, stroke: "var(--dense)" }),
               svgNode("circle", { class: "ring", cx, cy, r: 9, stroke: "var(--keyword)", "stroke-width": 4 }));
    } else if (cls === "terminus") {
      g.append(svgNode("circle", { cx, cy, r: 13, fill: "var(--ink)" }));
    } else {
      g.append(svgNode("circle", { class: `ring ${status && status !== "ok" ? "fallback" : ""}`, cx, cy, r: 11, stroke: ring }));
    }
    const first = pos.above ? cy - 38 - 17 * (Math.max(lines.length, 2) - 1) : cy + 40;  // two slots keep names level
    const tx = cx + (pos.dx ?? 0), anchor = pos.anchor ?? "middle";
    g.append(svgNode("text", { class: "lbl", x: tx, y: first, "text-anchor": anchor }, name));
    lines.forEach((line, k) => g.append(svgNode("text", { class: "sub", x: tx, y: first + 17 * (k + 1), "text-anchor": anchor }, line)));
    stations.append(g);
  };

  const noun = (key, n) => (key === "rewrite" ? (n === 1 ? "query" : "queries") : STAGE_NOUN[key]);
  const detail = (key) => {
    const s = stages[key];
    if (!trace) return ["waiting"];
    if (!s) return ["not run"];
    const lines = [`${s.count} ${noun(key, s.count)}`, `${Number(s.ms).toFixed(1)} ms`];
    return s.status && s.status !== "ok" ? ["fallback used", ...lines] : lines;
  };

  const ABOVE = { above: true }, BELOW = { above: false };
  cols.forEach((c, i) => {
    const cx = x(i);
    if (c.key === "question") station(cx, MAIN, "terminus", null, i, "Question", [], { ...BELOW, anchor: "end", dx: 16 });
    else if (c.key === "returned") station(cx, MAIN, "terminus", null, i, "Returned", trace ? [`${returned} to this person`] : ["waiting"], { ...BELOW, anchor: "end", dx: 4 });
    else if (c.key === "fork") {
      station(cx, TOP, "stop", "var(--dense)", i, STAGE_LABEL.dense, detail("dense"), ABOVE, stages.dense?.status);
      station(cx, BOTTOM, "stop", "var(--keyword)", i, STAGE_LABEL.bm25, detail("bm25"), BELOW, stages.bm25?.status);
    } else if (c.key === "rrf") station(cx, MAIN, "interchange", null, i, STAGE_LABEL.rrf, detail("rrf"), { ...ABOVE, anchor: "start", dx: 26 }, stages.rrf?.status);
    else if (c.key === "check") station(cx, MAIN, "stop", "var(--ink)", i, "Permission check", trace ? [`${returned} kept`] : ["waiting"], ABOVE);
    else {
      const beforeFork = cols[i + 1]?.kind === "fork";
      station(cx, MAIN, "stop", c.line === "dense" ? "var(--dense)" : "var(--ink)", i, STAGE_LABEL[c.key], detail(c.key),
        beforeFork ? { ...ABOVE, anchor: "end", dx: 10 } : ABOVE, stages[c.key]?.status);
    }
  });
}

/* ------------------------------------------------------------------ columns */

function personaById(id) { return state.personas.find((p) => p.id === id); }

function renderPlatforms() {
  const root = $("platforms");
  root.replaceChildren(...state.personas.map((p) => {
    const r = state.results[p.id] ?? { status: "idle" };
    const body = el("div");
    if (r.status === "loading") body.append(el("div", { className: "busy" }));
    else if (r.status === "error") body.append(el("p", { className: "quiet" }, r.error));
    else if (r.status === "ok" && !r.hits.length) body.append(el("p", { className: "quiet" }, "Nothing came back for this person."));
    else if (r.status === "ok") {
      body.append(el("ul", { className: "hits" }, ...r.hits.map((h) => el("li", { className: "hit" },
        el("header", {}, el("b", {}, h.doc_id), el("span", {}, h.score.toFixed(3))),
        el("p", {}, h.text)))));
    }
    const who = el("button", { type: "button", className: "who" }, el("strong", {}, p.name), el("em", {}, p.summary));
    who.setAttribute("aria-pressed", String(p.id === state.focus));
    who.addEventListener("click", () => focusOn(p.id));
    const section = el("section", { className: `platform${p.id === state.focus ? " focus" : ""}` }, who, body);
    return section;
  }));
}

const COMPANY = { northstar: "Northstar Financial", meridian: "Meridian Retail" };

function chips(groups) {
  return el("span", { className: "groups" },
    ...(groups.length ? groups.map((g) => el("i", {}, g)) : [el("i", { className: "none" }, "no groups")]));
}

function mayRead(person, doc) {
  return person.tenant === doc.tenant && doc.groups.some((g) => person.groups.includes(g));
}

function renderAccess() {
  const focus = personaById(state.focus);
  $("access-people").replaceChildren(...state.personas.map((p) => {
    const b = el("button", { type: "button" },
      el("strong", {}, p.name), el("span", { className: "co" }, COMPANY[p.tenant] ?? p.tenant), chips(p.groups),
      el("em", {}, p.role));
    b.setAttribute("aria-pressed", String(p.id === state.focus));
    b.addEventListener("click", () => focusOn(p.id));
    return el("li", {}, b);
  }));
  $("access-docs").replaceChildren(...state.docs.map((d) => {
    const ok = focus ? mayRead(focus, d) : false;
    const row = el("li", { className: ok ? "open" : "shut" },
      el("b", {}, d.id), el("span", { className: "co" }, COMPANY[d.tenant] ?? d.tenant), chips(d.groups),
      el("span", { className: "lock" }, ok ? "can read" : "locked"));
    return row;
  }));
  $("access-note").textContent = focus ? `Shown for ${focus.name}. Click another person to compare.` : "";
}

function focusOn(id) {
  state.focus = id;
  renderPlatforms();
  renderAccess();
  showRoute(true);
  const p = personaById(id);
  $("answer-who").textContent = p.name;
  window.hreUploadWidget?.refreshDocs?.();
}

function showRoute(animate) {
  const p = personaById(state.focus);
  $("route-who").textContent = p ? p.name : "";
  const r = state.results[state.focus];
  if (r && r.status === "ok") renderMap(state.mode, r.trace, r.hits.length, animate);
  else renderMap(state.mode, null, 0, false);
}

/* -------------------------------------------------------------------- flows */

function setNotice(title, text, action) {
  const box = $("notice");
  if (!title) { box.hidden = true; box.replaceChildren(); return; }
  box.hidden = false;
  box.replaceChildren(el("h3", {}, title), el("p", {}, ...text));
  if (action) box.append(action);
}

async function refreshStatus() {
  const { ok, body } = await api("/dev/status").catch(() => ({ ok: false, body: null }));
  state.apiUp = Boolean(ok && body?.api);
  state.seeded = Boolean(ok && body?.seeded);
  const status = $("status");
  status.className = `status ${state.apiUp ? "up" : "down"}`;
  status.textContent = state.apiUp ? "API connected" : "API not reachable";
  if (!state.apiUp) {
    setNotice("The retrieval API is not running.", ["Start it in another terminal with ", el("code", {}, "make serve"), ", using the same HRE_JWT_SECRET as this console, then reload."]);
  } else if (!state.seeded) {
    const load = el("button", { type: "button", className: "ghost" }, "Load demo documents");
    load.addEventListener("click", seed);
    setNotice("No documents are loaded yet.", ["Adds six short documents to two fictional companies, so you can compare what each person is allowed to see."], load);
  } else setNotice(null);
}

async function seed() {
  const { ok, body } = await api("/dev/seed", {});
  if (!ok) { setNotice("Could not load the demo documents.", [body?.error ?? "The API refused the request."]); return; }
  await refreshStatus();
  runSearch();
}

async function runSearch() {
  const query = $("query").value.trim();
  if (!query || !state.apiUp || !state.seeded) return;
  state.ran = true;
  $("go").disabled = true;
  const mode = state.mode;
  state.results = Object.fromEntries(state.personas.map((p) => [p.id, { status: "loading" }]));
  renderPlatforms();
  renderMap(mode, null, 0, false);
  await Promise.all(state.personas.map(async (p) => {
    try {
      const { ok, body } = await api("/dev/search", { persona: p.id, query, mode, k: 6 });
      state.results[p.id] = ok
        ? { status: "ok", hits: body.results, trace: body.trace }
        : { status: "error", error: body?.error ?? body?.detail ?? "The API could not answer this request." };
    } catch {
      state.results[p.id] = { status: "error", error: "The request did not reach the console server." };
    }
    if (mode !== state.mode) return;
    renderPlatforms();
    if (p.id === state.focus) showRoute(true);
  }));
  $("go").disabled = false;
}

async function runAnswer() {
  const query = $("query").value.trim();
  const out = $("answer-out");
  $("answer-go").disabled = true;
  out.replaceChildren(el("div", { className: "busy" }));
  const { ok, body } = await api("/dev/answer", { persona: state.focus, query }).catch(() => ({ ok: false, body: null }));
  $("answer-go").disabled = false;
  if (!ok) { out.replaceChildren(el("p", { className: "quiet" }, body?.error ?? "No answer came back. Try the search again.")); return; }
  const cites = [...new Set(body.citations.map((c) => c.doc_id))];
  out.replaceChildren(
    el("p", {}, body.answer),
    cites.length ? el("div", { className: "cites" }, ...cites.map((c) => el("span", {}, c))) : el("p", { className: "quiet" }, "No documents were cited."),
  );
}

/* --------------------------------------------------------------------- boot */

function toggleRoute() {
  const body = $("route-body");
  const show = body.hidden;
  body.hidden = !show;
  const button = $("route-toggle");
  button.setAttribute("aria-expanded", String(show));
  button.textContent = show ? "Hide route" : "Show route";
  if (show) showRoute(false);
}

function wire() {
  $("route-toggle").addEventListener("click", toggleRoute);
  $("ask").addEventListener("submit", (e) => { e.preventDefault(); runSearch(); });
  document.querySelectorAll('input[name="mode"]').forEach((r) => r.addEventListener("change", () => {
    state.mode = r.value;
    if (state.ran) runSearch(); else showRoute(false);
  }));
  $("tries").addEventListener("click", (e) => {
    const q = e.target.dataset?.q;
    if (q) { $("query").value = q; runSearch(); }
  });
  $("answer-go").addEventListener("click", runAnswer);
}

function renderBenchmarks(data) {
  const host = $("benchmarks-body");
  if (!host) return;
  const kids = [];
  if (data?.leakage) {
    const l = data.leakage;
    kids.push(
      el("p", { className: "bench-gate" },
        el("b", {}, "Security leakage gate: "),
        `${l.violations} violations across ${l.queries} queries and ${l.tenants} tenants (rate ${Number(l.leakage_rate ?? 0).toFixed(4)}).`),
    );
  }
  const runs = data?.runs ?? [];
  if (runs.length) {
    const fmt = (v, d = 3) => (typeof v === "number" ? v.toFixed(d) : "n/a");
    const head = el("tr", {}, ...["Dataset", "Step", "Mode", "Embedder", "Recall@10", "Recall@50", "nDCG@10", "p95 (ms)", "QPS"].map((h) => el("th", {}, h)));
    const rows = runs.map((r) => el("tr", {},
      el("td", {}, `${r.dataset} (${r.n_docs ?? "?"} docs)${r.smoke ? " [smoke]" : ""}`),
      el("td", {}, String(r.step ?? "").toUpperCase()),
      el("td", {}, r.mode ?? ""),
      el("td", {}, r.embedder ?? ""),
      el("td", {}, fmt(r.recall_at_10)),
      el("td", {}, fmt(r.recall_at_50)),
      el("td", {}, fmt(r.ndcg_at_10)),
      el("td", {}, fmt(r.p95_latency_ms, 1)),
      el("td", {}, fmt(r.throughput_qps, 1)),
    ));
    kids.push(el("div", { className: "bench-scroll" }, el("table", { className: "bench-table" }, el("thead", {}, head), el("tbody", {}, ...rows))));
  } else {
    kids.push(el("p", { className: "quiet" }, "No ablation runs recorded in results/ yet. Run python -m eval.run_ablation --all to generate."));
  }
  host.replaceChildren(...kids);
}

async function boot() {
  wire();
  const [{ body: personas }, { body: docs }, { body: benchmarks }] = await Promise.all([
    api("/dev/personas").catch(() => ({ body: [] })),
    api("/dev/documents").catch(() => ({ body: [] })),
    api("/dev/benchmarks").catch(() => ({ body: null })),
  ]);
  state.personas = personas ?? [];
  state.docs = docs ?? [];
  renderPlatforms();
  renderAccess();
  renderBenchmarks(benchmarks);
  showRoute(false);
  await refreshStatus();
  $("answer-go").disabled = false;
  if (typeof window.initHreUploadWidget === "function") {
    window.initHreUploadWidget({
      getActivePersona: () => state.focus,
      onCorpusChanged: () => { if (state.ran) runSearch(); },
    });
  }
  if (state.apiUp && state.seeded) runSearch();
}

boot();
