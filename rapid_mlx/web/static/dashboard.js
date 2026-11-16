/* SPDX-License-Identifier: Apache-2.0 */
/*
 * Rapid-MLX read-only dashboard client.
 *
 * Polls the server's own /v1 endpoints over the same origin (no proxy) and
 * renders a macOS-native, informative view: an always-visible health strip,
 * labelled sections with honest captions, sortable tables, and labelled
 * charts with a fixed zero baseline. Everything is read-only — no model is
 * ever loaded, unloaded, or reconfigured from this page.
 */

"use strict";

/* ------------------------------------------------------------------ *
 * small utilities
 * ------------------------------------------------------------------ */

const el = (id) => document.getElementById(id);

function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]
  ));
}

function num(v) {
  if (v === null || v === undefined || v === "" || typeof v === "boolean") return null;
  const n = Number(v);
  return Number.isNaN(n) ? null : n;
}

function fmtInt(v) {
  const n = num(v);
  return n === null ? "—" : Math.round(n).toLocaleString("en-US");
}
function fmt1(v) {
  const n = num(v);
  return n === null ? "—" : n.toFixed(1);
}
function fmtShort(v) {
  const n = num(v);
  if (n === null) return "—";
  if (n < 1000) return String(Math.round(n));
  if (n < 1e6) return (n / 1e3).toFixed(1) + "k";
  if (n < 1e9) return (n / 1e6).toFixed(1) + "M";
  return (n / 1e9).toFixed(1) + "B";
}
function fmtGiB(gb) {
  const n = num(gb);
  return n === null ? "—" : n.toFixed(2) + " GiB";
}
function fmtBytesGiB(bytes) {
  const n = num(bytes);
  return n === null ? "—" : (n / 2 ** 30).toFixed(2) + " GiB";
}
function fmtPct(rate) {
  const n = num(rate);
  return n === null ? "—" : (n * 100).toFixed(1) + "%";
}
function fmtMicro(sec) {
  const n = num(sec);
  if (n === null) return "—";
  if (n < 1e-6) return "<1 µs";
  return (n * 1e6).toFixed(1) + " µs";
}
function fmtDur(sec) {
  const n = num(sec);
  if (n === null) return "—";
  const s = Math.round(n);
  if (s < 60) return s + "s";
  const m = Math.floor(s / 60);
  if (m < 60) return m + "m " + String(s % 60).padStart(2, "0") + "s";
  const h = Math.floor(m / 60);
  if (h < 24) return h + "h " + (m % 60) + "m";
  return Math.floor(h / 24) + "d " + (h % 24) + "h";
}
function fmtClock(ms) {
  const d = new Date(ms);
  const p = (x) => String(x).padStart(2, "0");
  return p(d.getHours()) + ":" + p(d.getMinutes()) + ":" + p(d.getSeconds());
}

function cssVar(name) {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/* ------------------------------------------------------------------ *
 * markup helpers
 * ------------------------------------------------------------------ */

function row(label, valueHtml, tip) {
  const t = tip ? ` title="${esc(tip)}"` : "";
  return `<div class="lrow"><span class="lrow-label"${t}>${esc(label)}</span>` +
    `<span class="lrow-value">${valueHtml}</span></div>`;
}
function rows(html) {
  return `<div class="ssection-rows">${html}</div>`;
}
function section(title, bodyHtml, caption) {
  return `<section class="ssection"><h2 class="ssection-title">${esc(title)}</h2>${bodyHtml}` +
    (caption ? `<p class="ssection-caption">${esc(caption)}</p>` : "") + `</section>`;
}
function empty() {
  return `<div class="empty">No data yet — the server may still be loading.</div>`;
}
function bar(fraction, cls, label) {
  const pct = Math.max(0, Math.min(1, fraction)) * 100;
  return `<div style="padding:0 16px 14px"><div class="bar" title="${esc(label)}">` +
    `<span class="${cls || ""}" style="width:${pct.toFixed(1)}%"></span></div></div>`;
}

const PILL_CLASS = {
  generating: "working", prefill: "working", decoding: "working", running: "working",
  loading: "working", downloading: "working", working: "working", vendoring: "working",
  resident: "ready", ready: "ready", loaded: "ready", finished: "ready", success: "ready",
  error: "error", failed: "error",
  idle: "idle", waiting: "idle", evicting: "idle", unloading: "idle", unloaded: "idle",
  not_loaded: "idle", queued: "idle", paused: "idle", none: "idle",
};
function pill(state) {
  const s = String(state ?? "").toLowerCase();
  const cls = PILL_CLASS[s] || "idle";
  return `<span class="pill ${cls}">${esc(state ?? "—")}</span>`;
}
function badge(text, hot) {
  return `<span class="badge${hot ? " hot" : ""}">${esc(text)}</span>`;
}
function badges(list) {
  return list.length ? `<span class="badges">${list.join("")}</span>` : "";
}

/* ------------------------------------------------------------------ *
 * data accessors (defensive across the three prefix-cache backends)
 * ------------------------------------------------------------------ */

function cacheHits(s) { return num(s?.cache?.hits ?? s?.cache?.cache_hits); }
function cacheMisses(s) { return num(s?.cache?.misses ?? s?.cache?.cache_misses); }
function cacheEvictions(s) { return num(s?.cache?.evictions); }
function cacheHitRate(s) {
  const c = s?.cache;
  if (!c) return null;
  if (c.hit_rate != null) return num(c.hit_rate);
  const hits = cacheHits(s), misses = cacheMisses(s);
  if (hits !== null && misses !== null && hits + misses > 0) return hits / (hits + misses);
  return null;
}
function cacheTokensSaved(s) { return num(s?.cache?.tokens_saved); }
function cacheMemCurrent(s) { return num(s?.cache?.current_memory_mb); }
function cacheMemMax(s) { return num(s?.cache?.max_memory_mb); }
function cacheEntries(s) { return num(s?.cache?.entry_count); }
function cacheLoadSkipped(s) { return num(s?.cache?.load_skipped); }
function cacheSaveDriftDrops(s) { return num(s?.cache?.save_drift_drops); }
function cacheNonTrimmableSkips(s) { return num(s?.cache?.non_trimmable_skips); }
function cacheNonTrimmableEntries(s) { return num(s?.cache?.non_trimmable_entries); }

/* ------------------------------------------------------------------ *
 * history (in-browser ring buffer, persisted to localStorage)
 * ------------------------------------------------------------------ */

const MAX_SAMPLES = 3600; // ~1 hour at 1s
const LS_KEY = "rmlx_hist_v1";
const LS_API_KEY = "rmlx_api_key";
let hist = [];
let lastSave = 0;

function loadHistory() {
  try {
    const raw = localStorage.getItem(LS_KEY);
    if (raw) hist = JSON.parse(raw) || [];
  } catch (_) { hist = []; }
}
function saveHistory() {
  try { localStorage.setItem(LS_KEY, JSON.stringify(hist)); } catch (_) {}
}
function maybeSave() {
  const now = Date.now();
  if (now - lastSave > 10000) { lastSave = now; saveHistory(); }
}
function pushSample(s) {
  hist.push({
    t: Date.now(),
    gen_tps: num(s.generation_tps),
    prompt_tps: num(s.prompt_tps),
    prompt_tokens: num(s.total_prompt_tokens),
    completion_tokens: num(s.total_completion_tokens),
    metal_gb: num(s.metal?.active_memory_gb),
    running: num(s.num_running),
    waiting: num(s.num_waiting),
  });
  if (hist.length > MAX_SAMPLES) hist = hist.slice(hist.length - MAX_SAMPLES);
}

/* ------------------------------------------------------------------ *
 * charts
 * ------------------------------------------------------------------ */

const CHART_CFG = [
  { id: "chart-tps", title: "Throughput", unit: " tok/s",
    fmt: (v) => (num(v) === null ? "—" : num(v).toFixed(1)),
    axisFmt: (v) => num(v).toFixed(0),
    series: [
      { label: "generation", key: "gen_tps", color: "a", dashed: false },
      { label: "prompt", key: "prompt_tps", color: "b", dashed: true },
    ] },
  { id: "chart-tokens", title: "Cumulative tokens", unit: "",
    fmt: fmtShort, axisFmt: fmtShort,
    series: [
      { label: "prompt", key: "prompt_tokens", color: "a", dashed: false },
      { label: "completion", key: "completion_tokens", color: "b", dashed: true },
    ] },
  { id: "chart-metal", title: "Metal active", unit: " GiB",
    fmt: fmtGiB, axisFmt: (v) => num(v).toFixed(0) + "G",
    series: [
      { label: "active", key: "metal_gb", color: "a", dashed: false },
    ] },
  { id: "chart-queue", title: "Queue depth", unit: "",
    fmt: fmtInt, axisFmt: fmtInt,
    series: [
      { label: "running", key: "running", color: "a", dashed: false },
      { label: "waiting", key: "waiting", color: "b", dashed: true },
    ] },
];

const chartState = {};

function chartSkeleton(cfg) {
  const legend = cfg.series.map((se) =>
    `<span class="key"><span class="swatch${se.dashed ? " dashed" : ""}" ` +
    `style="border-top-color:var(--series-${se.color})"></span>${esc(se.label)}</span>`
  ).join("");
  return `<div class="chart">` +
    `<div class="chart-top"><span class="chart-title">${esc(cfg.title)}</span>` +
    `<span class="chart-max"></span></div>` +
    `<div class="chart-body"><canvas id="${cfg.id}"></canvas><div class="chart-tip"></div></div>` +
    `<div class="chart-axis"><span>—</span><span>Now</span></div>` +
    `<div class="chart-legend">${legend}</div>` +
    `</div>`;
}

function niceCeil(max) {
  if (max <= 0) return 1;
  const exp = Math.pow(10, Math.floor(Math.log10(max)));
  const f = max / exp;
  return (f <= 1 ? 1 : f <= 2 ? 2 : f <= 5 ? 5 : 10) * exp;
}

function drawChart(cfg) {
  const canvas = el(cfg.id);
  if (!canvas) return;
  const chart = canvas.closest(".chart");
  const tip = chart.querySelector(".chart-tip");
  const maxEl = chart.querySelector(".chart-max");
  const axisEl = chart.querySelector(".chart-axis span:first-child");

  const w = canvas.clientWidth, h = canvas.clientHeight;
  if (!w || !h) return;

  const dpr = window.devicePixelRatio || 1;
  canvas.width = Math.round(w * dpr);
  canvas.height = Math.round(h * dpr);
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);

  const n = hist.length;
  if (n < 2) {
    ctx.fillStyle = cssVar("--text-tertiary");
    ctx.font = "11px " + cssVar("--font-sans");
    ctx.textAlign = "center";
    ctx.fillText("collecting data…", w / 2, h / 2);
    maxEl.textContent = "—";
    axisEl.textContent = "—";
    chartState[cfg.id] = null;
    return;
  }

  const series = cfg.series.map((se) => ({
    label: se.label, color: se.color, dashed: se.dashed,
    values: hist.map((s) => num(s[se.key])),
  }));

  let max = 0;
  series.forEach((se) => se.values.forEach((v) => { if (v !== null && v > max) max = v; }));
  const ceiling = niceCeil(max);

  const plot = { left: 42, right: 8, top: 6, bottom: 4 };
  const pw = w - plot.left - plot.right;
  const ph = h - plot.top - plot.bottom;
  const x = (i) => plot.left + (i / (n - 1)) * pw;
  const y = (v) => plot.top + ph - ((v === null ? 0 : v) / ceiling) * ph;

  // grid + y-axis labels (0 baseline)
  ctx.font = "10px " + cssVar("--font-mono");
  ctx.textAlign = "left";
  for (let g = 0; g <= 4; g++) {
    const frac = g / 4;
    const gy = plot.top + ph - frac * ph;
    ctx.strokeStyle = cssVar("--hairline");
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(plot.left, gy);
    ctx.lineTo(w - plot.right, gy);
    ctx.stroke();
    ctx.fillStyle = cssVar("--text-tertiary");
    ctx.fillText(cfg.axisFmt(ceiling * frac), 2, gy + 3);
  }

  // series (solid vs dashed, distinct from colour)
  series.forEach((se) => {
    ctx.strokeStyle = cssVar("--series-" + se.color);
    ctx.lineWidth = 1.5;
    ctx.setLineDash(se.dashed ? [4, 3] : []);
    ctx.beginPath();
    let started = false;
    for (let i = 0; i < n; i++) {
      const v = se.values[i];
      if (v === null) { started = false; continue; }
      if (!started) { ctx.moveTo(x(i), y(v)); started = true; }
      else ctx.lineTo(x(i), y(v));
    }
    ctx.stroke();
  });
  ctx.setLineDash([]);

  maxEl.textContent = cfg.fmt(ceiling) + cfg.unit;
  axisEl.textContent = fmtClock(hist[0].t);

  chartState[cfg.id] = { plot, n, ceiling, fmt: cfg.fmt, series };

  canvas.onmousemove = (ev) => hoverChart(cfg.id, ev);
  canvas.onmouseleave = () => { tip.style.display = "none"; };
}

function hoverChart(id, ev) {
  const st = chartState[id];
  const tip = el(id).closest(".chart").querySelector(".chart-tip");
  if (!st) { tip.style.display = "none"; return; }
  const rect = ev.target.getBoundingClientRect();
  const cx = ev.clientX - rect.left;
  const pw = rect.width - st.plot.left - st.plot.right;
  const idx = Math.max(0, Math.min(st.n - 1, Math.round(((cx - st.plot.left) / pw) * (st.n - 1))));
  let html = `<div style="color:var(--text-tertiary)">${fmtClock(hist[idx].t)}</div>`;
  st.series.forEach((se) => {
    html += `<div>${esc(se.label)}: ${st.fmt(se.values[idx])}</div>`;
  });
  tip.innerHTML = html;
  tip.style.display = "block";
  tip.style.left = Math.min(cx + 10, rect.width - 110) + "px";
  tip.style.top = "6px";
}

function drawAllCharts() {
  CHART_CFG.forEach(drawChart);
}

/* ------------------------------------------------------------------ *
 * sortable tables
 * ------------------------------------------------------------------ */

let sortState = {};

function sortRows(list, key, dir, numeric) {
  const mul = dir === "desc" ? -1 : 1;
  return list.slice().sort((a, b) => {
    let av = a.raw[key], bv = b.raw[key];
    if (numeric) {
      av = num(av); bv = num(bv);
      if (av === null && bv === null) return 0;
      if (av === null) return 1;
      if (bv === null) return -1;
      return (av - bv) * mul;
    }
    av = String(av ?? ""); bv = String(bv ?? "");
    return av.localeCompare(bv, undefined, { numeric: true }) * mul;
  });
}

function renderTable(id, columns, list, emptyText) {
  if (!list.length) {
    return `<div class="table-wrap"><div class="empty">${esc(emptyText)}</div></div>`;
  }
  const st = sortState[id];
  let sorted = list;
  if (st) {
    const col = columns.find((c) => c.key === st.key) || columns[0];
    sorted = sortRows(list, st.key, st.dir, !!col.num);
  }
  const head = columns.map((c) => {
    const cls = st && st.key === c.key ? (st.dir === "asc" ? "sorted-asc" : "sorted-desc") : "";
    const align = c.num ? "right" : "left";
    return `<th class="${cls}" data-key="${c.key}" data-num="${c.num ? 1 : 0}" ` +
      `style="text-align:${align}">${esc(c.label)}</th>`;
  }).join("");
  const body = sorted.map((r) =>
    `<tr>${r.cells.map((cell, i) =>
      `<td style="text-align:${columns[i].num ? "right" : "left"}">${cell}</td>`).join("")}</tr>`
  ).join("");
  return `<div class="table-wrap"><table data-sort="${id}">` +
    `<thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
}

/* ------------------------------------------------------------------ *
 * panels
 * ------------------------------------------------------------------ */

function renderHealth(s) {
  const chip = (k, v, tip) =>
    `<span class="metric-chip" title="${esc(tip)}">` +
    `<span class="k">${esc(k)}</span><span class="v">${v}</span></span>`;
  const parts = [
    chip("model", esc(s.model || "—"), "Loaded model"),
    chip("uptime", fmtDur(s.uptime_s), "Time since the server started"),
    chip("queue", fmtInt(s.num_running) + " run · " + fmtInt(s.num_waiting) + " wait",
      "Requests currently running vs waiting"),
    chip("gen", fmt1(s.generation_tps) + " tok/s", "Generation throughput"),
    chip("metal", fmtGiB(s.metal?.active_memory_gb), "Metal active memory"),
    chip("cache", fmtPct(cacheHitRate(s)), "Prefix-cache hit rate"),
  ];
  el("health").innerHTML =
    `<span class="state">${pill(s.status)}</span>` +
    parts.map((p, i) => (i ? `<span class="sep"></span>${p}` : p)).join("");
}

function renderOverview(s) {
  const pane = el("panel-overview");
  const st = s.status;
  const serverSection = section("Server", rows([
    row("Status", pill(st)),
    row("Model", esc(s.model || "—")),
    row("Uptime", fmtDur(s.uptime_s)),
    row("Requests processed", fmtInt(s.total_requests_processed)),
    row("Steps executed", fmtInt(s.steps_executed)),
  ]), "Live counters from /v1/status, refreshed every second. A dash means the server " +
     "reports no current measurement for that field.");

  const activitySection = section("Activity — last hour",
    `<div class="chart-grid">${CHART_CFG.map(chartSkeleton).join("")}</div>`,
    "Each point is a 1-second sample kept in the browser. Gaps mean no sample was " +
    "collected. Solid line = primary series, dashed = secondary. Y-axis starts at zero.");

  const cacheSection = section("Prefix cache", (() => {
    const cur = cacheMemCurrent(s), max = cacheMemMax(s);
    const frac = cur !== null && max ? cur / max : null;
    return rows([
      row("Hit rate", fmtPct(cacheHitRate(s)), "Fraction of prefix lookups served from cache"),
      row("Hits", fmtInt(cacheHits(s))),
      row("Misses", fmtInt(cacheMisses(s))),
      row("Evictions", fmtInt(cacheEvictions(s))),
      row("Tokens saved", fmtInt(cacheTokensSaved(s)), "Prompt tokens re-used from the cache"),
      row("Memory", fmtInt(cur) === "—" ? "—" : `${fmt1(cur)} / ${fmt1(max)} MB`,
        "Current / maximum cache memory"),
    ]) + (frac !== null ? bar(frac, frac > 0.85 ? "danger" : frac > 0.7 ? "warn" : "",
      `${fmt1(cur)} of ${fmt1(max)} MB`) : "");
  })(), "Prefix-cache activity. Different cache backends report different fields, so some " +
     "values may be absent (shown as a dash).");

  const requestsSection = section("Active requests", renderRequestsTable(s),
    "Requests currently in the batch scheduler. Click a column to sort.");

  pane.innerHTML = serverSection + activitySection + cacheSection + requestsSection;
}

function renderRequestsTable(s) {
  const columns = [
    { key: "request_id", label: "Request", num: false },
    { key: "status", label: "Status", num: false },
    { key: "phase", label: "Phase", num: false },
    { key: "elapsed_s", label: "Elapsed", num: true },
    { key: "prompt_tokens", label: "Prompt", num: true },
    { key: "completion_tokens", label: "Completion", num: true },
    { key: "max_tokens", label: "Max", num: true },
    { key: "tokens_per_second", label: "tok/s", num: true },
    { key: "ttft_s", label: "TTFT", num: true },
    { key: "cache_hit_type", label: "Cache", num: false },
  ];
  const list = (s.requests || []).map((r) => ({
    raw: r,
    cells: [
      esc(r.request_id || "—"),
      pill(r.status),
      esc(r.phase || "—"),
      fmtDur(r.elapsed_s),
      fmtInt(r.prompt_tokens),
      fmtInt(r.completion_tokens),
      fmtInt(r.max_tokens),
      fmt1(r.tokens_per_second),
      num(r.ttft_s) === null ? "—" : fmt1(r.ttft_s) + "s",
      esc(r.cache_hit_type || "—"),
    ],
  }));
  return renderTable("requests", columns, list, "No active requests.");
}

let lastResidencySig = "", lastModelsSig = "";

function renderModelsIfChanged() {
  const rs = JSON.stringify(lastResidency || null);
  const ms = JSON.stringify(lastModels || null);
  if (rs === lastResidencySig && ms === lastModelsSig) return;
  lastResidencySig = rs; lastModelsSig = ms;
  renderModels();
}

function renderModels() {
  const pane = el("panel-models");
  const r = lastResidency;
  if (!r) { pane.innerHTML = empty(); return; }

  const limit = num(r.memory_limit_bytes), used = num(r.memory_used_bytes);
  const frac = limit ? used / limit : null;
  const memorySection = section("Memory residency", rows([
    row("Limit", fmtBytesGiB(r.memory_limit_bytes)),
    row("Used", fmtBytesGiB(r.memory_used_bytes)),
    row("Available", fmtBytesGiB(r.memory_available_bytes)),
    row("Loads", fmtInt(r.loads_total)),
    row("Evictions", fmtInt(r.evictions_total)),
    row("Idle TTL", r.idle_ttl_seconds == null ? "—" : fmtDur(r.idle_ttl_seconds),
      "Models idle longer than this become eligible for eviction"),
  ]) + (frac !== null ? bar(frac, frac > 0.85 ? "danger" : frac > 0.7 ? "warn" : "",
    `${fmtBytesGiB(used)} of ${fmtBytesGiB(limit)}`) : ""),
    "Memory budget for resident models. The bar shows used vs limit.");

  const modelsSection = section("Resident models", renderModelsTable(r.models || []),
    "Models currently loaded in memory, with their capabilities. Click a column to sort.");

  pane.innerHTML = memorySection + modelsSection;
}

function renderModelsTable(models) {
  const info = {};
  (lastModels?.data || []).forEach((m) => { info[m.id] = m; });

  const columns = [
    { key: "id", label: "Model", num: false },
    { key: "state", label: "State", num: false },
    { key: "role", label: "Role", num: false },
    { key: "modality", label: "Modality", num: false },
    { key: "active_requests", label: "Active", num: true },
    { key: "measured_bytes", label: "Measured", num: true },
    { key: "estimated_bytes", label: "Estimated", num: true },
    { key: "idle_seconds", label: "Idle", num: true },
  ];
  const list = models.map((m) => {
    const d = info[m.id];
    const b = [];
    if (m.pinned) b.push(badge("pinned", true));
    if (m.primary) b.push(badge("primary"));
    if (d) {
      if (d.context_window) b.push(badge(fmtInt(d.context_window) + " ctx"));
      if (d.speculative_decoding?.method) b.push(badge("spec " + d.speculative_decoding.method));
      if (d.tool_call_parser) b.push(badge("tool " + d.tool_call_parser));
      if (d.reasoning_parser) b.push(badge("reason " + d.reasoning_parser));
      if (d.is_hybrid) b.push(badge("hybrid"));
      if (d.is_moe) b.push(badge("MoE"));
    }
    return {
      raw: m,
      cells: [
        `<span style="white-space:normal">${esc(m.id || "—")} ${badges(b)}</span>`,
        pill(m.state),
        esc(m.role || "—"),
        esc(m.modality || "—"),
        fmtInt(m.active_requests),
        fmtBytesGiB(m.measured_bytes),
        fmtBytesGiB(m.estimated_bytes),
        fmtDur(m.idle_seconds),
      ],
    };
  });
  return renderTable("models", columns, list, "No resident models.");
}

function renderEngine(s) {
  const pane = el("panel-engine");
  const mtp = s.mtp_prompt_lookup || {};
  const radix = s.cache?.radix || {};
  const ap = s.adaptive_prefill || {};
  const ds = s.decode_stall || {};

  const acceptRatio = (() => {
    const acc = num(mtp.prompt_lookup_accepted_tokens);
    const draft = num(mtp.prompt_lookup_drafted_tokens);
    return acc !== null && draft ? acc / draft : null;
  })();

  const mtpSection = section("Speculative decode (MTP)", rows([
    row("Accept ratio", fmtPct(acceptRatio),
      "Accepted tokens ÷ drafted tokens — how often speculative drafts verified correct"),
    row("Vendored steps", fmtInt(mtp.vendored_steps), "Decode steps served by the draft model"),
    row("Fallthrough steps", fmtInt(mtp.fallthrough_steps),
      "Decode steps that fell through to the main model"),
    row("Proposals", fmtInt(mtp.prompt_lookup_proposals)),
    row("Accepted tokens", fmtInt(mtp.prompt_lookup_accepted_tokens)),
    row("Rejections", fmtInt(mtp.prompt_lookup_rejections)),
    row("Matched suffix", fmtInt(mtp.prompt_lookup_matched_suffix_tokens),
      "Tokens matched via suffix lookup"),
    row("Generation raised", fmtInt(mtp.gen_raised),
      "Times generation criteria were raised by MTP"),
    row("Generation exhausted", fmtInt(mtp.gen_exhausted)),
    row("Invariant violations", fmtInt(mtp.invariant_violations)),
  ]), "Multi-token prediction (MTP) statistics. A dash means MTP is not active or the field " +
     "is not reported by the current build.");

  const radixSection = section("Prefix cache — radix index", rows([
    row("Nodes", fmtInt(radix.node_count)),
    row("Entries", fmtInt(radix.entry_count)),
    row("Max depth", fmtInt(radix.max_depth)),
    row("Deduped bytes", fmtInt(radix.deduped_prefix_bytes_saved),
      "Prefix bytes saved by sharing nodes across requests"),
    row("Lookup p50", fmtMicro(radix.lookup_p50_seconds)),
    row("Lookup p99", fmtMicro(radix.lookup_p99_seconds)),
  ]), "The radix tree behind the prefix cache. Lookup latency is the time to find a " +
     "matching prefix, in microseconds.");

  const policySection = section("Prefix cache — policy", rows([
    row("Load skipped", fmtInt(cacheLoadSkipped(s)),
      "Loads skipped because the block was already resident"),
    row("Save drift drops", fmtInt(cacheSaveDriftDrops(s)),
      "Saves dropped because the value drifted"),
    row("Non-trimmable skips", fmtInt(cacheNonTrimmableSkips(s)),
      "Trims skipped because the entry was pinned"),
    row("Non-trimmable entries", fmtInt(cacheNonTrimmableEntries(s))),
    row("Idle cache clear", s.idle_cache_clear?.enabled
      ? `${fmtDur(s.idle_cache_clear.seconds)} · ${fmtInt(s.idle_cache_clear.clear_count)} clears`
      : "off",
      "Periodic clearing of the cache while idle"),
  ]), "Cache eviction and maintenance counters. Reported by the memory-aware cache " +
     "backend; absent under other backends.");

  const engineSection = section("Adaptive prefill & decode stall", rows([
    row("Prefill chunk", fmtInt(ap.chunk_size), "Adaptive prefill chunk size (tokens)"),
    row("Protected chunks", fmtInt(ap.protected_chunks)),
    row("Reduced chunks", fmtInt(ap.reduced_chunks)),
    row("Decode stall chunk", fmtInt(ds.chunk_size)),
    row("Bounded chunks", fmtInt(ds.bounded_chunks)),
    row("Shared prefix waits", fmtInt(s.shared_prefix_waits),
      "Times a request waited on a shared prefix"),
  ]), "Prefill/stall tuning observed from the running scheduler.");

  pane.innerHTML = mtpSection + radixSection + policySection + engineSection;
}

function renderConfig(cfg) {
  const pane = el("panel-config");
  if (!cfg) { pane.innerHTML = empty(); return; }

  const columns = [
    { key: "field", label: "Field", num: false },
    { key: "value", label: "Value", num: false },
    { key: "source", label: "Source", num: false },
    { key: "source_id", label: "Source ID", num: false },
    { key: "reason_code", label: "Reason", num: false },
  ];
  const list = (cfg.fields || []).map((f) => ({
    raw: f,
    cells: [
      `<code>${esc(f.field)}</code>`,
      fmtValue(f.value),
      esc(f.source || "—"),
      esc(f.source_id || "—"),
      esc(f.reason_code || "—"),
    ],
  }));

  const meta = rows([
    row("Model", esc(cfg.model || "—")),
    row("Schema version", esc(cfg.schema_version || "—")),
  ]);

  pane.innerHTML = section("Runtime configuration", meta + renderTable("config", columns, list,
    "No configuration fields reported."),
    "Effective runtime settings and why each was chosen. Read-only — these come from " +
    "/v1/runtime/config and reflect the resolved configuration (CLI flags, defaults, " +
    "overrides). Click a column to sort.");
}

function fmtValue(v) {
  if (v === null || v === undefined) return `<span class="dim">null</span>`;
  if (typeof v === "boolean") return `<span class="bool">${v}</span>`;
  return esc(String(v));
}

/* ------------------------------------------------------------------ *
 * state + polling
 * ------------------------------------------------------------------ */

let lastStatus, lastResidency, lastModels, lastConfig;

function apiKey() { return localStorage.getItem(LS_API_KEY) || ""; }

async function fetchJson(path) {
  const headers = {};
  const k = apiKey();
  if (k) headers["X-API-Key"] = k;
  const res = await fetch(path, { headers, cache: "no-store" });
  if (!res.ok) throw new Error(path + " → HTTP " + res.status);
  return res.json();
}

function setConn(ok) {
  const c = el("conn");
  if (ok) { c.className = "conn ok"; c.textContent = "connected"; }
  else { c.className = "conn err"; c.textContent = "disconnected"; }
}

function renderAll() {
  if (!lastStatus) return;
  renderHealth(lastStatus);
  renderOverview(lastStatus);
  renderModelsIfChanged();
  renderEngine(lastStatus);
  drawAllCharts();
}

async function tick() {
  try {
    const [status, residency, models] = await Promise.all([
      fetchJson("/v1/status"),
      fetchJson("/v1/models/residency"),
      fetchJson("/v1/models"),
    ]);
    lastStatus = status;
    lastResidency = residency;
    lastModels = models;
    pushSample(status);
    renderAll();
    maybeSave();
    setConn(true);
  } catch (_) {
    setConn(false);
  }
}

async function loadConfig() {
  try {
    lastConfig = await fetchJson("/v1/runtime/config");
    renderConfig(lastConfig);
  } catch (_) { /* config is optional */ }
}

function showTab(tab) {
  document.querySelectorAll(".nav-item").forEach((b) =>
    b.classList.toggle("active", b.dataset.tab === tab));
  document.querySelectorAll(".panel").forEach((p) =>
    p.classList.toggle("active", p.id === "panel-" + tab));
  if (tab === "overview") drawAllCharts();
  if (tab === "config" && !lastConfig) loadConfig();
}

function onThClick(th) {
  const table = th.closest("table");
  const id = table.dataset.sort;
  const key = th.dataset.key;
  const numeric = th.dataset.num === "1";
  const st = sortState[id];
  if (st && st.key === key) st.dir = st.dir === "asc" ? "desc" : "asc";
  else sortState[id] = { key, dir: "asc", numeric };
  if (id === "config") renderConfig(lastConfig);
  else renderAll();
}

/* ------------------------------------------------------------------ *
 * wiring + boot
 * ------------------------------------------------------------------ */

document.querySelectorAll(".nav-item").forEach((b) =>
  b.addEventListener("click", () => showTab(b.dataset.tab)));

document.addEventListener("click", (e) => {
  const th = e.target.closest("th[data-key]");
  if (th) onThClick(th);
});

const keyInput = el("api-key");
keyInput.value = apiKey();
keyInput.addEventListener("input", () =>
  localStorage.setItem(LS_API_KEY, keyInput.value.trim()));

el("footer").textContent =
  "Read-only · same-origin /v1/* endpoints · 1s refresh · history kept in this browser";

loadHistory();
tick();
loadConfig();
setInterval(tick, 1000);
setInterval(loadConfig, 15000);
window.addEventListener("beforeunload", saveHistory);
document.addEventListener("visibilitychange", () => { if (document.hidden) saveHistory(); });
