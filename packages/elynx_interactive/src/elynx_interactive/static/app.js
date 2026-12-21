// elynx dashboard: page shell, view state, folder picker, page loading.
// Every action is an API call (see /api/docs); the view state is one JSON object kept in the
// URL (#...), so a link or bookmark brings the same view back. Pages register on the server
// (/api/info) and are loaded as modules from /static/<module>; each exports render(root, ctx).

const DEFAULT_VIEW = { x: "SKY", y: null, color: "GROUP", filters: [], max_points: 200000 };
// Runs page: the selected run and the list's filters (see views/runs.js).
const DEFAULT_RUNS = { selected: null, show: "all", search: "" };
// Benchmark pages: folder, test, tab and the chart's choices (see views/benchmarks.js).
// Run builder: the settings form's fields and the command form (see views/builder.js).
const DEFAULT_BUILDER = { source: null, form: {}, start: {}, saved: null, command: "generate", values: {} };
const DEFAULT_BENCH = { folder: null, test: null, tab: "chart", table: null, metric: null, group: null, color: null, colorNone: false, fixed: {} };

export async function api(path, options = {}) {
  const opts = { ...options, headers: { ...(options.headers || {}) } };
  if (opts.body && typeof opts.body !== "string") {
    opts.body = JSON.stringify(opts.body);
    opts.headers["Content-Type"] = "application/json";
  }
  const r = await fetch(path, opts);
  if (!r.ok) {
    let msg = `${r.status}`;
    try { msg = (await r.json()).detail || msg; } catch (_) { /* not JSON */ }
    throw new Error(msg);
  }
  const type = r.headers.get("content-type") || "";
  return type.includes("json") ? r.json() : r.text();
}

export function toast(text) {
  const t = document.getElementById("toast");
  t.textContent = text;
  t.hidden = false;
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => { t.hidden = true; }, 3500);
}

export function el(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "class") e.className = v;
    else if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (v !== null && v !== undefined && v !== false) e.setAttribute(k, v === true ? "" : v);
  }
  for (const c of children.flat()) {
    if (c === null || c === undefined) continue;
    e.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return e;
}

export async function copyText(text, what = "Copied") {
  try {
    await navigator.clipboard.writeText(text);
    toast(what);
  } catch (_) {
    // clipboard needs a secure context in some browsers: show it to copy by hand
    const d = el("dialog", {}, el("p", {}, "Copy this:"), el("pre", {}, text),
      el("div", { class: "actions" }, el("button", { onclick: () => d.close() }, "Close")));
    document.body.append(d);
    d.showModal();
  }
}

// A confirmation dialog: resolves true when the user presses the OK button.
// body: nodes to show; danger: style the OK button as a warning.
export function confirmBox(title, body, okLabel = "OK", { danger = false } = {}) {
  return new Promise((resolve) => {
    const ok = el("button", { type: "button", class: danger ? "primary danger" : "primary" }, okLabel);
    const cancel = el("button", { type: "button" }, "Go back");
    const d = el("dialog", { "aria-labelledby": "confirm-title", class: "confirm" },
      el("h2", { id: "confirm-title" }, title), ...[body].flat(),
      el("div", { class: "actions" }, cancel, ok));
    const done = (v) => { d.close(); d.remove(); resolve(v); };
    ok.addEventListener("click", () => done(true));
    cancel.addEventListener("click", () => done(false));
    d.addEventListener("cancel", (e) => { e.preventDefault(); done(false); });
    document.body.append(d);
    d.showModal();
    cancel.focus();
  });
}

export function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------------------- state
const state = {
  info: null, datasets: [], dataset: null, page: "explorer", view: { ...DEFAULT_VIEW }, object: null,
  benchmarks: [], bench: { ...DEFAULT_BENCH }, runs: { ...DEFAULT_RUNS }, builder: { ...DEFAULT_BUILDER },
  display: {}, // how things are drawn: truth curves, host-image scales (views/object.js)
};

function readHash() {
  try {
    const h = decodeURIComponent(location.hash.slice(1));
    if (!h) return;
    const s = JSON.parse(h);
    Object.assign(state, {
      dataset: s.dataset ?? state.dataset, page: s.page || state.page,
      view: { ...DEFAULT_VIEW, ...(s.view || {}) }, object: s.object || null,
      bench: { ...DEFAULT_BENCH, ...(s.bench || {}) },
      runs: { ...DEFAULT_RUNS, ...(s.runs || {}) },
      builder: { ...DEFAULT_BUILDER, ...(s.builder || {}) },
      display: s.display || {},
    });
  } catch (_) { /* a bad link: keep the defaults */ }
}

function currentView() {
  return { dataset: state.dataset, page: state.page, view: state.view, object: state.object, bench: state.bench, runs: state.runs, builder: state.builder, display: state.display };
}

export function saveState() {
  const s = currentView();
  history.replaceState(null, "", "#" + encodeURIComponent(JSON.stringify(s)));
  // tell the server what is on screen, so an assistant can ask (GET /api/view)
  clearTimeout(saveState.timer);
  saveState.timer = setTimeout(() => {
    api("/api/view/current", { method: "POST", body: { view: s } }).catch(() => {});
  }, 300);
}

// An assistant changed the view (PUT /api/view): apply it and offer Undo.
async function applyView(msg) {
  const before = JSON.parse(JSON.stringify(currentView()));
  const v = msg.view || {};
  Object.assign(state, {
    dataset: v.dataset ?? state.dataset, page: v.page || state.page,
    view: v.view ? { ...DEFAULT_VIEW, ...v.view } : state.view,
    object: "object" in v ? v.object : state.object,
    bench: v.bench ? { ...DEFAULT_BENCH, ...v.bench } : state.bench,
    runs: v.runs ? { ...DEFAULT_RUNS, ...v.runs } : state.runs,
    builder: v.builder ? { ...DEFAULT_BUILDER, ...v.builder } : state.builder,
    display: v.display ? { ...v.display } : state.display,
  });
  if (v.dataset !== undefined) await loadDatasets();
  if (v.bench) await loadBenchmarks();
  saveState();
  await renderAll();
  if (msg.by !== "assistant") return;
  const bar = document.getElementById("agent-bar");
  bar.replaceChildren(
    el("span", {}, "Changed by an assistant", msg.note ? ": " + msg.note : "", " "),
    el("button", { type: "button", onclick: async () => {
      Object.assign(state, before);
      saveState(); bar.hidden = true; await renderAll();
    } }, "Undo"),
    el("button", { type: "button", onclick: () => { bar.hidden = true; } }, "Close"));
  bar.hidden = false;
}

// An assistant was refused something: say which box it needs, with a link to Settings.
function showRefusal(msg) {
  const bar = document.getElementById("agent-bar");
  bar.replaceChildren(
    el("span", {}, `An assistant asked for something not allowed: needs "${msg.title}". `),
    el("a", { href: "#", onclick: (e) => {
      e.preventDefault(); state.page = "settings"; saveState(); bar.hidden = true; renderAll();
    } }, "Open Settings"), " ",
    el("button", { type: "button", onclick: () => { bar.hidden = true; } }, "Close"));
  bar.hidden = false;
}

export function getState() { return state; }

// ---------------------------------------------------------------------------- folder picker
const picker = {
  current: null,
  async show(path) {
    const d = document.getElementById("picker");
    if (!d.open) d.showModal();
    await this.go(path);
  },
  async go(path) {
    const err = document.getElementById("picker-error");
    err.textContent = "";
    let res;
    try {
      res = await api("/api/browse" + (path ? "?path=" + encodeURIComponent(path) : ""));
    } catch (e) { err.textContent = e.message; return; }
    this.current = res;
    document.getElementById("picker-path").value = res.path;
    document.getElementById("picker-up").disabled = !res.parent;
    const open = document.getElementById("picker-open");
    open.disabled = !res.is_dataset && !res.is_benchmark;
    open.textContent = res.is_dataset ? "Open this dataset"
      : res.is_benchmark ? "Open these benchmark results" : "Open (pick a dataset or benchmark folder)";
    const list = document.getElementById("picker-list");
    list.replaceChildren();
    if (!res.folders.length) list.append(el("li", { class: "hint" }, "No sub-folders here."));
    for (const f of res.folders) {
      list.append(el("li", {}, el("button", {
        type: "button", "data-path": f.path,
        title: f.is_dataset ? "Choose this dataset (then: Open this dataset)"
          : f.is_benchmark ? "Choose these benchmark results (then: Open)" : "Look inside",
        onclick: () => this.go(f.path),
      }, f.is_dataset ? el("span", { class: "tag" }, "dataset")
        : f.is_benchmark ? el("span", { class: "tag" }, "benchmarks") : "📁", " ", f.name)));
    }
  },
  async open(path) {
    const err = document.getElementById("picker-error");
    const bench = !this.current?.is_dataset && this.current?.is_benchmark;
    try {
      const r = await api(bench ? "/api/benchmarks" : "/api/datasets", { method: "POST", body: { path } });
      document.getElementById("picker").close();
      if (bench) {
        await loadBenchmarks();
        state.page = "benchmarks";
        state.bench = { ...DEFAULT_BENCH, folder: r.id };
      } else {
        await loadDatasets();
        state.dataset = r.id;
        state.object = null;
        if (!pageInfo(state.page)?.needs_dataset) state.page = "explorer";
      }
      saveState();
      renderAll();
    } catch (e) { err.textContent = e.message; }
  },
};

function setupPicker() {
  document.getElementById("open-folder").addEventListener("click", () => picker.show(picker.current?.path));
  document.getElementById("picker-up").addEventListener("click", () => picker.go(picker.current?.parent));
  document.getElementById("picker-open").addEventListener("click", () => picker.open(picker.current.path));
  document.getElementById("picker-cancel").addEventListener("click", () => document.getElementById("picker").close());
  document.getElementById("picker-path-form").addEventListener("submit", (e) => {
    e.preventDefault();
    picker.go(document.getElementById("picker-path").value);
  });
}

export function openPicker(path) { return picker.show(path); }

// ---------------------------------------------------------------------------- live runs
// One Server-Sent Events connection while the dashboard is open: the run list, whenever it
// changes. Pages listen with onRuns(fn). When a run that was going ends or stops responding,
// a message shows in the page and, if allowed, as a browser notification.
const ACTIVE = ["starting", "running", "stopping", "unresponsive"];
const ENDED = {
  finished: "finished", failed: "failed", cancelled: "was cancelled",
  interrupted: "was interrupted", unresponsive: "stopped responding",
};
const live = { listeners: new Set(), states: null, list: null };

export function onRuns(fn) {
  live.listeners.add(fn);
  if (live.list) fn(live.list);
  return () => live.listeners.delete(fn);
}

function notifyChanges(list) {
  if (live.states) {
    for (const r of list) {
      const before = live.states.get(r.id);
      if (!before || before === r.state || !ENDED[r.state] || !ACTIVE.includes(before)) continue;
      const text = `Run ${r.kind || ""} ${ENDED[r.state]}: ${r.folder || r.command}`;
      toast(text);
      if (window.Notification && Notification.permission === "granted") {
        new Notification("elynx", { body: text, tag: r.id });
      }
    }
  }
  live.states = new Map(list.map((r) => [r.id, r.state]));
}

function startLive() {
  if (!window.EventSource) return;
  const es = new EventSource("/api/live");
  es.addEventListener("view", (e) => { applyView(JSON.parse(e.data)); });
  es.addEventListener("notice", (e) => {
    const msg = JSON.parse(e.data);
    if (msg.kind === "refused") showRefusal(msg);
  });
  es.addEventListener("runs", (e) => {
    const list = JSON.parse(e.data);
    live.list = list;
    notifyChanges(list);
    for (const fn of live.listeners) fn(list);
  });
}

// ---------------------------------------------------------------------------- pages
function pageInfo(name) { return state.info.pages.find((p) => p.name === name); }

async function loadBenchmarks() {
  state.benchmarks = await api("/api/benchmarks");
  if (state.bench.folder === null || !state.benchmarks.some((b) => b.id === state.bench.folder)) {
    state.bench = { ...state.bench, folder: state.benchmarks.length ? state.benchmarks[0].id : null };
  }
}

async function loadDatasets() {
  state.datasets = await api("/api/datasets");
  const sel = document.getElementById("dataset");
  sel.replaceChildren(...state.datasets.map((d) => el("option", { value: d.id }, d.name)));
  if (state.dataset === null || !state.datasets.some((d) => d.id === state.dataset)) {
    state.dataset = state.datasets.length ? state.datasets[0].id : null;
  }
  if (state.dataset !== null) sel.value = String(state.dataset);
}

function renderNav() {
  const nav = document.getElementById("nav");
  nav.replaceChildren(...state.info.pages.map((p) => el("a", {
    href: "#", "data-page": p.name, "aria-current": p.name === state.page ? "page" : null,
    onclick: (e) => { e.preventDefault(); state.page = p.name; saveState(); renderAll(); },
  }, p.title)));
}

export async function renderAll() {
  renderNav();
  const root = document.getElementById("page");
  const page = pageInfo(state.page) || state.info.pages[0];
  document.querySelector(".dataset-select").hidden = page.needs_dataset === false;
  if (page.needs_dataset !== false && state.dataset === null) {
    root.replaceChildren(el("div", { class: "card" }, el("p", {}, "No dataset open yet."),
      el("button", { class: "primary", onclick: () => picker.show() }, "Open dataset…")));
    return;
  }
  // each render draws into its own box, so an older render that finishes late (quick clicks)
  // writes into a box no longer on the page instead of adding to the new one
  const box = el("div");
  root.replaceChildren(box);
  const mod = await import("/static/" + page.module);
  if (!box.isConnected) return;
  await mod.render(box, { api, state, saveState, renderAll, openObject, openPicker, loadBenchmarks, loadDatasets, onRuns, el, toast, copyText, download, confirmBox });
  if (box.isConnected && state.object && page.needs_dataset !== false) openObject(state.object, false);
}

export async function openObject(snid, save = true) {
  const panel = document.getElementById("object-panel");
  const key = `${state.dataset}:${snid}`;
  state.object = snid;
  if (save) saveState();
  if (!panel.hidden && panel.dataset.key === key) return; // already showing it
  panel.dataset.key = key;
  const mod = await import("/static/views/object.js");
  await mod.render(panel, snid, {
    api, state, saveState, el, toast, copyText, download, confirmBox,
    close: () => { state.object = null; saveState(); panel.hidden = true; panel.dataset.key = ""; },
  });
}

async function start() {
  readHash();
  setupPicker();
  state.info = await api("/api/info");
  await loadDatasets();
  await loadBenchmarks();
  startLive();
  document.getElementById("dataset").addEventListener("change", (e) => {
    state.dataset = Number(e.target.value);
    state.object = null;
    { const p = document.getElementById("object-panel"); p.hidden = true; p.dataset.key = ""; }
    saveState();
    renderAll();
  });
  saveState();
  await renderAll();
  if (!state.datasets.length && !state.benchmarks.length) picker.show();
  else if (!state.datasets.length && pageInfo(state.page)?.needs_dataset !== false) {
    state.page = "benchmarks";
    saveState();
    await renderAll();
  }
}

start().catch((e) => {
  document.getElementById("page").replaceChildren(el("p", { class: "error" }, "Could not start: " + e.message));
});
