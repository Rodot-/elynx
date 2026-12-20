// elynx dashboard: page shell, view state, folder picker, page loading.
// Every action is an API call (see /api/docs); the view state is one JSON object kept in the
// URL (#...), so a link or bookmark brings the same view back. Pages register on the server
// (/api/info) and are loaded as modules from /static/<module>; each exports render(root, ctx).

const DEFAULT_VIEW = { x: "SKY", y: null, color: "GROUP", filters: [], max_points: 200000 };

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

export function download(name, text, type = "text/plain") {
  const url = URL.createObjectURL(new Blob([text], { type }));
  const a = el("a", { href: url, download: name });
  document.body.append(a);
  a.click();
  a.remove();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

// ---------------------------------------------------------------------------- state
const state = { info: null, datasets: [], dataset: null, page: "explorer", view: { ...DEFAULT_VIEW }, object: null };

function readHash() {
  try {
    const h = decodeURIComponent(location.hash.slice(1));
    if (!h) return;
    const s = JSON.parse(h);
    Object.assign(state, {
      dataset: s.dataset ?? state.dataset, page: s.page || state.page,
      view: { ...DEFAULT_VIEW, ...(s.view || {}) }, object: s.object || null,
    });
  } catch (_) { /* a bad link: keep the defaults */ }
}

export function saveState() {
  const s = { dataset: state.dataset, page: state.page, view: state.view, object: state.object };
  history.replaceState(null, "", "#" + encodeURIComponent(JSON.stringify(s)));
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
    open.disabled = !res.is_dataset;
    open.textContent = res.is_dataset ? "Open this dataset" : "Open (pick a dataset)";
    const list = document.getElementById("picker-list");
    list.replaceChildren();
    if (!res.folders.length) list.append(el("li", { class: "hint" }, "No sub-folders here."));
    for (const f of res.folders) {
      list.append(el("li", {}, el("button", {
        type: "button", "data-path": f.path,
        title: f.is_dataset ? "Choose this dataset (then: Open this dataset)" : "Look inside",
        onclick: () => this.go(f.path),
      }, f.is_dataset ? el("span", { class: "tag" }, "dataset") : "📁", " ", f.name)));
    }
  },
  async open(path) {
    const err = document.getElementById("picker-error");
    try {
      const r = await api("/api/datasets", { method: "POST", body: { path } });
      document.getElementById("picker").close();
      await loadDatasets();
      state.dataset = r.id;
      state.object = null;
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

// ---------------------------------------------------------------------------- pages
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
  if (state.dataset === null) {
    root.replaceChildren(el("div", { class: "card" }, el("p", {}, "No dataset open yet."),
      el("button", { class: "primary", onclick: () => picker.show() }, "Open dataset…")));
    return;
  }
  const page = state.info.pages.find((p) => p.name === state.page) || state.info.pages[0];
  const mod = await import("/static/" + page.module);
  root.replaceChildren();
  await mod.render(root, { api, state, saveState, renderAll, openObject, el, toast, copyText, download });
  if (state.object) openObject(state.object, false);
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
    api, state, saveState, el, toast, copyText, download,
    close: () => { state.object = null; saveState(); panel.hidden = true; panel.dataset.key = ""; },
  });
}

async function start() {
  readHash();
  setupPicker();
  state.info = await api("/api/info");
  await loadDatasets();
  document.getElementById("dataset").addEventListener("change", (e) => {
    state.dataset = Number(e.target.value);
    state.object = null;
    { const p = document.getElementById("object-panel"); p.hidden = true; p.dataset.key = ""; }
    saveState();
    renderAll();
  });
  saveState();
  await renderAll();
  if (!state.datasets.length) picker.show();
}

start().catch((e) => {
  document.getElementById("page").replaceChildren(el("p", { class: "error" }, "Could not start: " + e.message));
});
