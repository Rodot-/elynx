// Shared pieces of the custom benchmark views (#148): label pickers that fix every other label
// to one value (so settings are never mixed by accident), the aggregate call, the toolbar
// (copy as code, PNG, SVG) and a sortable table of the numbers under each chart.

export function fmt(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  if (typeof x !== "number") return String(x);
  if (Number.isInteger(x)) return x.toLocaleString("en-US");
  return Math.abs(x) >= 1000 || (x !== 0 && Math.abs(x) < 0.001) ? x.toExponential(2) : x.toFixed(3);
}

export function api(ctx, path, body) {
  const base = `/api/benchmarks/${ctx.folder}/tests/${encodeURIComponent(ctx.test.name)}/tables/${ctx.table}`;
  return body === undefined ? ctx.api(base + path) : ctx.api(base + path, { method: "POST", body });
}

// One select per label in `names` (those the table has), stored in `store[name]`.
// A label left out of `names` (and not shown) is averaged over. `all` adds "(average all)".
export function pickers(ctx, store, names, onChange, { all = true } = {}) {
  const { el, desc } = ctx;
  const out = el("div", { class: "controls" });
  for (const name of names) {
    const l = desc.labels.find((x) => x.name === name);
    if (!l) continue;
    const ok = [...l.values, ...(all ? ["*"] : [])];
    if (!ok.includes(store[name])) store[name] = desc.first?.[name] ?? l.values[0];
    const s = document.createElement("select");
    s.setAttribute("aria-label", name);
    if (all) s.append(new Option("(average all)", "*"));
    for (const v of l.values) s.append(new Option(v, v));
    s.value = store[name];
    s.addEventListener("change", () => { store[name] = s.value; ctx.saveState(); onChange(); });
    out.append(el("label", {}, name, s));
  }
  return out;
}

export function has(ctx, name) { return ctx.desc.labels.some((l) => l.name === name); }
export function values(ctx, name) { return ctx.desc.labels.find((l) => l.name === name)?.values ?? []; }
export function fixed(store, names) { return Object.fromEntries(names.map((n) => [n, store[n]])); }

export function toolbar(ctx, plotDiv, codeView, filename) {
  const { el, copyText } = ctx;
  return el("div", { class: "controls toolbar" },
    el("button", { type: "button", onclick: async () => {
      copyText(await api(ctx, "/code", codeView()), "Python copied: it makes this table from results.json");
    } }, "Copy as code"),
    el("span", { class: "hint" }, "Save the chart:"),
    el("button", { type: "button", onclick: () => Plotly.downloadImage(plotDiv, { format: "png", filename, scale: 2 }) }, "PNG"),
    el("button", { type: "button", onclick: () => Plotly.downloadImage(plotDiv, { format: "svg", filename }) }, "SVG"));
}

// cols: [{key, title, num}]; rows: list of objects. Click a heading to sort.
export function numTable(ctx, holder, cols, rows) {
  const { el } = ctx;
  let key = null, dir = 1;
  const draw = () => {
    const rs = [...rows];
    if (key) rs.sort((p, q) => (p[key] > q[key] ? 1 : p[key] < q[key] ? -1 : 0) * dir);
    holder.replaceChildren(el("table", { class: "sortable" },
      el("thead", {}, el("tr", {}, cols.map((c) => el("th", { "aria-sort": key === c.key ? (dir > 0 ? "ascending" : "descending") : null },
        el("button", { type: "button", class: "linklike", onclick: () => {
          dir = key === c.key ? -dir : (c.num ? -1 : 1);
          key = c.key;
          draw();
        } }, c.title))))),
      el("tbody", {}, rs.map((r) => el("tr", {}, cols.map((c) => el("td", c.num ? { class: "num" } : {},
        c.num ? fmt(r[c.key]) : String(r[c.key] ?? "–"))))))));
  };
  draw();
}

// Plotly draws at layout.height; the box must be as tall, or the chart covers what follows.
export function layoutHeight(plotDiv, layout) {
  if (layout.height) plotDiv.style.height = `${layout.height}px`;
  return layout;
}

// The standard frame: hint, pickers, toolbar, status, plot, table. Returns its parts.
export function frame(ctx, root, { hint, id }) {
  const { el } = ctx;
  const parts = {
    controls: el("div", {}),
    status: el("p", { class: "status", role: "status" }),
    plot: el("div", { class: "plot bench", id }),
    table: el("div", { class: "bench-table" }),
  };
  root.append(el("p", { class: "hint" }, hint), parts.controls, parts.status, parts.plot, parts.table);
  return parts;
}
