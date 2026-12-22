// Benchmarks: results of `elynx bench` (T1 ... T9 and later tests), read-only.
// Every results.json has the same shape (named tables of rows), so one generic chart works for
// every test: pick a table and a metric, group by one label and colour by another; other labels
// are fixed to one value (or averaged on purpose). Rows that still repeat (seeds) are averaged,
// with the lowest and highest shown as a range. Custom views register on the server.

import { categoryColor, plotLayout, PLOT_CONFIG, GRID } from "../colors.js";

const PREFERRED_GROUP = ["model", "held_out", "target", "task", "class", "survey"];
const PREFERRED_COLOR = ["run", "train", "features", "level"];

function fmt(x) {
  if (x === null || x === undefined || Number.isNaN(x)) return "–";
  const a = Math.abs(x);
  return a !== 0 && (a < 0.001 || a >= 1e5) ? x.toExponential(2) : x.toFixed(3);
}

function select(label, options, value, { none = null } = {}) {
  const s = document.createElement("select");
  s.setAttribute("aria-label", label);
  if (none !== null) s.append(new Option(none, ""));
  for (const o of options) s.append(typeof o === "string" ? new Option(o, o) : new Option(o.text, o.value));
  s.value = value ?? "";
  return s;
}

// Most colours a chart can tell apart (the categorical palette); labels with more values are
// for the x-axis or fixed, never for colour.
const MAX_COLORS = 8;

// Defaults for a table: group by a "model"-like label, colour by a "run"-like one, fix the rest
// to the first row's values (a combination that exists). Choices already in the view (from a
// link) are kept when still valid.
export function chooseDefaults(desc, b) {
  const multi = desc.labels.filter((l) => l.values.length > 1).map((l) => l.name);
  const colorable = desc.labels.filter((l) => l.values.length > 1 && l.values.length <= MAX_COLORS).map((l) => l.name);
  // counts (n, n_objects...) say how much was tested, not how well: never the default metric
  const isCount = (m) => m === "n" || m.startsWith("n_");
  if (!desc.metrics.includes(b.metric)) b.metric = desc.metrics.find((m) => !isCount(m)) ?? desc.metrics[0] ?? null;
  if (!multi.includes(b.group)) b.group = PREFERRED_GROUP.find((n) => multi.includes(n)) ?? multi[0] ?? null;
  if (b.color && (!colorable.includes(b.color) || b.color === b.group)) b.color = null;
  if (b.color === null && !b.colorNone) {
    b.color = PREFERRED_COLOR.find((n) => colorable.includes(n) && n !== b.group) ??
      colorable.find((n) => n !== b.group) ?? null;
  }
  const fixed = {};
  for (const l of desc.labels) {
    if (l.name === b.group || l.name === b.color || l.values.length < 2) continue;
    const v = b.fixed?.[l.name];
    const first = desc.first?.[l.name];
    fixed[l.name] = v === "*" || l.values.includes(v) ? v : l.values.includes(first) ? first : l.values[0];
  }
  b.fixed = fixed;
}

const FRESH = { table: null, metric: null, group: null, color: null, colorNone: false, fixed: {} };

export async function render(root, ctx) {
  const { api, state, el, saveState, renderAll, openPicker, loadBenchmarks } = ctx;
  await loadBenchmarks();
  if (!root.isConnected) return; // a newer render replaced this one while it waited
  const b = state.bench;
  if (b.folder === null) {
    root.replaceChildren(el("div", { class: "card" },
      el("p", {}, "No benchmark results open yet. Open a folder made by ", el("code", {}, "elynx bench"),
        " (it holds T1, T2, … each with results.json), or start the dashboard with ",
        el("code", {}, "elynx ui -b FOLDER"), "."),
      el("button", { class: "primary", onclick: () => openPicker() }, "Open folder…")));
    return;
  }
  const summary = await api(`/api/benchmarks/${b.folder}/summary`);
  if (!root.isConnected) return;
  const tests = summary.tests.map((t) => t.name);
  if (!tests.includes(b.test)) Object.assign(b, FRESH, { test: tests[0], tab: "chart" });
  saveState();

  // ---------------------------------------------------------------- folder and test list
  const folderSel = select("Benchmark folder", state.benchmarks.map((f) => ({ text: f.name, value: String(f.id) })), String(b.folder));
  folderSel.addEventListener("change", () => {
    state.bench = { ...state.bench, ...FRESH, folder: Number(folderSel.value), test: null };
    saveState();
    renderAll();
  });
  const testRows = summary.tests.map((t) => el("tr", { "aria-selected": t.name === b.test ? "true" : null },
    el("td", {}, el("a", { href: "#", onclick: (e) => {
      e.preventDefault();
      state.bench = { ...state.bench, ...FRESH, test: t.name, tab: "chart" };
      saveState();
      renderAll();
    } }, t.name)),
    el("td", {}, t.title),
    el("td", {}, t.created ? t.created.replace("T", " ") : "–"),
    el("td", {}, t.git ?? "–"),
    el("td", {}, Object.entries(t.datasets).map(([k, v]) => `${k}: ${v ?? "?"}`).join("; ")),
    el("td", {}, Object.entries(t.tables).map(([k, n]) => `${k} (${n})`).join(", ")),
  ));
  root.append(el("div", { class: "card" },
    el("div", { class: "panel-head" },
      el("h2", {}, summary.name),
      el("div", { class: "controls" }, state.benchmarks.length > 1 ? el("label", {}, "Folder", folderSel) : null,
        el("button", { type: "button", onclick: () => openPicker() }, "Open another…"))),
    el("p", { class: "hint" }, summary.path),
    el("table", { class: "tests" },
      el("thead", {}, el("tr", {}, ["Test", "What it measures", "Ran", "Code", "Datasets", "Tables (rows)"].map((h) => el("th", {}, h)))),
      el("tbody", {}, testRows))));

  // ---------------------------------------------------------------- one test
  const test = await api(`/api/benchmarks/${b.folder}/tests/${encodeURIComponent(b.test)}`);
  if (!root.isConnected) return;
  const tabs = [
    { name: "chart", title: "Chart" },
    ...test.views.map((v) => ({ name: "view:" + v.name, title: v.title, view: v })),
    { name: "report", title: "Report" },
    { name: "figures", title: `Figures (${test.figures.filter((f) => /\.(png|svg|jpe?g)$/i.test(f)).length})` },
    { name: "provenance", title: "How it was made" },
  ];
  if (!tabs.some((t) => t.name === b.tab)) b.tab = "chart";
  const body = el("div", { class: "tab-body" });
  const tabBar = el("div", { class: "tabs", role: "tablist", "aria-label": `${test.name} views` },
    tabs.map((t) => el("button", {
      type: "button", role: "tab", "aria-selected": t.name === b.tab ? "true" : "false",
      onclick: () => { b.tab = t.name; saveState(); renderAll(); },
    }, t.title)));
  root.append(el("div", { class: "card" }, el("h2", {}, `${test.name}`), tabBar, body));

  const fileUrl = (name) => `/api/benchmarks/${b.folder}/tests/${encodeURIComponent(test.name)}/files/${name.split("/").map(encodeURIComponent).join("/")}`;
  const tab = tabs.find((t) => t.name === b.tab);
  if (tab.name === "chart") await renderChart(body, ctx, test);
  else if (tab.view) {
    const mod = await import("/static/" + tab.view.module);
    if (!root.isConnected) return;
    await mod.render(body, { ...ctx, test, folder: b.folder, table: tab.view.table, desc: test.tables[tab.view.table] });
  } else if (tab.name === "report") {
    if (!test.report_html) body.append(el("p", { class: "missing" }, "This test has no report.md."));
    else {
      const div = el("div", { class: "report" });
      div.innerHTML = test.report_html; // made by markdown-it with raw HTML turned off
      for (const img of div.querySelectorAll("img")) {
        const src = img.getAttribute("src") || "";
        if (!/^[a-z]+:|^\//i.test(src)) img.src = fileUrl(src);
      }
      body.append(div);
    }
  } else if (tab.name === "figures") {
    const imgs = test.figures.filter((f) => /\.(png|svg|jpe?g)$/i.test(f));
    if (!imgs.length) body.append(el("p", { class: "missing" }, "No figures saved for this test."));
    body.append(el("div", { class: "gallery" }, imgs.map((f) => el("figure", {},
      el("a", { href: fileUrl("figures/" + f), target: "_blank", rel: "noopener" },
        el("img", { src: fileUrl("figures/" + f), alt: f, loading: "lazy" })),
      el("figcaption", {}, f)))));
  } else {
    const p = test.provenance;
    body.append(
      el("table", { class: "facts" }, el("tbody", {},
        el("tr", {}, el("th", {}, "Ran"), el("td", {}, p.created ?? "–")),
        el("tr", {}, el("th", {}, "Code (git)"), el("td", {}, p.git ?? "–")),
        Object.entries(p.datasets || {}).map(([k, d]) => el("tr", {}, el("th", {}, `Dataset: ${k}`),
          el("td", {}, `${d.genversion ?? "?"} — ${d.folder ?? ""}`, el("br"),
            el("span", { class: "hint" }, `A_DATASET.json sha256 ${(d.sha256 || "none").slice(0, 16)}`)))))),
      el("details", {}, el("summary", {}, "Settings used"), el("pre", {}, JSON.stringify(p.config ?? {}, null, 1))),
      Object.keys(test.other).length
        ? el("details", {}, el("summary", {}, "Other stored numbers"), el("pre", {}, JSON.stringify(test.other, null, 1)))
        : null);
  }
}

async function renderChart(body, ctx, test) {
  const { api, state, el, saveState, copyText, toast } = ctx;
  const b = state.bench;
  const tableNames = Object.keys(test.tables);
  if (!tableNames.length) {
    body.append(el("p", { class: "missing" }, "This test stores no tables; see its report."));
    return;
  }
  if (!tableNames.includes(b.table)) b.table = tableNames[0];
  const desc = test.tables[b.table];
  chooseDefaults(desc, b);
  saveState();
  const labelByName = Object.fromEntries(desc.labels.map((l) => [l.name, l]));
  const multi = desc.labels.filter((l) => l.values.length > 1).map((l) => l.name);
  const base = `/api/benchmarks/${b.folder}/tests/${encodeURIComponent(test.name)}/tables/${encodeURIComponent(b.table)}`;

  const tableSel = select("Table", tableNames.map((n) => ({ text: `${n} (${test.tables[n].rows} rows)`, value: n })), b.table);
  const metricSel = select("Metric", desc.metrics, b.metric);
  const groupSel = select("Group by", multi, b.group, { none: "(none)" });
  const colorable = desc.labels.filter((l) => l.values.length > 1 && l.values.length <= MAX_COLORS).map((l) => l.name);
  const colorSel = select("Colour by", colorable.filter((n) => n !== b.group), b.color, { none: "(none)" });
  const fixedBox = el("div", { class: "controls" });
  for (const [name, value] of Object.entries(b.fixed)) {
    const s = select(name, [{ text: "(average all)", value: "*" }, ...(labelByName[name]?.values ?? [])], value);
    s.addEventListener("change", () => { b.fixed[name] = s.value; saveState(); update(); });
    fixedBox.append(el("label", {}, name, s));
  }
  const reset = () => { saveState(); ctx.renderAll(); };
  tableSel.addEventListener("change", () => { Object.assign(b, FRESH, { table: tableSel.value }); reset(); });
  metricSel.addEventListener("change", () => { b.metric = metricSel.value; saveState(); update(); });
  groupSel.addEventListener("change", () => { b.group = groupSel.value || null; if (b.color === b.group) b.color = null; reset(); });
  colorSel.addEventListener("change", () => { b.color = colorSel.value || null; b.colorNone = !b.color; reset(); });

  const view = () => ({ metric: b.metric, group: b.group, color: b.color, fixed: b.fixed });
  const status = el("p", { class: "status", role: "status" });
  const plotDiv = el("div", { class: "plot bench", id: "bench-plot" });
  const tableDiv = el("div", { class: "bench-table" });
  const tools = el("div", { class: "controls toolbar" },
    el("button", { type: "button", onclick: async () => {
      copyText(await api(base + "/code", { method: "POST", body: view() }), "Python copied: it makes this table from results.json");
    } }, "Copy as code"),
    el("button", { type: "button", title: "A LaTeX tabular (booktabs) of the table below; nothing is saved", onclick: async () => {
      copyText(await api(base + "/latex", { method: "POST", body: view() }), "LaTeX table copied (needs \\usepackage{booktabs})");
    } }, "Copy as LaTeX table"),
    el("button", { type: "button", title: "The table and a macro for every number, as files for a paper", onclick: async () => {
      const { exportDialog } = await import("./export.js");
      exportDialog(ctx, { kind: "bench", benchmarks: b.folder, test: b.test, table: b.table, bench: view() }, `${b.test} ${b.table}`);
    } }, "Export for a paper…"),
    el("span", { class: "hint" }, "Save the chart:"),
    el("button", { type: "button", onclick: () => Plotly.downloadImage(plotDiv, { format: "png", filename: `${test.name}_${b.metric}`, scale: 2 }) }, "PNG"),
    el("button", { type: "button", onclick: () => Plotly.downloadImage(plotDiv, { format: "svg", filename: `${test.name}_${b.metric}` }) }, "SVG"));
  body.append(
    el("div", { class: "controls" }, el("label", {}, "Table", tableSel), el("label", {}, "Metric", metricSel),
      el("label", {}, "Group by", groupSel), el("label", {}, "Colour by", colorSel)),
    Object.keys(b.fixed).length ? el("p", { class: "hint" }, "Other labels: each is fixed to one value, so different settings are never mixed. Pick “(average all)” to average over a label on purpose.") : null,
    fixedBox, tools, status, plotDiv, tableDiv);

  let sortKey = null, sortDir = 1;
  async function update() {
    status.textContent = "Loading…";
    let cells;
    try {
      cells = await api(base + "/aggregate", { method: "POST", body: view() });
    } catch (e) { status.textContent = "Error: " + e.message; return; }
    if (!body.isConnected) return; // the page moved on while this chart loaded
    if (!cells.length) {
      status.textContent = "No rows match these choices.";
      Plotly.purge(plotDiv);
      tableDiv.replaceChildren();
      return;
    }
    const nMax = Math.max(...cells.map((c) => c.n)), nMin = Math.min(...cells.map((c) => c.n));
    status.textContent = (nMax > 1
      ? `Each bar is the mean of ${nMin === nMax ? nMax : `${nMin}–${nMax}`} rows (usually seeds); the line shows the lowest to highest.`
      : "One row per bar.") + " Hover for the numbers.";
    // colours follow the label's values in their order in the whole table, never this view's
    const colorValues = b.color ? labelByName[b.color]?.values ?? [] : [""];
    const groupValues = b.group ? labelByName[b.group]?.values ?? [] : [""];
    const traces = colorValues.filter((cv) => cells.some((c) => c.color === cv)).map((cv) => {
      const cs = groupValues.map((g) => cells.find((c) => c.group === g && c.color === cv)).filter(Boolean);
      return {
        type: "bar", name: cv || b.metric, x: cs.map((c) => c.group || b.metric), y: cs.map((c) => c.mean),
        error_y: { type: "data", symmetric: false, array: cs.map((c) => c.max - c.mean), arrayminus: cs.map((c) => c.mean - c.min),
          visible: nMax > 1, thickness: 1.5, width: 3 },
        marker: { color: categoryColor(cv, colorValues), line: { width: 0 } },
        customdata: cs.map((c) => [c.min, c.max, c.n]),
        hovertemplate: `${b.group ? `${b.group}: %{x}<br>` : ""}${b.color ? `${b.color}: ${cv}<br>` : ""}` +
          `${b.metric}: %{y:.4g}<br>lowest %{customdata[0]:.4g}, highest %{customdata[1]:.4g}<br>%{customdata[2]} rows<extra></extra>`,
      };
    });
    const layout = plotLayout({
      barmode: "group", bargap: 0.25, bargroupgap: 0.08, showlegend: Boolean(b.color),
      legend: { title: { text: b.color || "" } },
      xaxis: { title: { text: b.group || "" }, gridcolor: GRID, type: "category" },
      yaxis: { title: { text: b.metric }, gridcolor: GRID, rangemode: "tozero" },
    });
    await Plotly.react(plotDiv, traces, layout, PLOT_CONFIG);
    drawTable(cells);
  }

  function drawTable(cells) {
    const cols = [
      ...(b.group ? [{ key: "group", title: b.group }] : []),
      ...(b.color ? [{ key: "color", title: b.color }] : []),
      { key: "mean", title: `${b.metric} (mean)`, num: true },
      { key: "min", title: "lowest", num: true },
      { key: "max", title: "highest", num: true },
      { key: "n", title: "rows", num: true },
    ];
    const rows = [...cells];
    if (sortKey) rows.sort((p, q) => (p[sortKey] > q[sortKey] ? 1 : p[sortKey] < q[sortKey] ? -1 : 0) * sortDir);
    tableDiv.replaceChildren(el("table", { class: "sortable" },
      el("thead", {}, el("tr", {}, cols.map((c) => el("th", {
        "aria-sort": sortKey === c.key ? (sortDir > 0 ? "ascending" : "descending") : null,
      }, el("button", { type: "button", class: "linklike", onclick: () => {
        sortDir = sortKey === c.key ? -sortDir : (c.num ? -1 : 1);
        sortKey = c.key;
        drawTable(cells);
      } }, c.title))))),
      el("tbody", {}, rows.map((r) => el("tr", {}, cols.map((c) => el("td", { class: c.num ? "num" : null },
        c.key === "n" ? String(r.n) : c.num ? fmt(r[c.key]) : r[c.key])))))));
  }

  if (!b.metric) { toast("This table has no numbers to plot"); return; }
  await update();
}
