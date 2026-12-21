// Explorer: every object as a point (sky map, or any column against any other), coloured by a
// column, with filters, hover summaries, click-to-open and box/lasso selection. Big datasets are
// sampled on the server (each class keeps its share) with a density layer underneath.

import { CATEGORICAL, OTHER, SEQUENTIAL, categoryColor, plotLayout, PLOT_CONFIG, TEXT2, GRID } from "../colors.js";

let selection = [];

function columnSelect(columns, value, { allowNone = false, sky = false, numericOnly = false, label }) {
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", label);
  if (sky) sel.append(new Option("Sky map (RA, Dec)", "SKY"));
  if (allowNone) sel.append(new Option("(none)", ""));
  for (const c of columns) {
    if (numericOnly && c.type !== "number") continue;
    const text = c.label !== c.name ? `${c.label} (${c.name})` : c.name;
    sel.append(new Option(c.unit ? `${text} [${c.unit}]` : text, c.name));
  }
  sel.value = value ?? "";
  return sel;
}

function describeFilter(f) {
  if (f.values) return `${f.column} is ${f.values.join(" or ")}`;
  const parts = [];
  if (f.min !== null && f.min !== undefined) parts.push(`≥ ${f.min}`);
  if (f.max !== null && f.max !== undefined) parts.push(`≤ ${f.max}`);
  return `${f.column} ${parts.join(" and ")}`;
}

export async function render(root, ctx) {
  const { api, state, el, saveState, copyText, download, toast } = ctx;
  const v = state.view;
  const columns = await api(`/api/datasets/${state.dataset}/columns`);
  const colByName = Object.fromEntries(columns.map((c) => [c.name, c]));

  const xSel = columnSelect(columns, v.x, { sky: true, numericOnly: true, label: "x axis" });
  const ySel = columnSelect(columns, v.y, { allowNone: true, numericOnly: true, label: "y axis" });
  const cSel = columnSelect(columns, v.color, { allowNone: true, label: "Colour by" });
  ySel.disabled = v.x === "SKY";
  const status = el("p", { class: "status", role: "status" });
  const filtersBox = el("div", { class: "filters", "aria-label": "Filters" });
  const plotDiv = el("div", { class: "plot", id: "explorer-plot" });
  const selBar = el("div", { class: "controls", hidden: true });

  // ---------------------------------------------------------------- filters
  const fCol = columnSelect(columns, "GROUP", { label: "Filter column" });
  const fA = el("input", { type: "text", placeholder: "min, or values a,b", "aria-label": "Filter min or values", size: 14 });
  const fB = el("input", { type: "text", placeholder: "max", "aria-label": "Filter max", size: 8 });
  const addFilter = el("button", { type: "button", onclick: () => {
    const c = fCol.value;
    const isText = colByName[c]?.type === "text";
    let f;
    if (isText) {
      const values = fA.value.split(",").map((s) => s.trim()).filter(Boolean);
      if (!values.length) { toast("Give one or more values, separated by commas"); return; }
      f = { column: c, values };
    } else {
      const min = fA.value.trim() === "" ? null : Number(fA.value);
      const max = fB.value.trim() === "" ? null : Number(fB.value);
      if ((min === null && max === null) || Number.isNaN(min) || Number.isNaN(max)) {
        toast("Give a number for min and/or max");
        return;
      }
      f = { column: c, min, max };
    }
    v.filters = [...(v.filters || []), f];
    fA.value = ""; fB.value = "";
    saveState();
    update();
  } }, "Add filter");
  fCol.addEventListener("change", () => { fB.hidden = colByName[fCol.value]?.type === "text"; });
  fB.hidden = colByName[fCol.value]?.type === "text";

  function drawFilters() {
    filtersBox.replaceChildren(...(v.filters || []).map((f, i) => el("span", { class: "chip" }, describeFilter(f),
      el("button", { type: "button", "aria-label": `Remove filter ${describeFilter(f)}`, onclick: () => {
        v.filters.splice(i, 1);
        saveState();
        update();
      } }, "×"))));
  }

  // ---------------------------------------------------------------- tools
  const codeBtn = el("button", { type: "button", onclick: async () => {
    const code = await api(`/api/datasets/${state.dataset}/code`, { method: "POST", body: v });
    copyText(code, "Python copied: it makes this plot with elynx_data");
  } }, "Copy as code");
  const paperBtn = el("button", { type: "button", title: "This plot as a PDF figure with a LaTeX figure block", onclick: async () => {
    const { exportDialog } = await import("./export.js");
    exportDialog(ctx, { kind: "figure", dataset: state.dataset, view: v }, "this plot");
  } }, "Export for a paper…");
  const pngBtn = el("button", { type: "button", onclick: () => Plotly.downloadImage(plotDiv, { format: "png", filename: "elynx_view", scale: 2 }) }, "PNG");
  const svgBtn = el("button", { type: "button", onclick: () => Plotly.downloadImage(plotDiv, { format: "svg", filename: "elynx_view" }) }, "SVG");
  const htmlBtn = el("button", { type: "button", title: "One HTML file with the plot, which works offline", onclick: async () => {
    const lib = await (await fetch("/static/vendor/plotly-4.3.1.min.js")).text();
    const fig = { data: plotDiv.data, layout: plotDiv.layout };
    const html = `<!DOCTYPE html><html><head><meta charset="utf-8"><title>elynx view</title>` +
      `<script>${lib}<\/script></head><body><div id="p" style="width:100%;height:95vh"></div>` +
      `<script>Plotly.newPlot("p", ${JSON.stringify(fig.data)}, ${JSON.stringify(fig.layout)});<\/script>` +
      `<!-- elynx view: ${JSON.stringify(v).replace(/--/g, "- -")} --></body></html>`;
    download("elynx_view.html", html, "text/html");
  } }, "Standalone HTML");

  root.append(el("div", { class: "card" },
    el("div", { class: "controls" },
      el("label", {}, "x axis", xSel), el("label", {}, "y axis", ySel), el("label", {}, "Colour by", cSel)),
    el("div", { class: "controls toolbar" }, codeBtn, paperBtn, el("span", { class: "hint" }, "Save the plot:"), pngBtn, svgBtn, htmlBtn),
    el("div", { class: "controls" }, el("label", {}, "Filter", fCol), fA, fB, addFilter),
    filtersBox, status, plotDiv, selBar));

  for (const [s, key] of [[xSel, "x"], [ySel, "y"], [cSel, "color"]]) {
    s.addEventListener("change", () => {
      v[key] = s.value || null;
      ySel.disabled = v.x === "SKY";
      saveState();
      update();
    });
  }

  // ---------------------------------------------------------------- selection and exports
  function showSelection() {
    if (!selection.length) { selBar.hidden = true; return; }
    selBar.hidden = false;
    selBar.replaceChildren(
      el("strong", {}, `${selection.length.toLocaleString()} selected`),
      el("button", { type: "button", onclick: () => download("selection_ids.txt", selection.map((p) => p.snid).join("\n") + "\n") }, "Download ids"),
      el("button", { type: "button", onclick: showExports }, "How to export…"),
      el("button", { type: "button", title: "A LaTeX table of the first 200 selected objects", onclick: async () => {
        const { exportDialog } = await import("./export.js");
        const cols = ["SNID", "MODEL", "REDSHIFT_FINAL", ...[v.x, v.y].filter((c) => c && c !== "SKY" && !["SNID", "MODEL", "REDSHIFT_FINAL"].includes(c))];
        exportDialog(ctx, { kind: "columns", dataset: state.dataset, snids: selection.slice(0, 200).map((p) => p.snid), columns: cols }, "selected objects");
      } }, "Table for a paper…"),
      el("button", { type: "button", onclick: () => { selection = []; Plotly.restyle(plotDiv, { selectedpoints: [null] }); showSelection(); } }, "Clear"),
    );
  }

  async function showExports() {
    const cmds = await api(`/api/datasets/${state.dataset}/export_commands`, { method: "POST", body: { ids_file: "selection_ids.txt" } });
    const d = el("dialog", { "aria-label": "Export the selection" },
      el("h2", {}, "Export the selection"),
      el("p", { class: "hint" }, "Download the ids, then run these in a terminal. First make a dataset of only the selection; every other export works on that folder. Starting them from this page comes in a later step."),
      el("ol", {}, cmds.map((c) => el("li", {}, el("strong", {}, c.title),
        c.needs ? el("span", { class: "hint" }, ` (needs ${c.needs})`) : null,
        c.note ? el("div", { class: "hint" }, c.note) : null,
        el("pre", {}, c.command),
        el("button", { type: "button", onclick: () => copyText(c.command, "Command copied") }, "Copy")))),
      el("div", { class: "actions" }, el("button", { type: "button", onclick: () => d.close() }, "Close")));
    document.body.append(d);
    d.addEventListener("close", () => d.remove());
    d.showModal();
  }

  // ---------------------------------------------------------------- the plot
  async function update() {
    drawFilters();
    selection = [];
    showSelection();
    status.textContent = "Loading…";
    let p;
    try {
      p = await api(`/api/datasets/${state.dataset}/points`, { method: "POST", body: v });
    } catch (e) { status.textContent = "Error: " + e.message; return; }
    const sampled = p.n_shown < p.n_total;
    status.textContent = `${p.n_total.toLocaleString()} objects` +
      (sampled ? ` (showing a sample of ${p.n_shown.toLocaleString()}, each class keeps its share; shading shows all)` : "") +
      ". Hover for a summary, click to open, drag to zoom; box or lasso in the toolbar to select.";
    const title = (name) => {
      const c = colByName[name];
      if (!c) return name || "";
      return c.unit ? `${c.label} [${c.unit}]` : c.label;
    };
    const traces = [];
    const sky = v.x === "SKY";
    if (sky) {
      for (const g of p.graticule) {
        traces.push({ x: g.x, y: g.y, mode: "lines", line: { color: GRID, width: 1 }, hoverinfo: "skip", showlegend: false, type: "scattergl" });
      }
    }
    if (p.density) {
      traces.push({ type: "heatmap", x: p.density.x, y: p.density.y, z: p.density.z, showscale: false,
        colorscale: [[0, "rgba(0,0,0,0)"], [1, TEXT2]], opacity: 0.35, hoverinfo: "skip", zsmooth: "best" });
    }
    const hover = (i) => {
      const lines = [`<b>${p.model[i]}</b> ${p.snid[i]}`];
      if (sky) lines.push(`RA ${p.ra[i]?.toFixed(3)}, Dec ${p.dec[i]?.toFixed(3)}`);
      else lines.push(`${v.x}: ${p.x[i]}`, v.y ? `${v.y}: ${p.y[i]}` : "");
      if (v.color && v.color !== "MODEL") lines.push(`${v.color}: ${p.color[i]}`);
      return lines.filter(Boolean).join("<br>");
    };
    const pointTraces = [];
    if (v.color && p.color_type === "text") {
      const groups = new Map();
      p.color.forEach((c, i) => { if (!groups.has(c)) groups.set(c, []); groups.get(c).push(i); });
      const order = [...p.categories.filter((c) => groups.has(c)), ...(groups.has("Other") ? ["Other"] : [])];
      for (const c of order) {
        const idx = groups.get(c);
        pointTraces.push({ type: "scattergl", mode: "markers", name: c,
          x: idx.map((i) => p.x[i]), y: idx.map((i) => p.y[i]),
          customdata: idx, text: idx.map(hover), hovertemplate: "%{text}<extra></extra>",
          marker: { size: 4, color: c === "Other" ? OTHER : categoryColor(c, p.categories), opacity: 0.8 } });
      }
    } else {
      const idx = p.x.map((_, i) => i);
      pointTraces.push({ type: "scattergl", mode: "markers", name: v.color || "objects", customdata: idx,
        x: p.x, y: p.y, text: idx.map(hover), hovertemplate: "%{text}<extra></extra>",
        marker: v.color ? { size: 4, color: p.color, colorscale: SEQUENTIAL, showscale: true,
          colorbar: { title: { text: title(v.color) } } } : { size: 4, color: CATEGORICAL[0] } });
    }
    const first = traces.length;
    traces.push(...pointTraces);
    const xTitle = sky ? "" : title(v.x);
    const yTitle = sky || !v.y ? "" : title(v.y);
    const layout = plotLayout({
      dragmode: "zoom", showlegend: p.color_type === "text" || !v.color,
      legend: { title: { text: v.color ? title(v.color) : "" }, itemsizing: "constant" },
      xaxis: sky ? { visible: false, scaleanchor: "y" } : { title: { text: xTitle }, gridcolor: GRID },
      yaxis: sky ? { visible: false } : { title: { text: yTitle }, gridcolor: GRID },
    });
    await Plotly.react(plotDiv, traces, layout, { ...PLOT_CONFIG, modeBarButtonsToAdd: ["select2d", "lasso2d"] });
    plotDiv.removeAllListeners?.("plotly_click");
    plotDiv.removeAllListeners?.("plotly_selected");
    plotDiv.on("plotly_click", (ev) => {
      const pt = ev.points.find((q) => q.curveNumber >= first && q.customdata !== undefined);
      if (pt) ctx.openObject(p.snid[pt.customdata]);
    });
    plotDiv.on("plotly_selected", (ev) => {
      selection = (ev?.points || []).filter((q) => q.customdata !== undefined)
        .map((q) => ({ snid: p.snid[q.customdata], model: p.model[q.customdata] }));
      showSelection();
    });
  }

  await update();
}
