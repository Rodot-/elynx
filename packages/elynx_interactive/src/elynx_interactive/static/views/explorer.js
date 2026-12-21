// Explorer: every object as a point (sky map, or any column against any other), coloured by a
// column, with filters, hover summaries, click-to-open and box/lasso filters. Big datasets are
// sampled on the server (each class keeps its share) with a density layer underneath.
// Filters (#154) can be on, faded (failing objects drawn faded) or off; missing values of the
// plotted columns are hidden by automatic missing(COLUMN) filters; computed columns are made
// from others with a small builder and evaluated on the server (viewdata.py).

import { CATEGORICAL, OTHER, SEQUENTIAL, categoryColor, plotLayout, PLOT_CONFIG, TEXT2, GRID } from "../colors.js";

const STATES = ["on", "faded", "off"];

// a short, stable id for a drawn region: 8 hex characters of a 32-bit FNV-1a hash
function hash8(text) {
  let h = 0x811c9dc5;
  for (let i = 0; i < text.length; i++) { h ^= text.charCodeAt(i); h = Math.imul(h, 0x01000193) >>> 0; }
  return h.toString(16).padStart(8, "0");
}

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

export function describeFilter(f) {
  if (f.kind === "missing") return `missing(${f.column})`;
  if (f.kind === "region") return `${f.shape}(${f.x === "SKY" ? "sky" : `${f.x}, ${f.y ?? "-"}`}, ${f.id})`;
  if (f.values) return `${f.column} is ${f.values.join(" or ")}`;
  const parts = [];
  if (f.min !== null && f.min !== undefined) parts.push(`≥ ${f.min}`);
  if (f.max !== null && f.max !== undefined) parts.push(`≤ ${f.max}`);
  return `${f.column} ${parts.join(" and ")}`;
}

export async function render(root, ctx) {
  const { api, state, el, saveState, copyText, download, toast } = ctx;
  const v = state.view;
  v.filters = v.filters || [];
  v.computed = v.computed || [];
  const [base, uiSet, ops] = await Promise.all([api(`/api/datasets/${state.dataset}/columns`),
    api("/api/settings/ui"), api("/api/explorer/operators")]);
  let extra = [];
  if (v.computed.length) {
    try {
      extra = await api("/api/explorer/computed", { method: "POST", body: { dataset: state.dataset, computed: v.computed } });
    } catch (e) {
      toast(`Computed columns dropped: ${e.message}`);
      v.computed = [];
      saveState();
    }
  }
  const columns = [...base, ...extra];
  const colByName = Object.fromEntries(columns.map((c) => [c.name, c]));

  const xSel = columnSelect(columns, v.x, { sky: true, numericOnly: true, label: "x axis" });
  const ySel = columnSelect(columns, v.y, { allowNone: true, numericOnly: true, label: "y axis" });
  const cSel = columnSelect(columns, v.color, { allowNone: true, label: "Colour by" });
  ySel.disabled = v.x === "SKY";
  const status = el("p", { class: "status", role: "status" });
  const filtersBox = el("div", { class: "filters", "aria-label": "Filters" });
  const plotDiv = el("div", { class: "plot", id: "explorer-plot" });
  const selBar = el("div", { class: "controls selbar", hidden: true });
  const computedBox = el("div", { class: "filters computed", "aria-label": "Computed columns" });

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
    v.filters = [...v.filters, { ...f, state: "on" }];
    fA.value = ""; fB.value = "";
    saveState();
    update();
  } }, "Add filter");
  fCol.addEventListener("change", () => { fB.hidden = colByName[fCol.value]?.type === "text"; });
  fB.hidden = colByName[fCol.value]?.type === "text";

  // missing(COLUMN) filters for the plotted columns that have missing values, unless removed
  function autoFilters() {
    const plotted = [v.x, v.y, v.color].filter((c, i, a) => c && c !== "SKY" && a.indexOf(c) === i);
    v.filters = v.filters.filter((f) => !f.auto || plotted.includes(f.column));
    if (!uiSet.auto_filter_missing) { v.filters = v.filters.filter((f) => !f.auto); return; }
    for (const c of plotted) {
      if (!colByName[c]?.missing?.length || (v.noAuto || []).includes(c)) continue;
      if (v.filters.some((f) => f.kind === "missing" && f.column === c)) continue;
      v.filters.push({ kind: "missing", column: c, auto: true, state: "on" });
    }
  }

  function drawFilters() {
    filtersBox.replaceChildren(...v.filters.map((f, i) => {
      const st = f.state || "on";
      const text = describeFilter(f);
      return el("span", { class: `chip state-${st}`, title: f.auto ? "Added automatically: hides missing values (fillers such as -999)" : "" },
        el("button", { type: "button", class: "state", "aria-label": `Filter ${text}: ${st}. Change`, title: "on: hide objects that fail; faded: draw them faded; off: ignore", onclick: () => {
          f.state = STATES[(STATES.indexOf(st) + 1) % STATES.length];
          saveState();
          update();
        } }, st), " ", f.auto ? el("em", {}, text) : text,
        el("button", { type: "button", "aria-label": `Remove filter ${text}`, onclick: () => {
          if (f.auto) v.noAuto = [...(v.noAuto || []), f.column];
          v.filters.splice(i, 1);
          saveState();
          update();
        } }, "×"));
    }));
    computedBox.replaceChildren(...(v.computed.length ? [el("span", { class: "hint" }, "New columns:")] : []),
      ...v.computed.map((c, i) => el("span", { class: "chip" }, el("strong", {}, c.name), ` = ${colByName[c.name]?.computed ?? ""}`,
        el("button", { type: "button", "aria-label": `Remove column ${c.name}`, onclick: () => {
          const users = [v.x, v.y, v.color, ...v.filters.map((f) => f.column ?? f.x), ...v.filters.map((f) => f.y),
            ...v.computed.filter((d) => d !== c).flatMap((d) => [d.a, d.b, d.c])];
          if (users.includes(c.name)) { toast(`${c.name} is still used (axis, colour, filter or another column)`); return; }
          v.computed.splice(i, 1);
          saveState();
          ctx.renderAll();
        } }, "×"))));
  }

  // ---------------------------------------------------------------- computed columns
  async function newColumnDialog() {
    const named = columns.filter((c) => c.name !== "SKY");
    const pick = (label, allowNumber = true) => {
      const sel = columnSelect(named, null, { label });
      if (allowNumber) sel.prepend(new Option("a number…", "#"));
      const num = el("input", { type: "number", step: "any", "aria-label": `${label} number`, size: 8, hidden: true });
      const text = el("input", { type: "text", "aria-label": `${label} text`, size: 10, hidden: true, placeholder: "text" });
      sel.value = named.find((c) => c.type === "number")?.name ?? "";
      const box = el("span", { class: "operand" }, sel, num, text);
      return { box, sel, num, text, value() {
        if (sel.value === "#") return num.value === "" ? null : Number(num.value);
        return sel.value;
      } };
    };
    const name = el("input", { type: "text", "aria-label": "New column name", placeholder: "color_gr", size: 14, spellcheck: "false" });
    const op = el("select", { "aria-label": "Operation" }, ops.map((o) => new Option(o.text, o.op)));
    const a = pick("a"), b = pick("b"), c = pick("c");
    const err = el("p", { class: "error", role: "alert" });
    const sync = () => {
      const n = ops.find((o) => o.op === op.value)?.args ?? 2;
      b.box.hidden = n < 2; c.box.hidden = n < 3;
      for (const o of [a, b, c]) o.num.hidden = o.sel.value !== "#";
      // MODEL = "TDE": a text column compared with a text value
      // Text columns only work as a in = and ≠: offer them only there.
      const textOps = ["==", "!="].includes(op.value);
      for (const o of [a, b, c]) {
        for (const opt of o.sel.options) opt.disabled = colByName[opt.value]?.type === "text" && !(o === a && textOps);
        if (o.sel.selectedOptions[0]?.disabled) o.sel.value = named.find((x) => x.type !== "text")?.name ?? "#";
      }
      const textCmp = textOps && colByName[a.sel.value]?.type === "text";
      b.text.hidden = !textCmp; b.sel.hidden = textCmp; b.num.hidden = textCmp || b.sel.value !== "#";
    };
    for (const s of [op, a.sel, b.sel, c.sel]) s.addEventListener("change", sync);
    sync();
    const d = el("dialog", { class: "newcol", "aria-label": "New column" },
      el("h2", {}, "New column"),
      el("p", { class: "hint" }, "Made from other columns, for every object. Missing values (NaN, -999 or -9 fillers) stay missing. It can be used for the axes, the colour and filters; it lives in this view (and its link) and is not written to the dataset."),
      el("div", { class: "controls" }, el("label", {}, "Name", name), el("label", {}, "a", a.box), el("label", {}, "Operation", op),
        el("label", {}, "b", b.box), el("label", {}, "c", c.box)),
      err,
      el("div", { class: "actions" },
        el("button", { type: "button", class: "primary", onclick: async () => {
          const n = ops.find((o) => o.op === op.value).args;
          const spec = { name: name.value.trim(), op: op.value, a: a.value() };
          if (n >= 2) spec.b = b.sel.hidden ? b.text.value : b.value();
          if (n >= 3) spec.c = c.value();
          try {
            await api("/api/explorer/computed", { method: "POST", body: { dataset: state.dataset, computed: [...v.computed, spec] } });
          } catch (e) { err.textContent = e.message; return; }
          v.computed.push(spec);
          d.close(); d.remove();
          saveState();
          ctx.renderAll();
        } }, "Add column"),
        el("button", { type: "button", onclick: () => { d.close(); d.remove(); } }, "Cancel")));
    document.body.append(d);
    d.showModal();
    name.focus();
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
  const tableBtn = el("button", { type: "button", title: "Chosen columns of the objects shown, as CSV, Parquet, FITS or ECSV", onclick: async () => {
    const { tableExportDialog } = await import("./tableexport.js");
    tableExportDialog(ctx, { view: v, columns });
  } }, "Export table…");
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
    el("div", { class: "controls toolbar" }, codeBtn, paperBtn, tableBtn, el("span", { class: "hint" }, "Save the plot:"), pngBtn, svgBtn, htmlBtn),
    el("div", { class: "controls" }, el("label", {}, "Filter", fCol), fA, fB, addFilter,
      el("button", { type: "button", title: "A column made from others, for example a colour (MAG_g - MAG_r)", onclick: newColumnDialog }, "New column…")),
    filtersBox, computedBox, status, plotDiv, selBar));

  for (const [s, key] of [[xSel, "x"], [ySel, "y"], [cSel, "color"]]) {
    s.addEventListener("change", () => {
      v[key] = s.value || null;
      ySel.disabled = v.x === "SKY";
      saveState();
      update();
    });
  }

  // ---------------------------------------------------------------- the objects that pass the filters
  async function shownIds() {
    return (await api(`/api/datasets/${state.dataset}/ids`, { method: "POST", body: v })).snids;
  }

  function showSelection(n) {
    const active = v.filters.some((f) => (f.state || "on") !== "off" && !f.auto);
    if (!active) { selBar.hidden = true; return; }
    selBar.hidden = false;
    const label = `${n.toLocaleString()} objects that pass the filters`;
    const regions = v.filters.filter((f) => f.kind === "region");
    selBar.replaceChildren(
      el("strong", {}, `${n.toLocaleString()} pass the filters`),
      el("button", { type: "button", onclick: async () => download("selection_ids.txt", (await shownIds()).join("\n") + "\n") }, "Download ids"),
      el("button", { type: "button", onclick: async () => (await import("./tableexport.js")).tableExportDialog(ctx, { view: v, columns }) }, "Export table…"),
      el("button", { type: "button", onclick: async () => (await import("./dataexport.js")).dataExportDialog(ctx, { snids: await shownIds(), label }) }, "Export data…"),
      el("button", { type: "button", title: "A LaTeX table of the first 200 of these objects", onclick: async () => {
        const { exportDialog } = await import("./export.js");
        const cols = ["SNID", "MODEL", "REDSHIFT_FINAL", ...[v.x, v.y].filter((c) => c && c !== "SKY" && !colByName[c]?.computed && !["SNID", "MODEL", "REDSHIFT_FINAL"].includes(c))];
        exportDialog(ctx, { kind: "columns", dataset: state.dataset, snids: (await shownIds()).slice(0, 200), columns: cols }, "filtered objects");
      } }, "Table for a paper…"),
      regions.length ? el("button", { type: "button", onclick: () => {
        v.filters = v.filters.filter((f) => f.kind !== "region");
        saveState();
        update();
      } }, regions.length > 1 ? "Remove box/lasso filters" : "Remove the box/lasso filter") : null,
    );
  }

  // ---------------------------------------------------------------- the plot
  async function update() {
    autoFilters();
    drawFilters();
    status.textContent = "Loading…";
    let p;
    try {
      p = await api(`/api/datasets/${state.dataset}/points`, { method: "POST", body: v });
    } catch (e) { status.textContent = "Error: " + e.message; return; }
    const sampled = p.n_shown < p.n_total;
    status.textContent = `${p.n_total.toLocaleString()} objects` +
      (sampled ? ` (showing a sample of ${p.n_shown.toLocaleString()}, each class keeps its share; shading shows all)` : "") +
      (p.faded.n_total ? `, and ${p.faded.n_total.toLocaleString()} faded (they fail a faded filter)` : "") +
      ". Hover for a summary, click to open, drag to zoom; box or lasso in the toolbar makes a filter.";
    showSelection(p.n_total);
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
    if (p.faded.x.length) {
      traces.push({ type: "scattergl", mode: "markers", name: "faded", x: p.faded.x, y: p.faded.y,
        hoverinfo: "skip", marker: { size: 3, color: OTHER, opacity: 0.25 } });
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
    // a box or lasso becomes a filter on every object (not only the plotted sample)
    plotDiv.on("plotly_selected", (ev) => {
      let shape, points;
      if (ev?.lassoPoints) { shape = "lasso"; points = ev.lassoPoints.x.map((x, i) => [x, ev.lassoPoints.y[i]]); }
      else if (ev?.range) { shape = "box"; points = [[ev.range.x[0], ev.range.y[0]], [ev.range.x[1], ev.range.y[1]]]; }
      else return;
      const f = { kind: "region", shape, x: v.x, y: v.x === "SKY" ? null : v.y, points, state: "on" };
      f.id = hash8(JSON.stringify([f.x, f.y, points]));
      v.filters.push(f);
      saveState();
      update();
    });
  }

  await update();
}
