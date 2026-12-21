// Object panel: one object's light curves (with the noiseless truth), spectra, host spectrum,
// host images, and every HEAD value. Products come as a typed list from the server, and each
// type has its own viewer below, so new kinds of products only need a new viewer.

import { bandColor, bandSymbol, plotLayout, PLOT_CONFIG, TEXT2, CATEGORICAL } from "../colors.js";

const ZP = 27.5;

function lightCurves(o, ctx, surveys) {
  const { el } = ctx;
  const box = el("div");
  for (const survey of surveys) {
    const bands = o.light_curves[survey];
    const pivots = o.bands[survey] || {};
    const names = Object.keys(bands).sort((a, b) => (pivots[a] ?? 1e9) - (pivots[b] ?? 1e9));
    const traces = [];
    names.forEach((b, k) => {
      const d = bands[b];
      const color = bandColor(pivots[b]);
      const det = d.detected.map((x, i) => (x ? i : -1)).filter((i) => i >= 0);
      const non = d.detected.map((x, i) => (!x ? i : -1)).filter((i) => i >= 0);
      const pick = (arr, idx) => idx.map((i) => arr[i]);
      const hover = `${survey} ${b}<br>MJD %{x:.2f}<br>flux %{y:.1f} ± %{error_y.array:.1f}<extra></extra>`;
      traces.push({ type: "scatter", mode: "markers", name: `${b} detected`, legendgroup: b, x: pick(d.mjd, det), y: pick(d.flux, det),
        error_y: { type: "data", array: pick(d.err, det), color, thickness: 1, width: 0 },
        marker: { color, size: 6, symbol: bandSymbol(k) }, hovertemplate: hover });
      if (non.length) {
        traces.push({ type: "scatter", mode: "markers", name: `${b} not detected`, legendgroup: b, x: pick(d.mjd, non), y: pick(d.flux, non),
          error_y: { type: "data", array: pick(d.err, non), color, thickness: 1, width: 0 },
          marker: { color, size: 6, symbol: bandSymbol(k) + "-open", line: { color, width: 1 } }, hovertemplate: hover, visible: "legendonly" });
      }
      const t = o.truth?.[survey]?.[b];
      if (t) {
        traces.push({ type: "scatter", mode: "lines", name: `${b} true`, legendgroup: b, x: t.mjd, y: t.flux,
          line: { color, width: 2 }, hoverinfo: "skip", showlegend: false });
      }
    });
    const div = el("div", { class: "plot small" });
    box.append(el("h4", {}, `${survey}`, el("span", { class: "hint" }, " — filled: detected; open (hidden, click legend): not detected; line: noiseless truth")), div);
    requestAnimationFrame(() => Plotly.newPlot(div, traces, plotLayout({
      xaxis: { title: { text: "MJD" } }, yaxis: { title: { text: `flux (FLUXCAL, zero point ${ZP})` } },
      legend: { orientation: "h", y: -0.3 },
    }), PLOT_CONFIG));
  }
  return box;
}

function spectrumPlot(o, ctx) {
  const { el } = ctx;
  const box = el("div");
  o.spectra.forEach((s, k) => {
    const div = el("div", { class: "plot small" });
    box.append(el("h4", {}, `${s.instrument} spectrum, MJD ${s.mjd?.toFixed(2)}`), div);
    const traces = [
      { type: "scatter", mode: "lines", name: "observed", x: s.wave, y: s.flux, line: { color: CATEGORICAL[0], width: 1 } },
    ];
    if (s.true?.length) traces.push({ type: "scatter", mode: "lines", name: "noiseless (transient)", x: s.wave, y: s.true, line: { color: CATEGORICAL[1], width: 2 } });
    if (s.host?.length) traces.push({ type: "scatter", mode: "lines", name: "host light in fibre", x: s.wave, y: s.host, line: { color: TEXT2, width: 1, dash: "dot" } });
    requestAnimationFrame(() => Plotly.newPlot(div, traces, plotLayout({
      xaxis: { title: { text: "wavelength [Å]" } }, yaxis: { title: { text: "flux" } }, legend: { orientation: "h", y: -0.3 },
    }), PLOT_CONFIG));
  });
  return box;
}

function hostSpectrum(o, ctx) {
  const { el } = ctx;
  const div = el("div", { class: "plot small" });
  requestAnimationFrame(() => Plotly.newPlot(div, [{ type: "scatter", mode: "lines", name: "host",
    x: o.host_spectrum.wave, y: o.host_spectrum.fnu_ujy, line: { color: CATEGORICAL[0] } }],
  plotLayout({ xaxis: { title: { text: "observed wavelength [Å]" }, type: "log" },
    yaxis: { title: { text: "f_ν [μJy]" }, type: "log" }, showlegend: false }), PLOT_CONFIG));
  return el("div", {}, el("h4", {}, "Host spectrum"), div);
}

function drawImage(canvas, img) {
  const h = img.length;
  const w = img[0].length;
  canvas.width = w;
  canvas.height = h;
  const flat = img.flat().filter((x) => x !== null && Number.isFinite(x)).sort((a, b) => a - b);
  const lo = flat[Math.floor(flat.length * 0.01)] ?? 0;
  const hi = flat[Math.floor(flat.length * 0.995)] ?? 1;
  const g = canvas.getContext("2d");
  const data = g.createImageData(w, h);
  for (let y = 0; y < h; y += 1) {
    for (let x = 0; x < w; x += 1) {
      const v = img[y][x] ?? 0;
      const t = Math.asinh(Math.max(0, v - lo) / Math.max(hi - lo, 1e-12) * 10) / Math.asinh(10);
      const c = Math.round(255 * Math.min(1, Math.max(0, t)));
      const i = 4 * ((h - 1 - y) * w + x); // north up
      data.data[i] = c; data.data[i + 1] = c; data.data[i + 2] = c; data.data[i + 3] = 255;
    }
  }
  g.putImageData(data, 0, 0);
}

function hostImages(o, product, ctx) {
  const { el, api, state } = ctx;
  const surveySel = el("select", { "aria-label": "Survey for host images" }, product.surveys.map((s) => el("option", { value: s }, s)));
  const sourceSel = el("select", { "aria-label": "Picture source" },
    el("option", { value: "hst" }, "real HST pictures"), el("option", { value: "sersic" }, "smooth models"));
  const grid = el("div", { class: "grid" });
  const note = el("p", { class: "hint" });
  async function load() {
    grid.replaceChildren(el("p", { class: "status" }, "Drawing…"));
    try {
      const r = await api(`/api/datasets/${state.dataset}/objects/${encodeURIComponent(o.snid)}/host_images?survey=${encodeURIComponent(surveySel.value)}&source=${sourceSel.value}`);
      grid.replaceChildren();
      note.textContent = r.has_host ? `Noiseless reference images, ${r.bands.length} bands; the object is at the centre. North up.` : "This object has no host galaxy.";
      for (const b of r.bands) {
        const c = el("canvas", { role: "img", "aria-label": `${r.survey} ${b} host image` });
        grid.append(el("div", { class: "imgcell" }, c, `${r.survey} ${b}`));
        drawImage(c, r.images[b]);
      }
    } catch (e) { grid.replaceChildren(el("p", { class: "error" }, e.message)); }
  }
  surveySel.addEventListener("change", load);
  sourceSel.addEventListener("change", load);
  load();
  return el("div", {}, el("h4", {}, "Host images"), el("div", { class: "controls" }, surveySel, sourceSel), note, grid);
}

function headTable(o, ctx) {
  const { el } = ctx;
  const search = el("input", { type: "search", placeholder: "Search columns", "aria-label": "Search columns" });
  const body = el("tbody");
  const fill = () => {
    const q = search.value.toLowerCase();
    body.replaceChildren(...Object.entries(o.head).filter(([k]) => k.toLowerCase().includes(q))
      .map(([k, val]) => el("tr", {}, el("td", {}, k), el("td", { class: typeof val === "number" ? "num" : "" }, val === null ? "—" : String(val)))));
  };
  search.addEventListener("input", fill);
  fill();
  return el("details", {}, el("summary", {}, `All values (${Object.keys(o.head).length})`), search, el("table", {}, body));
}

export async function render(panel, snid, ctx) {
  const { api, state, el, copyText } = ctx;
  panel.hidden = false;
  panel.replaceChildren(el("p", { class: "status" }, "Loading object…"));
  let o;
  try {
    o = await api(`/api/datasets/${state.dataset}/objects/${encodeURIComponent(snid)}`);
  } catch (e) {
    panel.replaceChildren(el("p", { class: "error" }, e.message), el("button", { onclick: ctx.close }, "Close"));
    return;
  }
  const h = o.head;
  const z = h.SIM_REDSHIFT_CMB ?? h.REDSHIFT_FINAL;
  panel.replaceChildren(el("div", { class: "panel-head" },
    el("div", {}, el("h2", {}, `${o.model} — ${o.snid}`),
      el("p", { class: "status" }, [z !== undefined && z !== null ? `z = ${Number(z).toFixed(4)}` : null,
        h.RA !== undefined ? `RA ${Number(h.RA).toFixed(4)}, Dec ${Number(h.DEC).toFixed(4)}` : null,
        h.SIM_PEAKMJD ? `peak MJD ${Number(h.SIM_PEAKMJD).toFixed(1)}` : null].filter(Boolean).join(" · "))),
    el("div", {},
      el("button", { type: "button", title: "Python that loads this object", onclick: () => copyText(
        `from elynx_data.catalog import Catalog\ncat = Catalog.open(${JSON.stringify(state.datasets.find((d) => d.id === state.dataset)?.path)})\n` +
        `row = cat.table[cat.table.SNID.astype(str) == ${JSON.stringify(o.snid)}]\nprint(row.T)\n`, "Python copied") }, "Copy as code"),
      " ", el("button", { type: "button", title: "Its light curves as a PDF figure and a table of its values", onclick: async () => {
        const { exportDialog } = await import("./export.js");
        exportDialog(ctx, { kind: "object", dataset: state.dataset, snid: o.snid }, `object ${o.snid}`);
      } }, "Export for a paper…"),
      " ", el("button", { type: "button", "aria-label": "Close object panel", onclick: ctx.close }, "×"))));
  for (const p of o.products) {
    if (p.type === "light_curves") {
      // real surveys first; made-up ones (there can be 80) folded, drawn only when opened
      const madeUp = new Set(o.made_up_surveys || []);
      const all = Object.keys(o.light_curves);
      // most observed first
      const npts = (s) => Object.values(o.light_curves[s]).reduce((n, b) => n + b.mjd.length, 0);
      const real = all.filter((s) => !madeUp.has(s)).sort((a, b) => npts(b) - npts(a));
      panel.append(el("h3", {}, "Light curves"), lightCurves(o, ctx, real));
      if (madeUp.size) {
        const det = el("details", {}, el("summary", {}, `Made-up surveys (${madeUp.size})`));
        det.addEventListener("toggle", () => {
          if (det.open && det.children.length === 1) det.append(lightCurves(o, ctx, [...madeUp].sort()));
        });
        panel.append(det);
      }
    }
    else if (p.type === "spectra") panel.append(el("h3", {}, "Spectra"), spectrumPlot(o, ctx));
    else if (p.type === "host_spectrum") panel.append(hostSpectrum(o, ctx));
    else if (p.type === "host_images") panel.append(hostImages(o, p, ctx));
  }
  if (!o.products.length) panel.append(el("p", { class: "missing" }, "No observations stored for this object."));
  panel.append(headTable(o, ctx));
}
