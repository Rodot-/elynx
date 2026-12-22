// T5 scores in bins (of redshift, or another quantity): bias, scatter (NMAD) or outlier share
// against the bin's middle, one line per run (trained on elynx and tested on ELAsTiCC, trained and
// tested on elynx, ...), so where along redshift the estimate goes wrong is easy to see.
import { categoryColor, plotLayout, PLOT_CONFIG, SURFACE, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

const MEASURES = { bias: "bias (median of Δ / (1 + true))", nmad: "scatter (NMAD)", outliers: "outlier share" };

export async function render(root, ctx) {
  const s = ctx.state.bench.binned ||= { metric: "bias" };
  const fixedNames = ["target", "features", "model", "bin"];
  const f = kit.frame(ctx, root, { id: "bench-binned-plot",
    hint: "Each point is one bin of the true value; the line joins the bins of one run. Bias above 0 means the estimates are too high there. Point size grows with the number of objects in the bin." });
  const metric = document.createElement("select");
  metric.setAttribute("aria-label", "Measure");
  for (const m of Object.keys(MEASURES).filter((m) => ctx.desc.metrics.includes(m))) metric.append(new Option(MEASURES[m], m));
  if (![...metric.options].some((o) => o.value === s.metric)) s.metric = metric.options[0]?.value;
  metric.value = s.metric;
  metric.addEventListener("change", () => { s.metric = metric.value; ctx.saveState(); draw(); });
  const view = () => ({ metric: s.metric, group: "lo", color: "run", fixed: kit.fixed(s, fixedNames) });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Measure", metric)),
    kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_binned_${s.metric}`));
  const all = await kit.api(ctx, "/rows");
  if (!root.isConnected) return;

  async function draw() {
    const fx = kit.fixed(s, fixedNames);
    const rows = all.filter((r) => Object.entries(fx).every(([k, v]) => r[k] === undefined || r[k] === null || String(r[k]) === String(v)) && typeof r[s.metric] === "number");
    const runs = kit.values(ctx, "run").filter((r) => rows.some((x) => x.run === r));
    if (!runs.length) { f.status.textContent = "No bins match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    // several seeds can share a bin: average them
    const lines = runs.map((run) => {
      const by = new Map();
      for (const r of rows.filter((x) => x.run === run)) {
        const k = `${r.lo}|${r.hi}`;
        const b = by.get(k) || { lo: r.lo, hi: r.hi, v: [], n: [] };
        b.v.push(r[s.metric]); b.n.push(r.n ?? 0);
        by.set(k, b);
      }
      const bins = [...by.values()].sort((a, b) => a.lo - b.lo)
        .map((b) => ({ run, mid: (b.lo + b.hi) / 2, lo: b.lo, hi: b.hi, value: b.v.reduce((a, x) => a + x, 0) / b.v.length, n: Math.round(b.n.reduce((a, x) => a + x, 0) / b.n.length) }));
      return { run, bins };
    });
    const maxN = Math.max(...lines.flatMap((l) => l.bins.map((b) => b.n)), 1);
    f.status.textContent = `${lines[0].bins.length} bins of ${s.bin || "the true value"}.`;
    const traces = lines.map((l) => ({ type: "scatter", mode: "lines+markers", name: l.run, x: l.bins.map((b) => b.mid), y: l.bins.map((b) => b.value),
      line: { width: 2, color: categoryColor(l.run, runs) }, marker: { size: l.bins.map((b) => 8 + 10 * Math.sqrt(b.n / maxN)), color: categoryColor(l.run, runs), line: { width: 2, color: SURFACE } },
      customdata: l.bins.map((b) => [b.lo, b.hi, b.n]),
      hovertemplate: `${l.run}<br>bin %{customdata[0]:.3f}–%{customdata[1]:.3f}<br>${s.metric} %{y:.3f}<br>%{customdata[2]} objects<extra></extra>` }));
    const shapes = s.metric === "bias" ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0, y1: 0, line: { dash: "dot", width: 1, color: TEXT2 } }] : [];
    await Plotly.react(f.plot, traces, kit.layoutHeight(f.plot, plotLayout({ height: 420, margin: { l: 70, r: 20, t: 20, b: 50 }, shapes,
      xaxis: { title: { text: `true ${s.bin || "value"} (middle of the bin)` } }, yaxis: { title: { text: MEASURES[s.metric] }, zeroline: false } })), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "run", title: "run" }, { key: "lo", title: "from", num: true }, { key: "hi", title: "to", num: true }, { key: "value", title: s.metric, num: true }, { key: "n", title: "objects", num: true }],
      lines.flatMap((l) => l.bins));
  }
  await draw();
}
