// Coverage calibration (T5nn, T6): the share of true values inside the 68% and 95% error bars,
// against those targets. On the dotted line the error bars are right; below, too narrow
// (overconfident); above, too wide.
import { categoryColor, plotLayout, PLOT_CONFIG, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

const TARGETS = { cover68: 0.68, cover95: 0.95, truth_cover68: 0.68 };

export async function render(root, ctx) {
  const s = ctx.state.bench.coverage ||= {};
  const metrics = Object.keys(TARGETS).filter((m) => ctx.desc.metrics.includes(m));
  const groupBy = kit.has(ctx, "target") ? "target" : "model";
  const colorBy = groupBy === "target" ? "model" : "run";
  const fixedNames = ctx.desc.labels.map((l) => l.name).filter((n) => n !== groupBy && n !== colorBy);
  const f = kit.frame(ctx, root, { id: "bench-coverage-plot",
    hint: "Share of true values inside each error bar, against what it should be (dotted lines). Below: error bars too narrow; above: too wide." + (metrics.includes("truth_cover68") ? " truth_cover68 scores against the noiseless truth." : "") });
  const view = () => ({ metric: metrics[0], group: groupBy, color: colorBy, fixed: kit.fixed(s, fixedNames) });
  f.controls.append(kit.pickers(ctx, s, fixedNames, draw), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_coverage`));
  if (!metrics.length) { f.status.textContent = "This table stores no coverage."; return; }

  async function draw() {
    const all = await Promise.all(metrics.map((m) => kit.api(ctx, "/aggregate", { ...view(), metric: m })));
    const colors = kit.values(ctx, colorBy);
    const symbols = ["circle", "diamond", "square"];
    const traces = [], rows = [];
    metrics.forEach((m, i) => {
      for (const cv of colors) {
        const cs = all[i].filter((c) => c.color === cv);
        if (!cs.length) continue;
        traces.push({ type: "scatter", mode: "markers", name: `${cv} ${m}`, legendgroup: cv, offsetgroup: cv,
          x: cs.map((c) => c.group), y: cs.map((c) => c.mean),
          marker: { size: 11, symbol: symbols[i], color: categoryColor(cv, colors), line: { color: "#ffffff", width: 2 } },
          hovertemplate: `${colorBy} ${cv}<br>${groupBy} %{x}<br>${m} %{y:.3f} (target ${TARGETS[m]})<extra></extra>` });
        for (const c of cs) rows.push({ group: c.group, color: cv, metric: m, value: c.mean, target: TARGETS[m], off: c.mean - TARGETS[m] });
      }
    });
    if (!traces.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const ref = (y) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: TEXT2, width: 1, dash: "dot" },
      label: { text: `target ${y}`, textposition: "end", font: { size: 11, color: TEXT2 } } });
    f.status.textContent = `Circles: ${metrics[0]}${metrics[1] ? `; diamonds: ${metrics[1]}` : ""}${metrics[2] ? `; squares: ${metrics[2]}` : ""}.`;
    await Plotly.react(f.plot, traces, plotLayout({ legend: { title: { text: colorBy } }, scattermode: "group", scattergap: 0.5,
      xaxis: { title: { text: groupBy }, type: "category" }, yaxis: { title: { text: "share inside the error bar" }, range: [0, 1.02] },
      shapes: [...new Set(metrics.map((m) => TARGETS[m]))].map(ref) }), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "group", title: groupBy }, { key: "color", title: colorBy }, { key: "metric", title: "measure" },
      { key: "value", title: "measured", num: true }, { key: "target", title: "target", num: true }, { key: "off", title: "measured − target", num: true }], rows);
  }
  await draw();
}
