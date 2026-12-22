// T3 score against light-curve window: how early a class can be called. Windows on the x-axis
// in their stored order, a line per model; the bars show the lowest and highest over seeds.
import { categoryColor, plotLayout, PLOT_CONFIG } from "../colors.js";
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.window ||= { metric: "balanced_accuracy", run: "transfer" };
  const fixedNames = ["level", "features", "run"];
  const f = kit.frame(ctx, root, { id: "bench-window-plot",
    hint: "Each window uses only the light curve up to that point (all = the whole light curve). A line per model; the bars span the lowest to highest over seeds." });
  const metric = document.createElement("select");
  metric.setAttribute("aria-label", "Score");
  for (const m of ctx.desc.metrics) metric.append(new Option(m, m));
  if (!ctx.desc.metrics.includes(s.metric)) s.metric = ctx.desc.metrics[0];
  metric.value = s.metric;
  metric.addEventListener("change", () => { s.metric = metric.value; ctx.saveState(); draw(); });
  const view = () => ({ metric: s.metric, group: "window", color: "model", fixed: kit.fixed(s, fixedNames) });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Score", metric)),
    kit.pickers(ctx, s, fixedNames, draw), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_${s.metric}_by_window`));

  async function draw() {
    const cells = await kit.api(ctx, "/aggregate", view());
    if (!cells.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    // shortest window first, the whole light curve ("all") last
    const windows = [...kit.values(ctx, "window").filter((w) => w !== "all"), ...kit.values(ctx, "window").filter((w) => w === "all")];
    const models = kit.values(ctx, "model");
    const traces = models.filter((m) => cells.some((c) => c.color === m)).map((m) => {
      const cs = windows.map((w) => cells.find((c) => c.group === w && c.color === m)).filter(Boolean);
      return { type: "scatter", mode: "lines+markers", name: m, x: cs.map((c) => c.group), y: cs.map((c) => c.mean),
        line: { width: 2, color: categoryColor(m, models) }, marker: { size: 8 },
        error_y: { type: "data", symmetric: false, array: cs.map((c) => c.max - c.mean), arrayminus: cs.map((c) => c.mean - c.min), thickness: 1.5, width: 3 },
        hovertemplate: `model ${m}<br>window %{x}<br>${s.metric} %{y:.3f}<extra></extra>` };
    });
    f.status.textContent = "Hover for the numbers.";
    await Plotly.react(f.plot, traces, plotLayout({ legend: { title: { text: "model" } },
      xaxis: { title: { text: "light-curve window" }, type: "category", categoryorder: "array", categoryarray: windows },
      yaxis: { title: { text: s.metric }, rangemode: "tozero" } }), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "group", title: "window" }, { key: "color", title: "model" }, { key: "mean", title: s.metric, num: true },
      { key: "min", title: "lowest", num: true }, { key: "max", title: "highest", num: true }], cells);
  }
  await draw();
}
