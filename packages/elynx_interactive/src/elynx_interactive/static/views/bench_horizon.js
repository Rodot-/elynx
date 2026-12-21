// T7 forecasts against how far ahead they are (horizon) or how much of the light curve was seen
// (cut): error on top, coverage (cover68, target 0.68) below. Two panels sharing the x-axis,
// never two y-scales on one panel. T7 stores horizon bins with cut = all and cuts with
// horizon = all, so the other one is fixed to "all".
import { categoryColor, plotLayout, PLOT_CONFIG, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.horizon ||= { run: "transfer", axis: "horizon" };
  const fixedNames = ["run", "scored", "objects"];
  const other = () => (s.axis === "horizon" ? "cut" : "horizon");
  const AXIS = { horizon: "days after the cut (horizon)", cut: "points seen before forecasting (cut)" };
  const f = kit.frame(ctx, root, { id: "bench-horizon-plot",
    hint: "Forecasts of the light curve beyond a cut (days ahead = horizon). Top: error; bottom: share of true points inside the 68% band (0.68 is right; lower: bands too narrow)." });
  const view = (metric = "abs_err") => ({ metric, group: s.axis, color: "model",
    fixed: { ...kit.fixed(s, fixedNames), task: "forecast", [other()]: "all" } });
  const axisSel = document.createElement("select");
  axisSel.setAttribute("aria-label", "x axis");
  for (const [k, t] of Object.entries(AXIS)) axisSel.append(new Option(t, k));
  axisSel.value = s.axis;
  axisSel.addEventListener("change", () => { s.axis = axisSel.value; ctx.saveState(); draw(); });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "x axis", axisSel)),
    kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, () => view(), `${ctx.test.name}_forecast`));

  async function draw() {
    const [err, cov] = await Promise.all([kit.api(ctx, "/aggregate", view("abs_err")), kit.api(ctx, "/aggregate", view("cover68"))]);
    const horizons = kit.values(ctx, s.axis).filter((h) => h !== "all");
    const models = kit.values(ctx, "model");
    if (!err.length) { f.status.textContent = "No forecast rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const line = (cells, m, axis) => {
      const cs = horizons.map((h) => cells.find((c) => c.group === h && c.color === m)).filter(Boolean);
      return { type: "scatter", mode: "lines+markers", name: m, legendgroup: m, showlegend: axis === "y", xaxis: "x", yaxis: axis,
        x: cs.map((c) => c.group), y: cs.map((c) => c.mean), line: { width: 2, color: categoryColor(m, models) }, marker: { size: 7 },
        hovertemplate: `model ${m}<br>${s.axis} %{x}<br>%{y:.3f}<extra></extra>` };
    };
    const used = models.filter((m) => err.some((c) => c.color === m));
    const traces = [...used.map((m) => line(err, m, "y")), ...used.filter((m) => cov.some((c) => c.color === m)).map((m) => line(cov, m, "y2"))];
    f.status.textContent = s.axis === "horizon" ? "Over all cuts; horizon in days after the cut. Hover for the numbers." : "Over all horizons; cut = number of points seen. Hover for the numbers.";
    await Plotly.react(f.plot, traces, kit.layoutHeight(f.plot, plotLayout({ height: 560, legend: { title: { text: "model" } },
      grid: { rows: 2, columns: 1, shared_xaxes: true, roworder: "top to bottom" },
      xaxis: { title: { text: AXIS[s.axis] }, type: "category", categoryorder: "array", categoryarray: horizons },
      yaxis: { title: { text: "abs_err" }, domain: [0.55, 1], rangemode: "tozero" },
      yaxis2: { title: { text: "cover68" }, domain: [0, 0.42], range: [0, 1] },
      shapes: [{ type: "line", xref: "paper", yref: "y2", x0: 0, x1: 1, y0: 0.68, y1: 0.68, line: { color: TEXT2, width: 1, dash: "dot" },
        label: { text: "target 0.68", textposition: "end", font: { size: 11, color: TEXT2 } } }] })), PLOT_CONFIG);
    const cv = new Map(cov.map((c) => [`${c.group}|${c.color}`, c.mean]));
    kit.numTable(ctx, f.table, [{ key: "group", title: s.axis }, { key: "color", title: "model" }, { key: "mean", title: "error", num: true }, { key: "cover", title: "cover68", num: true }],
      err.filter((c) => c.group !== "all").map((c) => ({ ...c, cover: cv.get(`${c.group}|${c.color}`) })));
  }
  await draw();
}
