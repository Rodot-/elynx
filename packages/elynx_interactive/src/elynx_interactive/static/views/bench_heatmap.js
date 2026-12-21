// T3 per-class scores as a heatmap: class (rows) × model (columns), for one window, level,
// feature set and run. Rows are sorted by their mean over models, so classes that fail
// everywhere sit together at the bottom. One hue from light (0) to dark (1).
import { plotLayout, PLOT_CONFIG, SEQUENTIAL } from "../colors.js";

// light (0) to dark (1): a pale step first, so low scores are clearly lighter than middling ones
const SCALE = [[0, "#e3effc"], ...SEQUENTIAL.map(([x, c]) => [0.15 + 0.85 * x, c])];
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.heatmap ||= { metric: "f1", run: "transfer" };
  const fixedNames = ["window", "level", "features", "run"];
  const f = kit.frame(ctx, root, { id: "bench-heatmap-plot",
    hint: "Per-class score of each model. Transfer = trained on elynx, tested on ELAsTiCC; upper = trained and tested on ELAsTiCC. Classes are sorted by their mean over models." });
  const metric = document.createElement("select");
  metric.setAttribute("aria-label", "Score");
  for (const m of ["f1", "precision", "recall"]) metric.append(new Option(m, m));
  metric.value = s.metric;
  metric.addEventListener("change", () => { s.metric = metric.value; ctx.saveState(); draw(); });
  const view = () => ({ metric: s.metric, group: "class", color: "model", fixed: kit.fixed(s, fixedNames) });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Score", metric)),
    kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_per_class_${s.metric}`));

  async function draw() {
    const cells = await kit.api(ctx, "/aggregate", view());
    if (!cells.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const models = kit.values(ctx, "model").filter((m) => cells.some((c) => c.color === m));
    const look = new Map(cells.map((c) => [`${c.group}|${c.color}`, c.mean]));
    const classes = [...new Set(cells.map((c) => c.group))];
    const mean = (k) => { const v = models.map((m) => look.get(`${k}|${m}`)).filter((x) => x !== undefined); return v.reduce((a, b) => a + b, 0) / v.length; };
    classes.sort((a, b) => mean(a) - mean(b)); // lowest at the bottom of the plot
    const z = classes.map((k) => models.map((m) => look.get(`${k}|${m}`) ?? null));
    f.status.textContent = `${classes.length} classes × ${models.length} models. Hover for the numbers.`;
    await Plotly.react(f.plot, [{ type: "heatmap", x: models, y: classes, z, zmin: 0, zmax: 1, colorscale: SCALE,
      texttemplate: "%{z:.2f}", textfont: { size: 11 },
      xgap: 2, ygap: 2, colorbar: { title: { text: s.metric }, thickness: 12 },
      hovertemplate: `class %{y}<br>model %{x}<br>${s.metric} %{z:.3f}<extra></extra>` }],
    kit.layoutHeight(f.plot, plotLayout({ height: Math.max(320, 22 * classes.length + 120), margin: { l: 110, r: 20, t: 20, b: 50 },
      xaxis: { title: { text: "model" }, type: "category" }, yaxis: { type: "category", automargin: true } })), PLOT_CONFIG);
    const rows = classes.slice().reverse().map((k) => ({ class: k, ...Object.fromEntries(models.map((m) => [m, look.get(`${k}|${m}`)])), mean: mean(k) }));
    kit.numTable(ctx, f.table, [{ key: "class", title: "class" }, ...models.map((m) => ({ key: m, title: m, num: true })), { key: "mean", title: "mean", num: true }], rows);
  }
  await draw();
}
