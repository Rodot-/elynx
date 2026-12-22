// T3 precision against recall per class: one point per class, sized by its number of test
// objects. Below the diagonal: predicted too often (low precision); above: too rarely.
import { plotLayout, PLOT_CONFIG, CATEGORICAL, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.precrecall ||= { run: "transfer" };
  const fixedNames = ["window", "level", "features", "model", "run"];
  const f = kit.frame(ctx, root, { id: "bench-precrecall-plot",
    hint: "Each point is a class (size: test objects). Below the diagonal a class is predicted too often (other objects called it); above, too rarely (its objects called something else)." });
  const view = () => ({ metric: "f1", group: "class", fixed: kit.fixed(s, fixedNames) });
  f.controls.append(kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_precision_recall`));

  async function draw() {
    const get = (metric) => kit.api(ctx, "/aggregate", { ...view(), metric });
    const [p, r, n] = await Promise.all([get("precision"), get("recall"), get("n")]);
    if (!p.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const by = (cs) => new Map(cs.map((c) => [c.group, c.mean]));
    const P = by(p), R = by(r), N = by(n);
    const rows = [...P.keys()].map((k) => ({ class: k, precision: P.get(k), recall: R.get(k), n: N.get(k) }));
    const nMax = Math.max(...rows.map((x) => x.n || 0), 1);
    f.status.textContent = `${rows.length} classes. Hover for the numbers.`;
    await Plotly.react(f.plot, [{ type: "scatter", mode: "markers", x: rows.map((x) => x.recall), y: rows.map((x) => x.precision),
      text: rows.map((x) => x.class), customdata: rows.map((x) => x.n),
      marker: { color: CATEGORICAL[0], opacity: 0.8, size: rows.map((x) => 8 + 22 * Math.sqrt((x.n || 0) / nMax)), line: { color: "#ffffff", width: 2 } },
      hovertemplate: "%{text}<br>recall %{x:.3f}<br>precision %{y:.3f}<br>%{customdata:.0f} objects<extra></extra>" }],
    kit.layoutHeight(f.plot, plotLayout({ height: 480, showlegend: false,
      xaxis: { title: { text: "recall (share of the class found)" }, range: [-0.03, 1.03] },
      yaxis: { title: { text: "precision (share of predictions that are right)" }, range: [-0.03, 1.03] },
      shapes: [{ type: "line", x0: 0, y0: 0, x1: 1, y1: 1, line: { color: TEXT2, width: 1, dash: "dot" } }] })), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "class", title: "class" }, { key: "precision", title: "precision", num: true },
      { key: "recall", title: "recall", num: true }, { key: "n", title: "objects", num: true }], rows);
  }
  await draw();
}
