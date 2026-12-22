// T2: how well a classifier tells elynx from ELAsTiCC, per class (AUC: 0.5 = can't tell,
// 1 = always). Three dots per class: all features, without the most useful one, and light-curve
// shape only. A class that drops a lot without one feature differs mainly in that feature.
import { plotLayout, PLOT_CONFIG, CATEGORICAL, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

const KINDS = [["auc", "all features"], ["auc_without_top", "without the top feature"], ["auc_shape_only", "shape only"]];

export async function render(root, ctx) {
  const f = kit.frame(ctx, root, { id: "bench-leakage-plot",
    hint: "AUC of a classifier told to tell elynx from ELAsTiCC objects of a class: 0.5 = can't tell them apart, 1 = always can. Hover for the top feature." });
  const view = () => ({ metric: "auc", group: "class" });
  f.controls.append(kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_auc`));
  const rows = await kit.api(ctx, "/rows");
  if (!rows.length) { f.status.textContent = "No rows."; return; }
  rows.sort((a, b) => a.auc - b.auc);
  const classes = rows.map((r) => r.class);
  const lows = rows.flatMap((r) => KINDS.map(([k]) => r[k])).filter((x) => typeof x === "number");
  const traces = KINDS.map(([k, name], i) => ({ type: "scatter", mode: "markers", name,
    x: rows.map((r) => r[k]), y: classes, customdata: rows.map((r) => r.top_feature ?? "–"),
    marker: { size: 10, color: CATEGORICAL[i], symbol: ["circle", "diamond", "square"][i], line: { color: "#ffffff", width: 2 } },
    hovertemplate: `%{y}<br>${name}: AUC %{x:.3f}<br>top feature: %{customdata}<extra></extra>` }));
  f.status.textContent = `${rows.length} classes, sorted by AUC with all features.`;
  await Plotly.react(f.plot, traces, kit.layoutHeight(f.plot, plotLayout({ height: Math.max(320, 24 * rows.length + 120), margin: { l: 110, r: 20, t: 20, b: 50 },
    xaxis: { title: { text: "AUC (elynx vs ELAsTiCC)" }, range: [Math.min(0.45, ...lows) - 0.02, 1.01] }, yaxis: { type: "category", automargin: true },
    shapes: [{ type: "line", yref: "paper", x0: 0.5, x1: 0.5, y0: 0, y1: 1, line: { color: TEXT2, width: 1, dash: "dot" } }],
    annotations: [{ x: 0.5, y: 1, yref: "paper", yanchor: "bottom", xanchor: "left", showarrow: false, text: " 0.5: can't tell apart", font: { size: 11, color: TEXT2 } }] })), PLOT_CONFIG);
  kit.numTable(ctx, f.table, [{ key: "class", title: "class" }, ...KINDS.map(([k, n]) => ({ key: k, title: n, num: true })), { key: "top_feature", title: "top feature" }], rows);
}
