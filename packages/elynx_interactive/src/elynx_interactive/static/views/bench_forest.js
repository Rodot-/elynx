// T1: elynx against ELAsTiCC for one quantity, per class: the median with a bar from the 16th to
// the 84th percentile, the two datasets side by side. KS and distance are in the table.
import { plotLayout, PLOT_CONFIG, CATEGORICAL } from "../colors.js";
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.forest ||= {};
  const f = kit.frame(ctx, root, { id: "bench-forest-plot",
    hint: "For each class: the median (dot) and the middle 68% (bar, 16th to 84th percentile) of elynx and of ELAsTiCC. Bars that don't overlap mean the two datasets differ." });
  const view = () => ({ metric: "dist", group: "class", fixed: { quantity: s.quantity } });
  f.controls.append(kit.pickers(ctx, s, ["quantity"], draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_${s.quantity}`));

  async function draw() {
    const rows = (await kit.api(ctx, "/rows")).filter((r) => r.quantity === s.quantity);
    if (!rows.length) { f.status.textContent = "No rows for this quantity."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const classes = rows.map((r) => r.class).reverse();
    const side = (name, k, color, shift) => ({ type: "scatter", mode: "markers", name,
      x: classes.map((c) => rows.find((r) => r.class === c)[`med_${k}`]),
      y: classes.map((_, i) => i + shift),
      error_x: { type: "data", symmetric: false, thickness: 2, width: 0,
        array: classes.map((c) => { const r = rows.find((x) => x.class === c); return r[`p84_${k}`] - r[`med_${k}`]; }),
        arrayminus: classes.map((c) => { const r = rows.find((x) => x.class === c); return r[`med_${k}`] - r[`p16_${k}`]; }) },
      marker: { size: 9, color, line: { color: "#ffffff", width: 2 } }, text: classes,
      hovertemplate: `${name}<br>%{text}<br>median %{x:.3g}<extra></extra>` });
    f.status.textContent = `${s.quantity}: ${rows.length} classes.`;
    await Plotly.react(f.plot, [side("elynx", "a", CATEGORICAL[0], 0.15), side("ELAsTiCC", "b", CATEGORICAL[1], -0.15)],
      kit.layoutHeight(f.plot, plotLayout({ height: Math.max(320, 26 * classes.length + 120), margin: { l: 110, r: 20, t: 20, b: 50 },
        xaxis: { title: { text: s.quantity } },
        yaxis: { tickvals: classes.map((_, i) => i), ticktext: classes, automargin: true, zeroline: false } })), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "class", title: "class" }, { key: "med_a", title: "median elynx", num: true }, { key: "med_b", title: "median ELAsTiCC", num: true },
      { key: "ks", title: "KS", num: true }, { key: "dist", title: "distance", num: true }], rows);
  }
  await draw();
}
