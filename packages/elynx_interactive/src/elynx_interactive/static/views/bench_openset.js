// T9 at a glance: AUC (or the share of unknowns caught) for every score and model, then the same
// per unknown class as a heatmap, so it's clear which unknown classes slip through. Rows that
// don't have a label (the isolation forest has no level) are kept whatever that label is set to.
import { categoryColor, plotLayout, PLOT_CONFIG, SEQUENTIAL, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

const SCALE = [[0, "#e3effc"], ...SEQUENTIAL.map(([x, c]) => [0.15 + 0.85 * x, c])];
const LABEL = { auc: "AUC (0.5 = chance)", caught: "share of unknowns caught" };

export async function render(root, ctx) {
  const s = ctx.state.bench.openset ||= { metric: "auc" };
  const fixedNames = ["window", "level", "features"];
  const f = kit.frame(ctx, root, { id: "bench-openset-plot",
    hint: "How well each score tells unknown objects (classes elynx doesn't simulate) from known ones. AUC: 0.5 is chance, 1 is perfect. Caught: the share of unknowns flagged when 95% of known objects pass." });
  const metric = document.createElement("select");
  metric.setAttribute("aria-label", "Measure");
  for (const [m, t] of Object.entries(LABEL)) metric.append(new Option(t, m));
  metric.value = s.metric;
  metric.addEventListener("change", () => { s.metric = metric.value; ctx.saveState(); draw(); });
  const view = () => ({ metric: s.metric, group: "score", color: "model", fixed: kit.fixed(s, fixedNames) });
  const heat = ctx.el("div", { class: "plot bench", id: "bench-openset-classes" });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Measure", metric)),
    kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_openset_${s.metric}`));
  root.append(ctx.el("h3", {}, "Per unknown class"), heat);
  const base = `/api/benchmarks/${ctx.folder}/tests/${encodeURIComponent(ctx.test.name)}/tables`;
  const [summary, perClass] = await Promise.all([ctx.api(`${base}/summary/rows`), ctx.api(`${base}/per_class/rows`).catch(() => [])]);
  if (!root.isConnected) return;
  const match = (r) => fixedNames.every((k) => r[k] === undefined || r[k] === null || r[k] === "" || String(r[k]) === String(s[k]));
  const tag = (r) => `${r.model}: ${r.score}`;

  async function draw() {
    const rows = summary.filter((r) => match(r) && typeof r[s.metric] === "number");
    if (!rows.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); Plotly.purge(heat); f.table.replaceChildren(); return; }
    const scores = [...new Set(rows.map((r) => r.score))];
    const models = [...new Set(rows.map((r) => r.model))];
    const best = rows.reduce((a, b) => (b[s.metric] > a[s.metric] ? b : a));
    f.status.textContent = `Best: ${tag(best)}, ${s.metric} ${kit.fmt(best[s.metric])}.`;
    const traces = models.map((m) => ({ type: "bar", name: m, x: scores, y: scores.map((sc) => rows.find((r) => r.model === m && r.score === sc)?.[s.metric] ?? null),
      marker: { color: categoryColor(m, models) }, hovertemplate: `${m}<br>%{x}<br>${s.metric} %{y:.3f}<extra></extra>` }));
    const shapes = s.metric === "auc" ? [{ type: "line", xref: "paper", x0: 0, x1: 1, y0: 0.5, y1: 0.5, line: { dash: "dot", width: 1, color: TEXT2 } }] : [];
    await Plotly.react(f.plot, traces, kit.layoutHeight(f.plot, plotLayout({ height: 380, barmode: "group", bargap: 0.25, bargroupgap: 0.08, shapes,
      margin: { l: 60, r: 20, t: 20, b: 80 }, xaxis: { title: { text: "score" }, type: "category", automargin: true },
      yaxis: { title: { text: LABEL[s.metric] }, range: [s.metric === "auc" ? 0.4 : 0, 1] }, legend: { title: { text: "model" } } })), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "source", title: "source" }, { key: "model", title: "model" }, { key: "score", title: "score" }, { key: "auc", title: "AUC", num: true }, { key: "caught", title: "caught", num: true }, { key: "n_unknown", title: "unknown objects", num: true }],
      rows.slice().sort((a, b) => b[s.metric] - a[s.metric]));
    const pc = perClass.filter((r) => match(r) && typeof r[s.metric] === "number");
    if (!pc.length) { Plotly.purge(heat); return; }
    const cols = [...new Set(pc.map(tag))];
    const classes = [...new Set(pc.map((r) => r.class))];
    const look = new Map(pc.map((r) => [`${r.class}|${tag(r)}`, r[s.metric]]));
    const mean = (c) => { const v = cols.map((k) => look.get(`${c}|${k}`)).filter((x) => typeof x === "number"); return v.reduce((a, b) => a + b, 0) / (v.length || 1); };
    classes.sort((a, b) => mean(a) - mean(b));
    await Plotly.react(heat, [{ type: "heatmap", x: cols, y: classes, z: classes.map((c) => cols.map((k) => look.get(`${c}|${k}`) ?? null)),
      zmin: s.metric === "auc" ? 0.5 : 0, zmax: 1, colorscale: SCALE, xgap: 2, ygap: 2, texttemplate: "%{z:.2f}", textfont: { size: 10 },
      colorbar: { title: { text: s.metric }, thickness: 12 }, hovertemplate: `%{y}<br>%{x}<br>${s.metric} %{z:.3f}<extra></extra>` }],
    kit.layoutHeight(heat, plotLayout({ height: Math.max(300, 26 * classes.length + 170), margin: { l: 130, r: 20, t: 10, b: 150 },
      xaxis: { type: "category", tickangle: -40, automargin: true }, yaxis: { type: "category", automargin: true } })), PLOT_CONFIG);
  }
  await draw();
}
