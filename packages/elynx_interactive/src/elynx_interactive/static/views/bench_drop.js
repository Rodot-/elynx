// T10 (and T10nn): how much the recall of a held-out model or family drops when it is left out
// of training. One bar per held-out family (or model), grouped by broad class, one colour per
// setting (within elynx, within ELAsTiCC, elynx → ELAsTiCC). Whiskers: lowest and highest seed.
import { categoryColor, plotLayout, PLOT_CONFIG, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

const MEASURES = { drop: "drop in recall (with − without)", recall_out: "recall without it in training", recall_in: "recall with it in training" };

export async function render(root, ctx) {
  const s = ctx.state.bench.drop ||= { metric: "drop" };
  const fixedNames = ["window", "unit", "model"];
  const f = kit.frame(ctx, root, { id: "bench-drop-plot",
    hint: "A tall bar means the classifier leans on that model (or family): leave it out and its objects are often put in the wrong broad class. Bars are grouped by broad class." });
  const metric = document.createElement("select");
  metric.setAttribute("aria-label", "Measure");
  for (const [m, t] of Object.entries(MEASURES)) if (ctx.desc.metrics.includes(m)) metric.append(new Option(t, m));
  metric.value = s.metric;
  metric.addEventListener("change", () => { s.metric = metric.value; ctx.saveState(); draw(); });
  const view = () => ({ metric: s.metric, group: "held_out", color: "setting", fixed: kit.fixed(s, fixedNames) });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Measure", metric)),
    kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_${s.metric}`));
  const all = await kit.api(ctx, "/rows");
  if (!root.isConnected) return;

  async function draw() {
    const fx = kit.fixed(s, fixedNames);
    const rows = all.filter((r) => Object.entries(fx).every(([k, v]) => r[k] === undefined || r[k] === null || String(r[k]) === String(v)) && typeof r[s.metric] === "number");
    if (!rows.length) { f.status.textContent = "No folds match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const settings = kit.values(ctx, "setting").filter((x) => rows.some((r) => r.setting === x));
    const groupOf = new Map(rows.map((r) => [r.held_out, r.group]));
    const held = [...groupOf.keys()].sort((a, b) => (groupOf.get(a) + a).localeCompare(groupOf.get(b) + b));
    const stat = (h, st) => {
      const v = rows.filter((r) => r.held_out === h && r.setting === st).map((r) => r[s.metric]);
      if (!v.length) return null;
      return { mean: v.reduce((a, b) => a + b, 0) / v.length, min: Math.min(...v), max: Math.max(...v), n: v.length };
    };
    // two-level axis: broad class, then the held-out family
    const x = [held.map((h) => groupOf.get(h)), held];
    const traces = settings.map((st) => {
      const v = held.map((h) => stat(h, st));
      return { type: "bar", name: st, x, y: v.map((a) => a?.mean ?? null), marker: { color: categoryColor(st, settings) },
        error_y: { type: "data", symmetric: false, array: v.map((a) => (a ? a.max - a.mean : 0)), arrayminus: v.map((a) => (a ? a.mean - a.min : 0)), thickness: 1, width: 3, color: TEXT2 },
        hovertemplate: `${st}<br>%{x}<br>${s.metric} %{y:.3f}<extra></extra>` };
    });
    const worst = rows.reduce((a, b) => (b[s.metric] > a[s.metric] ? b : a));
    f.status.textContent = `${held.length} held-out ${s.unit === "model" ? "models" : "families"}. Largest ${s.metric}: ${worst.held_out} (${worst.setting}), ${kit.fmt(worst[s.metric])}.`;
    await Plotly.react(f.plot, traces, kit.layoutHeight(f.plot, plotLayout({ height: 440, barmode: "group", bargap: 0.25, bargroupgap: 0.08,
      margin: { l: 60, r: 20, t: 20, b: 130 }, xaxis: { type: "multicategory", tickangle: -40, automargin: true },
      yaxis: { title: { text: MEASURES[s.metric] }, zeroline: true }, legend: { title: { text: "setting" } } })), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "group", title: "broad class" }, { key: "held", title: "held out" }, ...settings.map((st) => ({ key: st, title: st, num: true }))],
      held.map((h) => ({ group: groupOf.get(h), held: h, ...Object.fromEntries(settings.map((st) => [st, stat(h, st)?.mean])) })));
  }
  await draw();
}
