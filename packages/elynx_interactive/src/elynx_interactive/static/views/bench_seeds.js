// Seed spread (any test run with several seeds): each seed's value as a dot and the mean as a
// bar, per setting. When the dots of two settings overlap, their difference may be chance.
import { categoryColor, plotLayout, PLOT_CONFIG, TEXT } from "../colors.js";
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.seeds ||= {};
  const multi = ctx.desc.labels.filter((l) => l.values.length > 1).map((l) => l.name);
  if (!multi.includes(s.group)) s.group = multi.includes("model") ? "model" : multi[0];
  if (!ctx.desc.metrics.includes(s.metric)) s.metric = ctx.desc.metrics[0];
  const f = kit.frame(ctx, root, { id: "bench-seeds-plot",
    hint: "Each dot is one seed (a run with a different random start); the bar is their mean. Differences smaller than the spread of the dots may be chance." });
  const sel = (label, opts, key) => {
    const x = document.createElement("select");
    x.setAttribute("aria-label", label);
    for (const o of opts) x.append(new Option(o, o));
    x.value = s[key];
    x.addEventListener("change", () => { s[key] = x.value; ctx.saveState(); ctx.renderAll(); });
    return ctx.el("label", {}, label, x);
  };
  const fixedNames = () => ctx.desc.labels.map((l) => l.name).filter((n) => n !== s.group);
  const view = () => ({ metric: s.metric, group: s.group, fixed: kit.fixed(s, fixedNames()) });
  f.controls.append(ctx.el("div", { class: "controls" }, sel("Measure", ctx.desc.metrics, "metric"), sel("Compare", multi, "group")),
    kit.pickers(ctx, s, fixedNames(), draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_${s.metric}_seeds`));
  const all = await kit.api(ctx, "/rows");

  async function draw() {
    const fx = kit.fixed(s, fixedNames());
    const rows = all.filter((r) => Object.entries(fx).every(([k, v]) => r[k] === undefined || r[k] === null || String(r[k]) === String(v)) && typeof r[s.metric] === "number");
    const groups = kit.values(ctx, s.group).filter((g) => rows.some((r) => r[s.group] === g));
    const seeds = new Set(rows.map((r) => r.seed));
    if (!rows.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    f.status.textContent = seeds.size > 1 ? `${seeds.size} seeds.` : "Only one seed was run for these settings, so there is no spread to show.";
    const stats = groups.map((g) => {
      const v = rows.filter((r) => r[s.group] === g).map((r) => r[s.metric]);
      const mean = v.reduce((a, b) => a + b, 0) / v.length;
      return { group: g, mean, min: Math.min(...v), max: Math.max(...v), spread: Math.max(...v) - Math.min(...v), n: v.length, v };
    });
    await Plotly.react(f.plot, [
      { type: "bar", name: "mean", x: groups, y: stats.map((x) => x.mean), marker: { color: groups.map((g) => categoryColor(g, groups)), opacity: 0.35 },
        hovertemplate: `${s.group} %{x}<br>mean %{y:.4g}<extra></extra>` },
      { type: "scatter", mode: "markers", name: "one seed", x: stats.flatMap((x) => x.v.map(() => x.group)), y: stats.flatMap((x) => x.v),
        marker: { size: 8, color: TEXT, line: { color: "#ffffff", width: 1 } }, hovertemplate: `${s.group} %{x}<br>${s.metric} %{y:.4g}<extra></extra>` },
    ], plotLayout({ showlegend: false, xaxis: { title: { text: s.group }, type: "category" }, yaxis: { title: { text: s.metric }, rangemode: "tozero" } }), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "group", title: s.group }, { key: "mean", title: "mean", num: true }, { key: "min", title: "lowest", num: true },
      { key: "max", title: "highest", num: true }, { key: "spread", title: "spread", num: true }, { key: "n", title: "seeds", num: true }], stats);
  }
  await draw();
}
