// ROC curves (T3 one class against the rest; T9 unknown against known): the share of positives
// found (true positive rate) against the share of negatives wrongly flagged (false positive
// rate), as the threshold moves. One line per value of a chosen label; the AUC is in the legend.
import { categoryColor, plotLayout, PLOT_CONFIG, TEXT2 } from "../colors.js";
import * as kit from "./bench_kit.js";

export async function render(root, ctx) {
  const s = ctx.state.bench.roc ||= {};
  const names = ctx.desc.labels.map((l) => l.name);
  const multi = ctx.desc.labels.filter((l) => l.values.length > 1).map((l) => l.name);
  const prefer = ctx.test.name === "T9" ? "score" : "model";
  if (!multi.includes(s.lines)) s.lines = multi.includes(prefer) ? prefer : multi[0];
  const fixedNames = () => names.filter((n) => n !== s.lines);
  const f = kit.frame(ctx, root, { id: "bench-roc-plot",
    hint: ctx.test.name === "T9"
      ? "Unknown objects (classes elynx doesn't simulate) against known ones. A curve near the top left catches most unknowns while flagging few known objects; the diagonal is chance."
      : "One class against all others, on the test objects. A curve near the top left finds most of the class while flagging few others; the diagonal is chance." });
  const sel = document.createElement("select");
  sel.setAttribute("aria-label", "Lines by");
  for (const m of multi) sel.append(new Option(m, m));
  sel.value = s.lines;
  sel.addEventListener("change", () => { s.lines = sel.value; ctx.saveState(); ctx.renderAll(); });
  const view = () => ({ metric: "auc", group: s.lines, fixed: kit.fixed(s, fixedNames()) });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Lines by", sel)),
    kit.pickers(ctx, s, fixedNames(), draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_roc`));
  const all = await kit.api(ctx, "/rows");
  if (!root.isConnected) return;

  async function draw() {
    const fx = kit.fixed(s, fixedNames());
    const rows = all.filter((r) => Object.entries(fx).every(([k, v]) => r[k] === undefined || r[k] === null || String(r[k]) === String(v)));
    const keys = kit.values(ctx, s.lines).filter((k) => rows.some((r) => String(r[s.lines]) === k));
    if (!keys.length) { f.status.textContent = "No curve matches these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const curves = keys.map((k) => {
      const rs = rows.filter((r) => String(r[s.lines]) === k);
      return { key: k, auc: rs[0].auc, x: rs.map((r) => r.fpr), y: rs.map((r) => r.tpr) };
    }).sort((a, b) => b.auc - a.auc);
    f.status.textContent = `${curves.length} curve${curves.length > 1 ? "s" : ""}, best AUC ${kit.fmt(curves[0].auc)}.`;
    const traces = curves.map((c) => ({ type: "scatter", mode: "lines", name: `${c.key || "(none)"}: AUC ${c.auc.toFixed(3)}`, x: c.x, y: c.y,
      line: { width: 2, color: categoryColor(c.key, keys) }, hovertemplate: `${c.key}<br>false positive rate %{x:.3f}<br>true positive rate %{y:.3f}<extra></extra>` }));
    traces.push({ type: "scatter", mode: "lines", x: [0, 1], y: [0, 1], name: "chance", line: { dash: "dot", width: 1, color: TEXT2 }, hoverinfo: "skip" });
    await Plotly.react(f.plot, traces, kit.layoutHeight(f.plot, plotLayout({ height: 460, margin: { l: 60, r: 20, t: 20, b: 50 },
      xaxis: { title: { text: "false positive rate" }, range: [0, 1] }, yaxis: { title: { text: "true positive rate" }, range: [0, 1.02] },
      legend: { title: { text: s.lines } } })), PLOT_CONFIG);
    kit.numTable(ctx, f.table, [{ key: "key", title: s.lines }, { key: "auc", title: "AUC", num: true }], curves.map((c) => ({ key: c.key, auc: c.auc })));
  }
  await draw();
}
