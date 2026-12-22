// Confusion matrix (T3, T4, T8, T9): true class (rows) × predicted class (columns), as counts or
// as the share of each row. Click a cell to list its objects, when the test stored them
// (predictions.parquet); elynx objects open in the explorer if their dataset is open.
import { plotLayout, PLOT_CONFIG, SEQUENTIAL } from "../colors.js";
import * as kit from "./bench_kit.js";

const SCALE = [[0, "#f4f8fd"], ...SEQUENTIAL.map(([x, c]) => [0.1 + 0.9 * x, c])];

export async function render(root, ctx) {
  const s = ctx.state.bench.confusion ||= { share: "row" };
  const fixedNames = ctx.desc.labels.map((l) => l.name).filter((n) => !["true", "pred"].includes(n));
  const f = kit.frame(ctx, root, { id: "bench-confusion-plot",
    hint: ctx.test.name === "T9"
      ? "Where the unknown objects go: each row is a class elynx doesn't simulate, each column the known class it was put in. Click a cell for the numbers."
      : "Rows: the true class; columns: the class it was put in. The diagonal is right. Click a cell to list its objects." });
  const share = document.createElement("select");
  share.setAttribute("aria-label", "Show");
  share.append(new Option("share of each row", "row"), new Option("counts", "count"));
  share.value = s.share;
  share.addEventListener("change", () => { s.share = share.value; ctx.saveState(); draw(); });
  const view = () => ({ metric: "n", group: "true", color: "pred", fixed: kit.fixed(s, fixedNames) });
  const list = ctx.el("div", { class: "bench-list" });
  f.controls.append(ctx.el("div", { class: "controls" }, ctx.el("label", {}, "Show", share)),
    kit.pickers(ctx, s, fixedNames, draw, { all: false }), kit.toolbar(ctx, f.plot, view, `${ctx.test.name}_confusion`));
  root.append(list);

  async function draw() {
    list.replaceChildren();
    const cells = await kit.api(ctx, "/aggregate", view());
    if (!root.isConnected) return;
    if (!cells.length) { f.status.textContent = "No rows match these choices."; Plotly.purge(f.plot); f.table.replaceChildren(); return; }
    const rowsK = [...new Set(cells.map((c) => c.group))].sort();
    const colsK = [...new Set([...rowsK.filter((k) => cells.some((c) => c.color === k)), ...cells.map((c) => c.color)])];
    const count = new Map(cells.map((c) => [`${c.group}|${c.color}`, c.mean]));
    const total = new Map(rowsK.map((r) => [r, colsK.reduce((a, c) => a + (count.get(`${r}|${c}`) ?? 0), 0)]));
    const val = (r, c) => { const n = count.get(`${r}|${c}`) ?? 0; return s.share === "row" ? n / (total.get(r) || 1) : n; };
    const ys = rowsK.slice().reverse(); // first class at the top
    const z = ys.map((r) => colsK.map((c) => val(r, c)));
    const n = [...total.values()].reduce((a, b) => a + b, 0);
    f.status.textContent = `${n.toLocaleString("en-US")} objects, ${rowsK.length} true classes. Click a cell to list its objects.`;
    const size = Math.max(360, 24 * Math.max(ys.length, 8) + 160);
    await Plotly.react(f.plot, [{ type: "heatmap", x: colsK, y: ys, z, colorscale: SCALE, zmin: 0, zmax: s.share === "row" ? 1 : undefined,
      texttemplate: s.share === "row" ? "%{z:.2f}" : "%{z:d}", textfont: { size: 10 }, xgap: 1, ygap: 1,
      colorbar: { title: { text: s.share === "row" ? "share" : "count" }, thickness: 12 },
      hovertemplate: `true %{y}<br>put in %{x}<br>${s.share === "row" ? "share %{z:.3f}" : "%{z:d} objects"}<extra></extra>` }],
    kit.layoutHeight(f.plot, plotLayout({ height: size, margin: { l: 130, r: 20, t: 20, b: 130 },
      xaxis: { title: { text: "put in" }, type: "category", tickangle: -45, automargin: true },
      yaxis: { title: { text: "true class" }, type: "category", automargin: true } })), PLOT_CONFIG);
    f.plot.removeAllListeners?.("plotly_click");
    f.plot.on("plotly_click", (ev) => { const p = ev.points?.[0]; if (p) objects(String(p.y), String(p.x)); });
    kit.numTable(ctx, f.table, [{ key: "true", title: "true class" }, { key: "n", title: "objects", num: true }, { key: "right", title: "share right", num: true }, { key: "top", title: "most often put in (other)" }],
      rowsK.map((r) => {
        const other = colsK.filter((c) => c !== r).sort((a, b) => (count.get(`${r}|${b}`) ?? 0) - (count.get(`${r}|${a}`) ?? 0))[0];
        return { true: r, n: total.get(r), right: (count.get(`${r}|${r}`) ?? 0) / (total.get(r) || 1), top: other && count.get(`${r}|${other}`) ? other : "–" };
      }));
  }

  async function objects(t, p) {
    const { el } = ctx;
    if (!ctx.test.predictions) {
      list.replaceChildren(el("p", { class: "hint" }, `${t} put in ${p}: this test doesn't store its objects (only T3, T4 and T8 do).`));
      return;
    }
    let got;
    try {
      got = await ctx.api(`/api/benchmarks/${ctx.folder}/tests/${encodeURIComponent(ctx.test.name)}/predictions`,
        { method: "POST", body: { fixed: { ...kit.fixed(s, fixedNames), true: t, pred: p }, limit: 200 } });
    } catch (e) { list.replaceChildren(el("p", { class: "status" }, String(e.message || e))); return; }
    if (!list.isConnected) return;
    if (!got.n) {
      list.replaceChildren(el("p", { class: "hint" }, `${t} put in ${p}: no objects stored for these choices (objects are stored for the first seed${ctx.test.name === "T3" ? " and full light curves" : ""} only).`));
      return;
    }
    const open = new Map((ctx.state.datasets || []).map((d) => [d.name, d.id]));
    const ids = got.rows.map((r) => r.SNID).join("\n");
    list.replaceChildren(
      el("h3", {}, `${t} put in ${p}: ${got.n.toLocaleString("en-US")} objects${got.n > got.rows.length ? ` (the ${got.rows.length} most confident shown)` : ""}`),
      el("div", { class: "controls" }, el("button", { type: "button", onclick: () => ctx.copyText(ids, "IDs copied") }, "Copy the IDs")),
      el("table", { class: "sortable" },
        el("thead", {}, el("tr", {}, ["dataset", "model", "SNID", "top probability", ""].map((h) => el("th", {}, h)))),
        el("tbody", {}, got.rows.map((r) => el("tr", {},
          el("td", {}, r.DATASET ?? "–"), el("td", {}, r.MODEL ?? "–"), el("td", {}, String(r.SNID)),
          el("td", { class: "num" }, kit.fmt(r.p_max)),
          el("td", {}, open.has(r.DATASET)
            ? el("button", { type: "button", onclick: async () => {
              if (ctx.state.dataset !== open.get(r.DATASET)) {
                ctx.state.dataset = open.get(r.DATASET);
                const sel = document.getElementById("dataset");
                if (sel) sel.value = String(ctx.state.dataset);
                ctx.saveState();
              }
              await ctx.openObject(String(r.SNID));
            } }, "Open")
            : el("button", { type: "button", title: "Open its dataset in the explorer to see it there", onclick: () => ctx.copyText(String(r.SNID), "ID copied") }, "Copy ID")))))));
  }
  await draw();
}
