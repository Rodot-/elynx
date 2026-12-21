// T8 (and T8nn): a matrix of held-out survey (rows) × training set (columns), coloured by a
// metric (mean over seeds). Other labels (level, model) are fixed to one value.

import { SEQUENTIAL, plotLayout, PLOT_CONFIG } from "../colors.js";

export async function render(root, ctx) {
  const { api, el, state, saveState, test, folder, table, desc } = ctx;
  const m = state.bench.matrix ||= {};
  if (!desc.metrics.includes(m.metric)) m.metric = desc.metrics.includes("balanced_accuracy") ? "balanced_accuracy" : desc.metrics[0];
  const others = desc.labels.filter((l) => !["held_out", "train"].includes(l.name) && l.values.length > 1);
  const sel = (name, values, value, onchange) => {
    const s = document.createElement("select");
    s.setAttribute("aria-label", name);
    for (const v of values) s.append(new Option(v, v));
    s.value = value;
    s.addEventListener("change", () => onchange(s.value));
    return el("label", {}, name, s);
  };
  for (const l of others) if (!l.values.includes(m[l.name])) m[l.name] = l.values[0];
  const plotDiv = el("div", { class: "plot bench", id: "bench-matrix-plot" });
  root.append(
    el("p", { class: "hint" }, "Rows: the survey whose objects were held out and tested on. Columns: what the model was trained on (see the report for what each training set holds). Mean over seeds."),
    el("div", { class: "controls" },
      sel("Metric", desc.metrics, m.metric, (v) => { m.metric = v; draw(); }),
      others.map((l) => sel(l.name, l.values, m[l.name], (v) => { m[l.name] = v; draw(); }))),
    plotDiv);
  const rows = desc.labels.find((l) => l.name === "held_out")?.values ?? [];
  const cols = [...(desc.labels.find((l) => l.name === "train")?.values ?? [])].sort();

  async function draw() {
    saveState();
    const fixed = Object.fromEntries(others.map((l) => [l.name, m[l.name]]));
    const cells = await api(`/api/benchmarks/${folder}/tests/${encodeURIComponent(test.name)}/tables/${table}/aggregate`,
      { method: "POST", body: { metric: m.metric, group: "held_out", color: "train", fixed } });
    const look = new Map(cells.map((c) => [`${c.group}|${c.color}`, c]));
    const usedRows = rows.filter((r) => cols.some((c) => look.has(`${r}|${c}`)));
    const usedCols = cols.filter((c) => usedRows.some((r) => look.has(`${r}|${c}`)));
    const z = usedRows.map((r) => usedCols.map((c) => look.get(`${r}|${c}`)?.mean ?? null));
    const n = usedRows.map((r) => usedCols.map((c) => look.get(`${r}|${c}`)?.n ?? 0));
    await Plotly.react(plotDiv, [{
      type: "heatmap", x: usedCols, y: usedRows, z, customdata: n, colorscale: SEQUENTIAL,
      texttemplate: "%{z:.2f}", hoverongaps: false, xgap: 2, ygap: 2,
      colorbar: { title: { text: m.metric } },
      hovertemplate: `held out %{y}<br>trained on %{x}<br>${m.metric} %{z:.4g}<br>%{customdata} rows<extra></extra>`,
    }], plotLayout({
      xaxis: { title: { text: "trained on" }, type: "category", side: "top" },
      yaxis: { title: { text: "held-out survey" }, type: "category", autorange: "reversed" },
      margin: { l: 110, r: 20, t: 60, b: 30 },
    }), PLOT_CONFIG);
  }
  await draw();
}
