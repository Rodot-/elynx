// T3 "gap closed": how much of the gap between a class-frequency guess and training on ELAsTiCC
// itself is closed by training on elynx and testing on ELAsTiCC.
// gap_closed = (transfer - guess) / (upper - guess): 0 = no better than guessing, 1 = as good as
// training on ELAsTiCC. One bar per model, coloured by feature set, for one window and level.

import { categoryColor, plotLayout, PLOT_CONFIG, GRID, TEXT2 } from "../colors.js";

export async function render(root, ctx) {
  const { api, el, state, saveState, test, folder, table, desc } = ctx;
  const label = (n) => desc.labels.find((l) => l.name === n);
  const g = state.bench.gap ||= {};
  const pick = (name) => {
    const l = label(name);
    if (!l) return null;
    if (!l.values.includes(g[name])) g[name] = l.values[0];
    const s = document.createElement("select");
    s.setAttribute("aria-label", name);
    for (const v of l.values) s.append(new Option(v, v));
    s.value = g[name];
    s.addEventListener("change", () => { g[name] = s.value; saveState(); draw(); });
    return el("label", {}, name, s);
  };
  const plotDiv = el("div", { class: "plot bench", id: "bench-gap-plot" });
  root.append(
    el("p", { class: "hint" },
      "Gap closed = (transfer − guess) / (upper − guess). 0: training on elynx is no better than guessing ",
      "the most common classes; 1: as good as training on ELAsTiCC itself. Transfer = trained on elynx, tested on ELAsTiCC."),
    el("div", { class: "controls" }, pick("window"), pick("level")),
    plotDiv);
  const features = label("features")?.values ?? [""];

  async function draw() {
    saveState();
    const fixed = Object.fromEntries(["window", "level"].filter(label).map((n) => [n, g[n]]));
    const base = `/api/benchmarks/${folder}/tests/${encodeURIComponent(test.name)}/tables/${table}/aggregate`;
    const cells = await api(base, { method: "POST", body: { metric: "gap_closed", group: "model", color: label("features") ? "features" : null, fixed } });
    const models = label("model")?.values ?? [""];
    const traces = features.filter((f) => cells.some((c) => c.color === f)).map((f) => {
      const cs = models.map((m) => cells.find((c) => c.group === m && c.color === f)).filter(Boolean);
      return { type: "bar", name: f || "gap closed", x: cs.map((c) => c.group), y: cs.map((c) => c.mean),
        marker: { color: categoryColor(f, features) },
        hovertemplate: `model %{x}<br>features ${f}<br>gap closed %{y:.3f}<extra></extra>` };
    });
    const ref = (y, text) => ({ type: "line", xref: "paper", x0: 0, x1: 1, y0: y, y1: y, line: { color: TEXT2, width: 1, dash: "dot" }, label: { text, textposition: "end", font: { size: 11, color: TEXT2 } } });
    await Plotly.react(plotDiv, traces, plotLayout({
      barmode: "group", bargap: 0.3, legend: { title: { text: "features" } },
      xaxis: { title: { text: "model" }, type: "category", gridcolor: GRID },
      yaxis: { title: { text: "gap closed" }, range: [Math.min(0, ...cells.map((c) => c.mean)) - 0.05, Math.max(1.05, ...cells.map((c) => c.mean))], gridcolor: GRID },
      shapes: [ref(0, "as good as guessing"), ref(1, "as good as training on ELAsTiCC")],
    }), PLOT_CONFIG);
  }
  await draw();
}
