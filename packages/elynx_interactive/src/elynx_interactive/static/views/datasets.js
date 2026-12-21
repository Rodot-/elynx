// Dataset overview: classes, surveys, optional parts (with the command that adds a missing one),
// how it was made (recipe, rebuild command).

function bytes(n) {
  const u = ["B", "kB", "MB", "GB", "TB"];
  let i = 0;
  while (n >= 1000 && i < u.length - 1) { n /= 1000; i += 1; }
  return `${n.toFixed(n < 10 && i ? 1 : 0)} ${u[i]}`;
}

const PART_NAMES = {
  spectra: "4MOST spectra", host_spectra: "Host spectra", truth_grid: "Noiseless light curves (half-day grid)",
  host_images: "Host images", made_up_surveys: "Made-up (randomized) surveys", recipe: "Recipe (how it was made)",
};

export async function render(root, ctx) {
  const { api, state, el, copyText } = ctx;
  root.append(el("p", { class: "status" }, "Loading…"));
  const s = await api(`/api/datasets/${state.dataset}/summary`);
  root.replaceChildren();
  root.append(el("div", { class: "card" },
    el("h2", {}, s.name),
    el("button", { type: "button", class: "export-btn", onclick: async () => {
      const { exportDialog } = await import("./export.js");
      exportDialog(ctx, { kind: "dataset", dataset: state.dataset }, s.name);
    } }, "Export for a paper…"),
    el("button", { type: "button", class: "export-btn", title: "HATS, dozynki, alerts or SELDON files of the whole dataset", onclick: async () => {
      const { dataExportDialog } = await import("./dataexport.js");
      dataExportDialog(ctx, { label: s.name });
    } }, "Export data…"),
    el("p", { class: "status" }, s.path),
    el("table", { class: "facts" }, el("tbody", {},
      el("tr", {}, el("th", {}, "Objects"), el("td", { class: "num" }, s.objects.toLocaleString())),
      el("tr", {}, el("th", {}, "Classes"), el("td", { class: "num" }, Object.keys(s.models).length)),
      el("tr", {}, el("th", {}, "Real surveys"), el("td", {}, s.surveys.join(", "))),
      s.made_up_surveys.length ? el("tr", {}, el("th", {}, "Made-up surveys"), el("td", {},
        `${s.made_up_surveys.length}: ${s.made_up_surveys[0]} … ${s.made_up_surveys[s.made_up_surveys.length - 1]}`)) : null,
      el("tr", {}, el("th", {}, "Size on disk"), el("td", { class: "num" }, bytes(s.size_bytes))),
      el("tr", {}, el("th", {}, "Made with"), el("td", {}, `elynx ${s.elynx_version ?? "?"}`,
        s.git ? ` (git ${s.git})` : "", s.created ? `, ${s.created}` : "")),
      s.subset_of ? el("tr", {}, el("th", {}, "Subset of"), el("td", {}, String(s.subset_of).slice(0, 200))) : null,
    ))));

  const parts = el("tbody");
  for (const [k, p] of Object.entries(s.parts)) {
    parts.append(el("tr", {},
      el("td", {}, PART_NAMES[k] || k),
      el("td", {}, p.present ? "yes" : el("span", { class: "missing" }, "not added")),
      el("td", {}, p.add ? el("span", {}, el("code", {}, p.add), " ",
        el("button", { type: "button", onclick: () => copyText(p.add, "Command copied") }, "Copy")) : "")));
  }
  root.append(el("div", { class: "card" }, el("h3", {}, "Parts"),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Part"), el("th", {}, "Present"),
      el("th", {}, "To add it"))), parts)));

  const counts = Object.entries(s.models).sort((a, b) => b[1] - a[1]);
  const max = Math.max(...counts.map((c) => c[1]), 1);
  const rows = counts.map(([m, n]) => el("tr", {},
    el("td", {}, el("a", { href: "#", onclick: (e) => {
      e.preventDefault();
      state.page = "explorer";
      state.view.filters = [{ column: "MODEL", values: [m] }];
      ctx.saveState();
      ctx.renderAll();
    } }, m)),
    el("td", { class: "num" }, n.toLocaleString()),
    el("td", { style: "width:40%" }, el("div", {
      style: `height:.7rem;width:${(100 * n) / max}%;background:var(--accent);border-radius:0 4px 4px 0`,
      title: `${n} objects`,
    }))));
  root.append(el("div", { class: "card" }, el("h3", {}, "Classes"),
    el("p", { class: "hint" }, "Click a class to see only its objects in the explorer."),
    el("table", {}, el("thead", {}, el("tr", {}, el("th", {}, "Class"), el("th", {}, "Objects"), el("th", {}, ""))),
      el("tbody", {}, rows))));

  const how = el("div", { class: "card" }, el("h3", {}, "How it was made"));
  root.append(how);
  const r = await api(`/api/datasets/${state.dataset}/recipe`);
  if (r.rebuild) {
    how.append(el("p", {}, "Make it again from its recipe: ", el("code", {}, r.rebuild), " ",
      el("button", { type: "button", onclick: () => copyText(r.rebuild, "Command copied") }, "Copy")));
  } else {
    how.append(el("p", { class: "missing" }, "No recipe: made before elynx 0.4."));
  }
  if (r.recipe) how.append(el("details", {}, el("summary", {}, "Recipe (A_RECIPE.yaml)"), el("pre", {}, r.recipe)));
  if (r.history) how.append(el("details", {}, el("summary", {}, "History (A_HISTORY.TXT)"), el("pre", {}, r.history)));
}
