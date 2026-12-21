// "Export table…" (#154 part 3): chosen columns (dataset and new ones) of the objects the
// explorer shows, as CSV, Parquet, FITS or ECSV in a new folder, with view.json and README.md.
// Small tables are written by the dashboard with a progress bar; large ones become a recorded
// run (Runs page). Nothing is written before the confirmation; files to replace are named first.

function size(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

export async function tableExportDialog(ctx, { view, columns }) {
  const { api, el, toast, copyText, state, confirmBox } = ctx;
  const info = await api("/api/exports/table/formats");
  const ds = state.datasets.find((d) => d.id === state.dataset);
  const stamp = new Date().toISOString().slice(0, 10);
  const start = new Set(["SNID", "MODEL", view.x, view.y, view.color, ...(view.computed || []).map((c) => c.name)]);
  const usable = columns.filter((c) => c.name !== "SKY");
  const colBoxes = usable.map((c) => {
    const cb = el("input", { type: "checkbox", value: c.name, checked: start.has(c.name) });
    return el("label", { class: "check-row col-row", "data-name": c.name.toLowerCase() }, cb,
      el("span", {}, c.computed ? el("em", {}, c.name) : c.name));
  });
  const search = el("input", { type: "search", placeholder: "Search columns", "aria-label": "Search columns",
    oninput: () => { const q = search.value.toLowerCase(); for (const r of colBoxes) r.hidden = !r.dataset.name.includes(q); } });
  const fmtBoxes = info.formats.map((f, i) => {
    const cb = el("input", { type: "checkbox", value: f.key, checked: i === 0 });
    return el("label", { class: "check-row" }, cb, el("span", {}, el("strong", {}, f.key.toUpperCase()), " ", el("span", { class: "hint" }, `${f.file}: ${f.note}`)));
  });
  const faded = el("input", { type: "checkbox" });
  const empty = el("input", { type: "checkbox" });
  const name = el("input", { type: "text", "aria-label": "Export name", spellcheck: "false",
    value: `${(ds?.name || "dataset").replace(/[^A-Za-z0-9_.-]/g, "_")}_table_${stamp}` });
  const folder = el("input", { type: "text", size: 50, "aria-label": "Folder", spellcheck: "false", value: info.folder });
  const chooseBtn = el("button", { type: "button", onclick: async () => {
    const { chooseFolder } = await import("./folders.js");
    const p = await chooseFolder(ctx, folder.value.trim());
    if (p) { folder.value = p; preview(); }
  } }, "Choose…");
  const summary = el("div", { class: "export-summary", "aria-live": "polite" });
  const bar = el("progress", { max: 1, value: 0, hidden: true, "aria-label": "Export progress" });
  const barText = el("span", { class: "hint", "aria-live": "polite" });
  const err = el("p", { class: "error", role: "alert" });
  const startBtn = el("button", { type: "button", class: "primary", disabled: true }, "Export");
  const ticked = (boxes) => boxes.map((b) => b.querySelector("input")).filter((i) => i.checked).map((i) => i.value);
  const body = () => ({ dataset: state.dataset, view, columns: ticked(colBoxes), formats: ticked(fmtBoxes),
    include_faded: faded.checked, missing_empty: empty.checked, name: name.value.trim(), folder: folder.value.trim() });
  let last = null;
  let asked = 0; // only the newest preview is shown (an older, slower answer is dropped)

  async function preview() {
    const mine = ++asked;
    err.textContent = "";
    last = null;
    startBtn.disabled = true;
    try {
      const p = await api("/api/exports/table/preview", { method: "POST", body: body() });
      if (mine !== asked) return;
      last = p;
      summary.replaceChildren(...[
        el("p", {}, `${p.rows.toLocaleString()} rows (of ${p.total.toLocaleString()} objects) × ${p.columns} columns; about ${size(p.bytes)}, ${size(p.free_bytes)} free. `,
          p.mode === "run" ? "Large: it will run in the background (Runs page)." : "Written now, with a progress bar."),
        p.existing.length ? el("p", { class: "warn" }, `Already in ${p.folder}: ${p.existing.join(", ")}. Exporting will ask before replacing them.`) : null,
        p.warnings.length ? el("ul", { class: "warn" }, p.warnings.map((w) => el("li", {}, w))) : null,
        el("div", { class: "cmd" }, el("code", {}, p.command),
          el("button", { type: "button", onclick: () => copyText(p.command, "Command copied") }, "Copy")),
      ].filter(Boolean));
      startBtn.disabled = false;
    } catch (e) { if (mine === asked) { summary.replaceChildren(); err.textContent = e.message; } }
  }

  async function follow(job) {
    bar.hidden = false;
    for (;;) {
      const j = await api(`/api/exports/table/jobs/${job}`);
      bar.value = j.fraction;
      barText.textContent = `${Math.round(j.fraction * 100)}%: ${j.step}`;
      if (j.state === "finished") {
        toast(`Table written to ${j.folder}`);
        summary.replaceChildren(el("p", {}, "Written:"), el("ul", {}, j.files.map((f) => el("li", {}, el("code", {}, f)))));
        return;
      }
      if (j.state === "failed") { err.textContent = `Export failed: ${j.error}`; return; }
      await new Promise((r) => setTimeout(r, 300));
    }
  }

  async function run(overwrite = false) {
    if (!last) return;
    if (!overwrite) {
      const lines = [el("p", {}, `${last.rows.toLocaleString()} rows × ${last.columns} columns into ${last.folder}.`),
        ...last.warnings.map((w) => el("p", { class: "warn" }, w))];
      if (!(await confirmBox("Export the table?", lines, "Export"))) return;
    }
    let r;
    try {
      r = await api("/api/exports/table", { method: "POST", body: { ...body(), overwrite, confirmed: true } });
    } catch (e) { err.textContent = e.message; return; }
    if (r.exists) {
      if (await confirmBox("Replace existing files?", `${r.folder} already has ${r.existing.join(", ")}. Exporting will replace them.`,
        "Replace and export", { danger: true })) await run(true);
      return;
    }
    startBtn.disabled = true;
    if (r.run_id) {
      toast(`Export started (run ${r.run_id})`);
      d.close(); d.remove();
      state.page = "runs";
      state.runs = { ...(state.runs || {}), selected: r.run_id };
      ctx.saveState();
      ctx.renderAll();
      return;
    }
    await follow(r.job);
  }

  for (const b of [...colBoxes, ...fmtBoxes]) b.querySelector("input").addEventListener("change", preview);
  for (const x of [faded, empty, name, folder]) x.addEventListener("change", preview);
  startBtn.addEventListener("click", () => run(false));
  const d = el("dialog", { class: "export table-export", "aria-label": "Export table" },
    el("h2", {}, "Export table"),
    el("p", { class: "hint" }, "The chosen columns of the objects this view shows (on the plot and passing its filters), in a new folder with view.json and README.md. The dataset isn't changed."),
    el("fieldset", { class: "columns-pick" }, el("legend", {}, "Columns"), search, el("div", { class: "col-list" }, colBoxes)),
    el("fieldset", {}, el("legend", {}, "Formats"), fmtBoxes),
    el("fieldset", {}, el("legend", {}, "Options"),
      el("label", { class: "check-row" }, faded, el("span", {}, el("strong", {}, "Include faded objects"), " ",
        el("span", { class: "hint" }, "those that fail only a faded filter, with a FADED column (true/false)"))),
      el("label", { class: "check-row" }, empty, el("span", {}, el("strong", {}, "Write missing values as empty"), " ",
        el("span", { class: "hint" }, "fillers such as -999 become NaN; otherwise they are kept as stored")))),
    el("div", { class: "form-grid" }, el("label", { class: "field" }, "Name", name),
      el("label", { class: "field" }, "Folder", el("span", {}, folder, " ", chooseBtn))),
    summary, el("div", { class: "progress-row" }, bar, " ", barText), err,
    el("div", { class: "actions" }, startBtn,
      el("button", { type: "button", onclick: () => { d.close(); d.remove(); } }, "Close")));
  document.body.append(d);
  d.showModal();
  // The location: asked for at once, starting at the default folder.
  const { chooseFolder } = await import("./folders.js");
  const p = await chooseFolder(ctx, info.folder);
  if (p) folder.value = p;
  await preview();
  return d;
}
