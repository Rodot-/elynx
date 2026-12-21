// "Export data…": the dialog behind the Datasets page's and the explorer's data-export buttons.
// It starts `elynx export-selection` as a recorded run (shown on the Runs page): with chosen
// objects it first makes a smaller dataset of them (kept), then each chosen format.
// Nothing is written before the confirmation; a folder that would be replaced is named first.

function size(bytes) {
  if (bytes >= 1e9) return `${(bytes / 1e9).toFixed(1)} GB`;
  if (bytes >= 1e6) return `${(bytes / 1e6).toFixed(0)} MB`;
  return `${Math.max(1, Math.round(bytes / 1e3))} kB`;
}

export async function dataExportDialog(ctx, { snids = null, label = "the whole dataset" } = {}) {
  const { api, el, toast, copyText, state, confirmBox } = ctx;
  const info = await api("/api/exports/data/formats");
  const ds = state.datasets.find((d) => d.id === state.dataset);
  const stamp = new Date().toISOString().slice(0, 10);
  const boxes = info.formats.map((f) => {
    const cb = el("input", { type: "checkbox", value: f.key, disabled: !f.available });
    return el("label", { class: "check-row" }, cb, el("span", {}, el("strong", {}, f.title), " ",
      el("span", { class: "hint" }, f.available ? f.note : `not installed here: needs ${f.install}`)));
  });
  const name = el("input", { type: "text", "aria-label": "Export name", spellcheck: "false",
    value: `${(ds?.name || "dataset").replace(/[^A-Za-z0-9_.-]/g, "_")}_${snids ? "selection" : "all"}_${stamp}` });
  const folder = el("input", { type: "text", size: 50, "aria-label": "Folder", spellcheck: "false", value: info.folder });
  const summary = el("div", { class: "export-summary", "aria-live": "polite" });
  const err = el("p", { class: "error", role: "alert" });
  const startBtn = el("button", { type: "button", class: "primary", disabled: true }, "Start export");
  const chosen = () => boxes.map((b) => b.querySelector("input")).filter((i) => i.checked).map((i) => i.value);
  const body = () => ({ dataset: state.dataset, snids, formats: chosen(), name: name.value.trim(), folder: folder.value.trim() });
  let last = null;

  async function preview() {
    err.textContent = "";
    last = null;
    startBtn.disabled = true;
    if (!chosen().length) { summary.replaceChildren(el("p", { class: "hint" }, "Choose one or more formats.")); return; }
    try {
      const p = await api("/api/exports/data/preview", { method: "POST", body: body() });
      last = p;
      summary.replaceChildren(...[
        el("p", {}, `${p.objects.toLocaleString()} objects; steps: ${p.steps.join(" → ")}. `,
          `About ${size(p.disk_bytes)} (rough), ${size(p.free_bytes)} free.`),
        p.existing.length ? el("p", { class: "warn" }, `Already in ${p.folder}: ${p.existing.join(", ")}. Starting will ask before replacing them.`) : null,
        p.warnings.length ? el("ul", { class: "warn" }, p.warnings.map((w) => el("li", {}, w))) : null,
        el("div", { class: "cmd" }, el("code", {}, p.command),
          el("button", { type: "button", onclick: () => copyText(p.command, "Command copied") }, "Copy")),
      ].filter(Boolean));
      startBtn.disabled = p.missing.length > 0;
    } catch (e) { summary.replaceChildren(); err.textContent = e.message; }
  }

  async function start(overwrite = false) {
    if (!last) return;
    if (!overwrite && !(await confirmBox("Start the export?", [el("pre", {}, last.command),
      el("p", {}, "It runs in the background and shows on the Runs page; you can close this page.")], "Start"))) return;
    let r;
    try {
      r = await api("/api/exports/data", { method: "POST", body: { ...body(), overwrite, confirmed: true } });
    } catch (e) { err.textContent = e.message; return; }
    if (r.exists) {
      if (await confirmBox("Replace existing folders?",
        `${r.folder} already has ${r.existing.join(", ")}, not made by this export. Starting will delete and remake them.`,
        "Replace and start", { danger: true })) await start(true);
      return;
    }
    toast(`Export started (run ${r.run_id})`);
    d.close(); d.remove();
    state.page = "runs";
    state.runs = { ...(state.runs || {}), selected: r.run_id };
    ctx.saveState();
    ctx.renderAll();
  }

  for (const b of boxes) b.querySelector("input").addEventListener("change", preview);
  name.addEventListener("change", preview);
  folder.addEventListener("change", preview);
  startBtn.addEventListener("click", () => start(false));
  const d = el("dialog", { class: "export", "aria-label": "Export data" },
    el("h2", {}, `Export data: ${label}`),
    el("p", { class: "hint" }, snids
      ? "First a smaller dataset of only these objects is made (it is kept: SUBSET), then each format from it."
      : "Each format is made from the dataset itself (it isn't changed)."),
    el("fieldset", {}, el("legend", {}, "Formats"), boxes),
    el("div", { class: "form-grid" }, el("label", { class: "field" }, "Name", name), el("label", { class: "field" }, "Folder", el("span", {}, folder, " ",
      el("button", { type: "button", onclick: async () => {
        const p = await (await import("./folders.js")).chooseFolder(ctx, folder.value.trim());
        if (p) { folder.value = p; preview(); }
      } }, "Choose…")))),
    summary, err,
    el("div", { class: "actions" }, startBtn,
      el("button", { type: "button", onclick: () => { d.close(); d.remove(); } }, "Close")));
  document.body.append(d);
  d.showModal();
  await preview();
  return d;
}
