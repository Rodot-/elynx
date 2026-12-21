// "Export for a paper": the shared dialog behind every page's export button.
// It shows what the export will contain (nothing written), then writes the folder
// ($ELYNX_OUTPUT_DIR/exports/latex/<name>), optionally checks that preview.tex compiles, and
// offers a zip. The same export runs without the browser: elynx export-latex view.json -o DIR.

export async function exportDialog(ctx, view, title) {
  const { api, el, toast, copyText } = ctx;
  const info = await api("/api/export/styles");
  const styles = Object.entries(info.styles).filter(([k]) => k !== "siunitx");
  const stamp = new Date().toISOString().slice(0, 10);
  const opts = { style: styles.find(([, s]) => s.available)?.[0] || "plain", siunitx: info.styles.siunitx.available };

  const styleSel = el("select", { "aria-label": "Journal style" }, styles.map(([k, s]) =>
    el("option", { value: k, selected: k === opts.style }, s.title + (s.available ? "" : " (class not installed)"))));
  const styleNote = el("p", { class: "hint" });
  const siBox = el("input", { type: "checkbox", checked: opts.siunitx, disabled: !info.styles.siunitx.available });
  const width = el("select", { "aria-label": "Figure width" },
    el("option", { value: "single" }, "One column"), el("option", { value: "double" }, "Both columns"));
  const name = el("input", { type: "text", "aria-label": "Export name", value: `${view.kind}_${stamp}`, spellcheck: "false" });
  const compile = el("input", { type: "checkbox", checked: true });
  const list = el("div", { class: "export-files" });
  const result = el("div", { class: "export-result" });
  const err = el("p", { class: "error", role: "alert" });

  const body = () => ({
    view: { ...view, width: width.value }, style: styleSel.value, siunitx: siBox.checked,
    name: name.value.trim(), compile: compile.checked,
  });

  async function preview() {
    err.textContent = "";
    const s = info.styles[styleSel.value];
    styleNote.textContent = s.available ? `Uses ${s.class}.cls and ${s.bst}.bst.`
      : `${s.title} isn't installed here: the files are still written, but preview.tex won't compile until you install ${s.install}.`;
    list.replaceChildren(el("p", { class: "status" }, "Making the preview…"));
    try {
      const r = await api("/api/export/preview", { method: "POST", body: body() });
      const tex = r.files.find((f) => f.name.endsWith(".tex") && !["preview.tex", "macros.tex"].includes(f.name));
      list.replaceChildren(...[
        el("table", { class: "data" }, el("tbody", {}, r.files.map((f) => el("tr", {},
          el("td", {}, el("code", {}, f.name)), el("td", { class: "num" }, `${(f.bytes / 1024).toFixed(1)} kB`))))),
        r.notes.length ? el("ul", { class: "warn" }, r.notes.map((n) => el("li", {}, n))) : null,
        tex ? el("details", { open: true }, el("summary", {}, tex.name), el("pre", { class: "yaml" }, tex.text)) : null,
      ].filter(Boolean));
    } catch (e) { list.replaceChildren(); err.textContent = e.message; }
  }

  async function write(overwrite = false) {
    err.textContent = "";
    let r;
    try {
      r = await api("/api/export", { method: "POST", body: { ...body(), overwrite } });
    } catch (e) { err.textContent = e.message; return; }
    if (r.exists) {
      if (await ctx.confirmBox("Replace the files?", r.detail, "Replace", { danger: true })) await write(true);
      return;
    }
    const inputs = r.inputs.map((i) => `\\input{${i}}`).join("\n");
    result.replaceChildren(
      el("p", {}, "Written to ", el("code", {}, r.folder),
        r.compiled ? (r.compiled.ok ? " — preview.tex compiles." : " — preview.tex did not compile: " + r.compiled.errors.slice(0, 2).join("; ")) : ""),
      el("div", { class: "actions" },
        el("a", { class: "button", href: "/api/export/zip?folder=" + encodeURIComponent(r.folder), download: "" }, "Download zip"),
        el("button", { type: "button", onclick: () => copyText(r.folder, "Folder copied") }, "Copy folder"),
        el("button", { type: "button", onclick: () => copyText(inputs, "\\input lines copied") }, "Copy \\input lines"),
        el("button", { type: "button", onclick: () => copyText(`elynx export-latex ${r.folder}/view.json -o NEW_FOLDER`, "Command copied") }, "Copy command to remake")));
    toast("Export written");
  }

  styleSel.addEventListener("change", preview);
  siBox.addEventListener("change", preview);
  width.addEventListener("change", preview);
  const d = el("dialog", { class: "export", "aria-label": "Export for a paper" },
    el("h2", {}, "Export for a paper: " + title),
    el("p", { class: "hint" }, "LaTeX snippets, figures (PDF), a .bib of the references used and a preview.tex of the chosen style. Numbers come from the data; nothing is typed by hand."),
    el("div", { class: "form-grid" },
      el("label", { class: "field" }, "Style", styleSel),
      ["figure", "object"].includes(view.kind) ? el("label", { class: "field" }, "Figure width", width) : null,
      el("label", { class: "field" }, siBox, " Units with siunitx", info.styles.siunitx.available ? "" : el("span", { class: "hint" }, ` (install ${info.styles.siunitx.install})`)),
      el("label", { class: "field" }, "Name", name),
      el("label", { class: "field" }, compile, " Check that preview.tex compiles")),
    styleNote, list, err, result,
    el("p", { class: "hint" }, "Folder: ", el("code", {}, info.folder + "/<name>")),
    el("div", { class: "actions" },
      el("button", { type: "button", class: "primary", onclick: () => write(false) }, "Write files"),
      el("button", { type: "button", onclick: () => { d.close(); d.remove(); } }, "Close")));
  document.body.append(d);
  d.showModal();
  await preview();
  return d;
}
