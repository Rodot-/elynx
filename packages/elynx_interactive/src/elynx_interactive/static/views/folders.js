// "Choose…" next to an export's folder: a small dialog that browses folders (starting at the
// given one, or $ELYNX_OUTPUT_DIR) and returns the chosen path, or null when cancelled.
// It only lists folders; nothing is written until the export itself starts.

export function chooseFolder(ctx, start) {
  const { api, el } = ctx;
  return new Promise((resolve) => {
    const path = el("input", { type: "text", size: 50, "aria-label": "Folder path", spellcheck: "false" });
    const list = el("ul", { class: "folder-list", "aria-label": "Sub-folders" });
    const err = el("p", { class: "error", role: "alert" });
    const up = el("button", { type: "button" }, "Up");
    let current = null;
    const close = (value) => { d.close(); d.remove(); resolve(value); };

    async function go(p) {
      err.textContent = "";
      try {
        current = await api(`/api/browse?missing_ok=true${p ? `&path=${encodeURIComponent(p)}` : ""}`);
      } catch (e) { err.textContent = e.message; return; }
      // A folder that doesn't exist yet is fine: the export makes it.
      if (current.missing) err.textContent = "This folder doesn't exist yet; the export will make it. Below: its nearest existing folder.";
      path.value = current.path;
      up.disabled = !current.parent;
      list.replaceChildren(...current.folders.map((f) => el("li", {},
        el("button", { type: "button", class: "link", onclick: () => go(f.path) }, f.name))));
      if (!current.folders.length) list.append(el("li", { class: "hint" }, "(no sub-folders)"));
    }

    up.addEventListener("click", () => current?.parent && go(current.parent));
    const d = el("dialog", { class: "choose-folder", "aria-label": "Choose a folder" },
      el("h2", {}, "Choose a folder"),
      el("form", { class: "controls", onsubmit: (e) => { e.preventDefault(); go(path.value.trim()); } }, up, path,
        el("button", { type: "submit" }, "Go")),
      list, err,
      el("div", { class: "actions" },
        el("button", { type: "button", class: "primary", onclick: () => close(path.value.trim() || null) }, "Use this folder"),
        el("button", { type: "button", onclick: () => close(null) }, "Cancel")));
    d.addEventListener("cancel", (e) => { e.preventDefault(); close(null); });
    document.body.append(d);
    d.showModal();
    go(start || null);
  });
}
