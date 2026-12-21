// New run: make a run file from a form, see estimates, save it, and start runs (step 5 of #144).
// The settings form is drawn from configs/schema.yaml (/api/builder/info) and the command forms
// from the command line's own options (/api/builder/commands/NAME), so new settings and options
// appear here without changes. Nothing starts without a confirmation that shows the exact command.

import { duration } from "./runs.js";

const gb = (b) => (b === null || b === undefined ? "–" : b >= 1e12 ? `${(b / 1e12).toFixed(1)} TB` : `${(b / 1e9).toFixed(b < 1e10 ? 2 : 0)} GB`);
const range = (r, f) => (r ? `${f(r[0])} to ${f(r[1])}` : "not known yet");
const show = (v) => (v === null ? "off" : typeof v === "object" ? JSON.stringify(v) : String(v));

export function estimateTable(el, e) {
  if (!e) return el("p", { class: "hint" }, "No estimate for this command.");
  if (e.error) return el("p", { class: "error" }, `No estimate: ${e.error}`);
  const rows = [
    ["Objects", e.objects === null ? "not known yet" : `${e.objects.toLocaleString()}${e.exact_sizes === false ? " (rough: see below)" : ""}`],
    ["Disk", range(e.disk_bytes, gb)],
    ["Time", range(e.seconds, duration) + (e.seconds ? ` with ${e.jobs} worker${e.jobs === 1 ? "" : "s"}` : "")],
    ["Memory", range(e.memory_bytes, gb)],
  ];
  return el("div", {},
    el("table", { class: "facts" }, el("tbody", {}, rows.map(([k, v]) => el("tr", {}, el("th", {}, k), el("td", {}, v))))),
    el("ul", { class: "hint" }, e.notes.map((n) => el("li", {}, n))));
}

export async function render(root, ctx) {
  const { api, state, el, saveState, toast, confirmBox, copyText } = ctx;
  const b = state.builder;
  const info = await api("/api/builder/info");
  const byKey = Object.fromEntries(info.settings.map((s) => [s.key, s]));

  // ------------------------------------------------------------------ 1. settings
  const sourceSel = el("select", { "aria-label": "Start from" },
    info.sources.map((s, i) => el("option", { value: i }, s.label)));
  const si = info.sources.findIndex((s) => b.source && s.kind === b.source.kind && s.path === b.source.path);
  sourceSel.value = String(si >= 0 ? si : 0);
  const loadBtn = el("button", { type: "button" }, "Load");
  const startNote = el("p", { class: "hint" });
  const common = el("div", { class: "form-grid" });
  const all = el("div");
  const problemsBox = el("div");
  const estBox = el("div");
  const yamlPre = el("pre", { class: "yaml", "aria-label": "Run file text" });
  const diffBox = el("div");
  const jobsIn = el("input", { type: "number", min: 1, max: 16, size: 4, "aria-label": "Workers for the estimate" });

  function field(s) {
    const id = "set-" + s.key.replace(/[^a-z0-9]/gi, "-");
    const v = b.form[s.key] ?? "";
    const dflt = show(s.default);
    let input;
    if (s.type === "bool" || s.type === "choice" || s.type === "section") {
      const opts = s.type === "bool" ? ["true", "false"] : s.type === "section" ? ["null", "{}"] : s.choices.map((c) => (c === null ? "null" : String(c)));
      const label = (o) => (s.type === "section" ? (o === "{}" ? "on" : "off") : o === "null" ? "off" : o);
      input = el("select", { id }, el("option", { value: "" }, `default (${s.type === "section" ? (s.default === null ? "off" : "on") : dflt})`),
        opts.map((o) => el("option", { value: o }, label(o))));
      input.value = v;
    } else if (["list", "dict", "any"].includes(s.type)) {
      input = el("input", { id, type: "text", value: v, placeholder: dflt, size: 30, spellcheck: "false" });
    } else {
      input = el("input", { id, type: "text", inputmode: ["int", "float"].includes(s.type) ? "decimal" : null, value: v, placeholder: dflt, size: 14, spellcheck: "false" });
    }
    input.dataset.key = s.key;
    input.addEventListener("change", () => {
      if (input.value === "") delete b.form[s.key]; else b.form[s.key] = input.value;
      saveState();
      mark(input, s);
      refresh();
    });
    const wrap = el("label", { for: id, class: "field", title: s.key },
      el("span", { class: "field-name" }, el("code", {}, s.key), s.unit ? el("span", { class: "hint" }, ` [${s.unit}]`) : null),
      input, el("span", { class: "hint field-help" }, s.help));
    mark(input, s);
    return wrap;
  }
  function mark(input, s) {
    const changed = (b.form[s.key] ?? "") !== (b.startForm?.[s.key] ?? "");
    input.closest?.("label")?.classList.toggle("changed", changed);
    input.parentElement?.classList.toggle("changed", changed);
  }
  function drawForm() {
    common.replaceChildren(...info.settings.filter((s) => s.common).map(field));
    all.replaceChildren(...info.groups.map((g) => {
      const rows = info.settings.filter((s) => s.group === g && !s.common);
      return rows.length ? el("fieldset", {}, el("legend", {}, g), el("div", { class: "form-grid" }, rows.map(field))) : null;
    }).filter(Boolean));
  }

  let timer = null;
  let checked = null;
  function refresh() {
    clearTimeout(timer);
    timer = setTimeout(async () => {
      try {
        checked = await api("/api/builder/check", { method: "POST", body: { form: b.form, start: b.start, jobs: jobsIn.value || null } });
      } catch (e) { problemsBox.replaceChildren(el("p", { class: "error" }, e.message)); return; }
      problemsBox.replaceChildren(checked.problems.length
        ? el("div", { class: "warn", role: "alert" }, el("strong", {}, "Check these settings:"), el("ul", {}, checked.problems.map((p) => el("li", {}, p))))
        : el("p", { class: "hint" }, "✓ No mistakes found in the settings."));
      yamlPre.textContent = checked.yaml.trim() ? checked.yaml : "# (only defaults)\n";
      diffBox.replaceChildren(checked.diff.length
        ? el("table", { class: "facts" }, el("thead", {}, el("tr", {}, ["Setting", "Start", "Now"].map((h) => el("th", {}, h)))),
          el("tbody", {}, checked.diff.map((d) => el("tr", {}, el("td", {}, el("code", {}, d.key)), el("td", {}, show(d.old)), el("td", {}, show(d.new))))))
        : el("p", { class: "hint" }, "No changes from the start point."));
      estBox.replaceChildren(estimateTable(el, checked.estimate));
    }, 300);
  }
  jobsIn.addEventListener("change", refresh);

  async function load() {
    const s = info.sources[Number(sourceSel.value)];
    const r = await api("/api/builder/load", { method: "POST", body: { kind: s.kind, path: s.path } });
    Object.assign(b, { source: { kind: s.kind, path: s.path }, form: { ...r.form }, start: r.config, startForm: { ...r.form }, saved: null });
    saveState();
    drawForm();
    drawSave();
    startNote.textContent = `Started from ${s.label}.`;
    refresh();
  }
  loadBtn.addEventListener("click", async () => {
    if (Object.keys(b.form).length && JSON.stringify(b.form) !== JSON.stringify(b.startForm || {}) &&
      !(await confirmBox("Replace the form?", [el("p", {}, "Loading a start point replaces the settings you changed.")], "Replace"))) return;
    try { await load(); } catch (e) { toast(e.message); }
  });

  // save
  const nameIn = el("input", { type: "text", size: 24, placeholder: "my_run.yaml", "aria-label": "File name" });
  const folderIn = el("input", { type: "text", size: 46, value: info.run_files_dir, "aria-label": "Folder", spellcheck: "false" });
  const saveBtn = el("button", { type: "button", class: "primary" }, "Save run file");
  const savedNote = el("p", { class: "hint" });
  function drawSave() {
    savedNote.replaceChildren(b.saved ? el("span", {}, "Saved: ", el("code", {}, b.saved), " ",
      el("button", { type: "button", onclick: () => copyText(b.saved, "Path copied") }, "Copy path"), " ",
      el("button", { type: "button", title: "A LaTeX table of the settings that differ from the defaults", onclick: async () => {
        const { exportDialog } = await import("./export.js");
        exportDialog(ctx, { kind: "runfile", run_file: b.saved }, "settings table");
      } }, "Settings table for a paper…")) : "Not saved yet. A run starts from a saved file.");
  }
  async function save(overwrite = false) {
    const body = { form: b.form, name: nameIn.value, folder: folderIn.value, overwrite };
    let r;
    try {
      r = await api("/api/builder/save", { method: "POST", body });
    } catch (e) { toast("Not saved: " + e.message); return; }
    if (r.exists) {
      if (await confirmBox("Replace the file?", [el("p", {}, r.detail + ". Replace it with these settings?")], "Replace it", { danger: true })) await save(true);
      return;
    }
    b.saved = r.path;
    saveState();
    drawSave();
    toast("Run file saved");
    setCommand(b.command);
  }
  saveBtn.addEventListener("click", () => save(false));

  root.append(el("div", { class: "card" },
    el("h2", {}, "1. Settings"),
    el("p", { class: "hint" }, "Make a run file: pick a start point, change what you need (empty fields keep the default), ",
      "and save it. Lists and mappings are typed as in the file, for example ", el("code", {}, "[rubin, ztf]"), " or ",
      el("code", {}, "{SLSN-I: 0.5}"), ". Every setting is explained on the Configuration page of the docs."),
    el("div", { class: "controls" }, el("label", {}, "Start from", sourceSel), loadBtn), startNote,
    el("h3", {}, "Common settings"), common,
    el("details", {}, el("summary", {}, `All settings (${info.settings.length})`), all),
    el("h3", {}, "Check"), problemsBox,
    el("h3", {}, "Estimate"), el("div", { class: "controls" }, el("label", {}, "Workers", jobsIn)), estBox,
    el("details", {}, el("summary", {}, "Run file text"), yamlPre),
    el("details", {}, el("summary", {}, "Changes from the start point"), diffBox),
    el("h3", {}, "Save"),
    el("div", { class: "controls" }, el("label", {}, "File name", nameIn), el("label", {}, "Folder", folderIn), saveBtn),
    savedNote));

  // ------------------------------------------------------------------ 2. start a run
  const cmdSel = el("select", { "aria-label": "Command" }, info.commands.map((c) => el("option", { value: c }, `elynx ${c}`)));
  const cmdHelp = el("p", { class: "hint" });
  const cmdForm = el("div", { class: "form-grid" });
  const caps = info.caps;
  const memIn = el("input", { type: "text", size: 6, value: caps.memory ?? "", "aria-label": "Memory cap" });
  const cpuIn = el("input", { type: "number", min: 1, size: 4, value: caps.cpus ?? "", "aria-label": "CPU cap" });
  const niceIn = el("input", { type: "number", min: 0, max: 19, size: 3, value: caps.nice ?? 10, "aria-label": "Niceness" });
  const goBtn = el("button", { type: "button", class: "primary" }, "Check and start…");
  const pilotBtn = el("button", { type: "button", title: "Simulate a few thousand objects per class to measure class sizes (elynx yields)" }, "Measure class sizes now…");

  let form = null;
  async function setCommand(name) {
    b.command = name;
    cmdSel.value = name;
    form = await api(`/api/builder/commands/${encodeURIComponent(name)}`);
    cmdHelp.textContent = form.help;
    const v = b.values[name] || (b.values[name] = {});
    if (name === "generate" || name === "yields") {
      if (b.saved) v.config = b.saved;
      if (name === "generate" && !v.output_dir && b.saved) {
        v.output_dir = info.output_dir.replace(/\/+$/, "") + "/" + b.saved.split("/").pop().replace(/\.ya?ml$/, "");
      }
    }
    cmdForm.replaceChildren(...form.params.map((p) => {
      const id = "opt-" + p.name;
      const cur = v[p.name];
      let input;
      if (p.type === "bool") {
        input = el("input", { id, type: "checkbox" });
        input.checked = cur === undefined ? !!p.default : !!cur;
      } else if (p.choices) {
        input = el("select", { id }, el("option", { value: "" }, p.default ? `default (${p.default})` : "(not set)"), p.choices.map((c) => el("option", { value: c }, c)));
        input.value = cur ?? "";
      } else {
        input = el("input", { id, type: "text", size: p.type === "path" ? 46 : 14, value: Array.isArray(cur) ? cur.join(", ") : cur ?? "",
          placeholder: p.default !== null ? String(p.default) : p.multiple ? "a, b, ..." : "", spellcheck: "false" });
      }
      input.addEventListener("change", () => {
        if (p.type === "bool") v[p.name] = input.checked;
        else if (p.multiple) v[p.name] = input.value.split(",").map((x) => x.trim()).filter(Boolean);
        else v[p.name] = input.value;
        saveState();
      });
      return el("label", { for: id, class: "field" + (p.required ? " required" : "") },
        el("span", { class: "field-name" }, el("code", {}, p.flag || p.name), p.required ? " (needed)" : ""), input,
        el("span", { class: "hint field-help" }, p.help));
    }));
    pilotBtn.hidden = name !== "generate";
    saveState();
  }
  cmdSel.addEventListener("change", () => setCommand(cmdSel.value));

  const capsNow = () => ({ memory: memIn.value.trim() || null, cpus: cpuIn.value ? Number(cpuIn.value) : null, nice: Number(niceIn.value || 10) });

  async function startFlow(name, values) {
    let p;
    try {
      p = await api("/api/launch/preview", { method: "POST", body: { command: name, values, caps: capsNow() } });
    } catch (e) { toast(e.message); return; }
    const body = [
      el("p", {}, "This command will start in the background. It keeps running when you close this page."),
      el("pre", {}, p.command),
      el("h3", {}, "Estimate"), estimateTable(el, p.estimate),
      p.problems.length
        ? el("div", { class: "warn", role: "alert" }, el("strong", {}, "It may need more than this machine has free:"), el("ul", {}, p.problems.map((x) => el("li", {}, x))))
        : el("p", { class: "hint" }, "✓ Free disk, memory and cores look sufficient."),
      el("p", { class: "hint" }, "Caps: ", capsNow().memory ? `memory ${capsNow().memory}, ` : "no memory cap, ",
        capsNow().cpus ? `${capsNow().cpus} cores, ` : "no CPU cap, ", `niceness ${capsNow().nice}. Caps need systemd.`),
    ];
    if (!(await confirmBox(`Start elynx ${name}?`, body, p.problems.length ? "Start anyway" : "Start", { danger: p.problems.length > 0 }))) return;
    try {
      const r = await api("/api/launch", { method: "POST", body: { command: name, values, caps: capsNow(), confirmed: true } });
      toast(`Started run ${r.run_id}`);
      state.page = "runs";
      state.runs = { ...state.runs, selected: r.run_id };
      saveState();
      ctx.renderAll();
    } catch (e) { toast("Not started: " + e.message); }
  }
  goBtn.addEventListener("click", () => startFlow(b.command, b.values[b.command] || {}));
  pilotBtn.addEventListener("click", () => {
    if (!b.saved) { toast("Save the run file first"); return; }
    startFlow("yields", { config: b.saved });
  });

  root.append(el("div", { class: "card" },
    el("h2", {}, "2. Start a run"),
    el("p", { class: "hint" }, "Pick a command and fill in its options. ",
      "For elynx generate the saved run file is filled in. Before anything starts you see the exact command, the estimate and ",
      "whether this machine has room; the run then appears on the Runs page."),
    el("div", { class: "controls" }, el("label", {}, "Command", cmdSel)), cmdHelp, cmdForm,
    el("h3", {}, "Limits"),
    el("p", { class: "hint" }, "Pre-filled with half of this machine. Empty: no cap."),
    el("div", { class: "controls" }, el("label", {}, "Memory (e.g. 30G)", memIn), el("label", {}, "Cores", cpuIn), el("label", {}, "Niceness (0-19)", niceIn)),
    el("div", { class: "controls" }, goBtn, pilotBtn),
    el("p", { class: "hint" }, "Measure class sizes: rate and tempered class sizes need a short pilot run per class; ",
      "the estimate above uses its results once it has finished.")));

  if (!b.source) await load(); else { drawForm(); drawSave(); refresh(); }
  await setCommand(info.commands.includes(b.command) ? b.command : "generate");
}
