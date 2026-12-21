// Runs: every run in the run registry (elynx runs) on this machine, live.
// The list updates through the dashboard's live channel; an open run has its own channel for
// its details and new log lines. Cancel and Resume buttons ask first; the same actions are also
// shown as commands to copy.

const ICON = {
  starting: "…", running: "●", stopping: "…", unresponsive: "?", finished: "✓", failed: "✕",
  cancelled: "■", interrupted: "!", elsewhere: "↗",
};
const ACTIVE = ["starting", "running", "stopping", "unresponsive"];
const SHOW = [
  ["all", "All runs"], ["active", "Going now"], ["finished", "Finished"], ["failed", "Failed"],
  ["cancelled", "Cancelled"], ["interrupted", "Interrupted"],
];

export function duration(s) {
  if (s === null || s === undefined) return "–";
  s = Math.round(s);
  if (s < 60) return `${s} s`;
  const m = Math.floor(s / 60);
  if (m < 60) return `${m} min ${String(s % 60).padStart(2, "0")} s`;
  const h = Math.floor(m / 60);
  if (h < 48) return `${h} h ${String(m % 60).padStart(2, "0")} min`;
  return `${Math.floor(h / 24)} d ${h % 24} h`;
}

const when = (t) => (t ? t.replace("T", " ").slice(0, 19) : "–");
const base = (p) => (p ? p.replace(/\/+$/, "").split("/").pop() : "");

function badge(el, st) {
  return el("span", { class: `state state-${st}` }, el("span", { class: "icon", "aria-hidden": "true" }, ICON[st] ?? "·"), ` ${st}`);
}

function bar(el, fraction, label) {
  if (fraction === null || fraction === undefined) return el("span", { class: "hint" }, label ?? "–");
  const pct = Math.round(fraction * 100);
  return el("span", { class: "progress" },
    el("progress", { max: 100, value: pct, "aria-label": `${pct}% done` }), ` ${pct}%`,
    label ? el("span", { class: "hint" }, ` ${label}`) : null);
}

export async function render(root, ctx) {
  const { api, state, el, saveState, onRuns, copyText, toast, confirmBox } = ctx;
  const r = state.runs;
  const head = await api("/api/runs");

  // ---------------------------------------------------------------- list
  const notifyBtn = el("button", { type: "button" });
  function drawNotify() {
    if (!window.Notification) { notifyBtn.hidden = true; return; }
    const p = Notification.permission;
    notifyBtn.disabled = p !== "default";
    notifyBtn.textContent = p === "granted" ? "Browser notifications on"
      : p === "denied" ? "Browser notifications blocked (browser settings)" : "Turn on browser notifications";
  }
  notifyBtn.addEventListener("click", async () => { await Notification.requestPermission(); drawNotify(); });
  drawNotify();
  const showSel = el("select", { "aria-label": "Show" }, SHOW.map(([v, t]) => el("option", { value: v }, t)));
  showSel.value = r.show;
  const search = el("input", { type: "search", placeholder: "command or folder", "aria-label": "Search runs", value: r.search, size: 28 });
  const nowBox = el("div", { class: "runs-now" });
  const histBox = el("div", { class: "runs-history" });
  const detailBox = el("div");
  root.append(
    el("div", { class: "card" },
      el("div", { class: "panel-head" },
        el("h2", {}, `Runs on ${head.host}`),
        el("div", { class: "controls" }, notifyBtn)),
      el("p", { class: "hint" }, "Every long elynx command (generate, add-*, exports, bench) records itself here, whatever started it. ",
        "Updates live. A message appears when a run ends; turn on browser notifications to get them in other tabs too (only while a dashboard tab is open). ",
        "Records: ", el("code", {}, head.registry)),
      el("div", { class: "controls" }, el("label", {}, "Show", showSel), el("label", {}, "Search", search)),
      el("h3", {}, "Going now"), nowBox,
      el("h3", {}, "History"), histBox),
    detailBox);

  function row(x) {
    return el("tr", { "data-run": x.id, "aria-selected": x.id === r.selected ? "true" : null, class: "clickable",
      tabindex: 0, onclick: () => select(x.id), onkeydown: (e) => { if (e.key === "Enter") select(x.id); } },
      el("td", {}, badge(el, x.state)),
      el("td", { title: x.command }, el("code", {}, x.kind || "?"), " ", base(x.folder)),
      el("td", {}, when(x.started)),
      el("td", { class: "num" }, duration(x.duration_s)),
      el("td", {}, x.active ? bar(el, x.fraction, x.left_s ? `about ${duration(x.left_s)} left` : "") : (x.error ? el("span", { class: "hint" }, x.error.slice(0, 80)) : "")),
      el("td", { class: "hint" }, (x.last || "").slice(0, 90)));
  }
  const table = (rows, empty) => rows.length
    ? el("table", { class: "runs" },
      el("thead", {}, el("tr", {}, ["State", "Command and folder", "Started", "Time", "Progress", "Latest"].map((h) => el("th", {}, h)))),
      el("tbody", {}, rows))
    : el("p", { class: "hint" }, empty);

  let list = head.runs;
  function drawList() {
    const q = r.search.trim().toLowerCase();
    const keep = list.filter((x) => (r.show === "all" || (r.show === "active" ? x.active : x.state === r.show)) &&
      (!q || x.command.toLowerCase().includes(q) || x.folder.toLowerCase().includes(q)));
    nowBox.replaceChildren(table(keep.filter((x) => x.active).map(row), "Nothing is running."));
    histBox.replaceChildren(table(keep.filter((x) => !x.active).map(row), list.length ? "No runs match." : "No runs recorded yet."));
  }
  showSel.addEventListener("change", () => { r.show = showSel.value; saveState(); drawList(); });
  search.addEventListener("input", () => { r.search = search.value; saveState(); drawList(); });
  drawList();
  const stop = onRuns((l) => {
    if (!root.isConnected) { stop(); return; }
    list = l;
    drawList();
  });

  // ---------------------------------------------------------------- one run
  let source = null;
  function select(id) {
    r.selected = r.selected === id ? null : id;
    saveState();
    drawList();
    openDetail();
  }

  function openDetail() {
    source?.close();
    source = null;
    detailBox.replaceChildren();
    if (!r.selected) return;
    const facts = el("tbody");
    const progBox = el("div");
    const resBox = el("div", { class: "controls" });
    const cmdBox = el("div");
    const actBox = el("div", { class: "controls" });
    const linkBox = el("div", { class: "controls" });
    const logPre = el("pre", { class: "log", tabindex: 0, "aria-label": "Log" });
    const logNote = el("p", { class: "hint" });
    const evBody = el("tbody");
    const title = el("h2");
    detailBox.append(el("div", { class: "card run-detail" },
      el("div", { class: "panel-head" }, title,
        el("button", { type: "button", onclick: () => select(r.selected) }, "Close")),
      el("table", { class: "facts" }, facts),
      el("h3", {}, "Progress"), progBox,
      el("h3", {}, "Resources"), resBox,
      actBox, linkBox,
      el("h3", {}, "Commands"), el("p", { class: "hint" }, "The same actions, to copy into a terminal."), cmdBox,
      el("h3", {}, "Log"), logNote, logPre,
      el("details", {}, el("summary", {}, "Events"),
        el("table", {}, el("thead", {}, el("tr", {}, ["Time", "Kind", "Message"].map((h) => el("th", {}, h)))), evBody))));

    function drawRun(d) {
      title.replaceChildren(badge(el, d.state), " ", el("span", {}, d.kind || "run"), " ", el("code", { class: "hint" }, d.id));
      const i = d.info || {};
      const f = (k, v) => (v === null || v === undefined || v === "" ? null : el("tr", {}, el("th", {}, k), el("td", {}, v)));
      facts.replaceChildren(...[
        f("Command", el("code", {}, d.command)),
        f("Folder", d.folder),
        f("Started", when(d.started)),
        f("Ended", d.ended ? when(d.ended) : null),
        f("Time", duration(d.duration_s)),
        f("Started by", [i.launcher, i.unit].filter(Boolean).join(", ")),
        f("Machine and process", `${i.host ?? "?"}, process ${i.pid ?? "?"}`),
        f("elynx version", i.elynx_version),
        f("Error", d.error || null),
      ].filter(Boolean));

      const p = d.progress;
      const parts = [el("p", {}, bar(el, p.fraction, p.left_s ? `about ${duration(p.left_s)} left (rough)` : ""))];
      if (p.step) {
        parts.push(el("p", {}, `Step ${p.step.index}${p.step.total ? ` of ${p.step.total}` : ""}: `,
          el("strong", {}, p.step.step), p.step.test ? ` (${p.step.test})` : ""));
      }
      if (p.classes.length) {
        parts.push(el("table", { class: "classes" },
          el("thead", {}, el("tr", {}, ["Class", "Objects", "Done"].map((h) => el("th", {}, h)))),
          el("tbody", {}, p.classes.map((c) => el("tr", {},
            el("td", {}, c.cls),
            el("td", {}, c.target ? bar(el, Math.min(1, (c.accepted ?? 0) / c.target), `${(c.accepted ?? 0).toLocaleString()} of ${c.target.toLocaleString()}`) : String(c.accepted ?? "")),
            el("td", {}, c.done ? `✓ ${c.written ?? ""}` : ""))))));
        if (p.class_total) parts.push(el("p", { class: "hint" }, `${p.classes.filter((c) => c.done).length} of ${p.class_total} classes done.`));
      }
      if (p.fraction === null && !p.step && !p.classes.length) parts.push(el("p", { class: "hint" }, "This command doesn't report its progress; see its log."));
      progBox.replaceChildren(...parts);

      const res = d.resources;
      resBox.replaceChildren(...(res ? [
        el("span", { class: "chip" }, `Memory ${(res.rss_mb / 1024).toFixed(2)} GB`),
        el("span", { class: "chip" }, `CPU ${res.cpu_percent === null ? "…" : Math.round(res.cpu_percent) + "%"} (100% = one core)`),
        el("span", { class: "chip" }, `${res.processes} process${res.processes === 1 ? "" : "es"}`),
        res.gpu_mb === null ? null : el("span", { class: "chip" }, `GPU memory ${(res.gpu_mb / 1024).toFixed(2)} GB`),
      ].filter(Boolean) : [el("span", { class: "hint" }, d.active ? "Not readable (another machine or user)." : "The run has ended.")]));

      const links = [];
      if (d.folder) {
        links.push(el("button", { type: "button", onclick: async () => {
          try {
            const o = await api("/api/datasets", { method: "POST", body: { path: d.folder } });
            await ctx.loadDatasets();
            Object.assign(state, { dataset: o.id, page: "datasets", object: null });
            saveState();
            ctx.renderAll();
          } catch (e) { toast("Can't open it as a dataset yet: " + e.message); }
        } }, "Open the dataset"));
      }
      for (const folder of p.results) {
        const parent = folder.replace(/\/[^/]+\/?$/, "");
        links.push(el("button", { type: "button", onclick: async () => {
          try {
            const o = await api("/api/benchmarks", { method: "POST", body: { path: parent } });
            Object.assign(state, { page: "benchmarks" });
            state.bench = { ...state.bench, folder: o.id, test: base(folder), tab: "chart", table: null, metric: null, group: null, color: null, fixed: {} };
            saveState();
            ctx.renderAll();
          } catch (e) { toast(e.message); }
        } }, `Open results: ${base(folder)}`));
      }
      linkBox.replaceChildren(...links);
      actBox.replaceChildren(...actions(d));

      cmdBox.replaceChildren(...d.commands.map((c) => el("div", { class: "cmd" },
        el("span", { class: "hint" }, c.title), el("pre", {}, c.command),
        el("button", { type: "button", onclick: () => copyText(c.command, "Command copied") }, "Copy"))));

      evBody.replaceChildren(...[...d.events].reverse().map((e) => el("tr", {},
        el("td", {}, when(e.time)), el("td", {}, e.kind), el("td", {}, e.message ?? ""))));
    }

    // Cancel and Resume, each after a confirmation (#149: buttons come with step 5)
    function actions(d) {
      const out = [];
      const mine = d.info?.host === head.host;
      if (d.active && mine) {
        out.push(el("button", { type: "button", class: "danger", onclick: () => cancel(d, "now") }, "Cancel now"));
        if (d.info?.stepped) out.push(el("button", { type: "button", onclick: () => cancel(d, "after_step") }, "Cancel after the current class"));
      }
      if (!d.active && d.info?.resumable && mine && d.state !== "finished") {
        out.push(el("button", { type: "button", class: "primary", onclick: () => resume(d) }, "Resume…"));
      }
      return out;
    }

    async function cancel(d, mode) {
      const text = mode === "now"
        ? "It stops at once. Files it was writing for the current step may be incomplete; Resume redoes that step."
        : "It finishes the class it is working on, then stops. Resume continues with the next class.";
      if (!(await confirmBox(mode === "now" ? "Cancel this run now?" : "Cancel after the current class?",
        [el("pre", {}, d.command), el("p", {}, text)], mode === "now" ? "Cancel the run" : "Ask it to stop", { danger: mode === "now" }))) return;
      try {
        const r = await api(`/api/runs/${encodeURIComponent(d.id)}/cancel`, { method: "POST", body: { mode } });
        toast(r.message);
      } catch (e) { toast(e.message); }
    }

    async function resume(d) {
      let caps = { memory: "", cpus: "", nice: 10 };
      try { caps = (await api("/api/builder/info")).caps; } catch (_) { /* keep empty caps */ }
      const mem = el("input", { type: "text", size: 6, value: caps.memory ?? "", "aria-label": "Memory cap" });
      const cpu = el("input", { type: "number", min: 1, size: 4, value: caps.cpus ?? "", "aria-label": "Cores" });
      const nice = el("input", { type: "number", min: 0, max: 19, size: 3, value: caps.nice ?? 10, "aria-label": "Niceness" });
      const ok = await confirmBox("Resume this run?", [
        el("p", {}, "A new run starts in the background and continues where this one stopped:"),
        el("pre", {}, d.commands.find((c) => c.command.includes("resume"))?.command ?? d.command),
        el("p", { class: "hint" }, "Limits, pre-filled with half of this machine (empty: no cap):"),
        el("div", { class: "controls" }, el("label", {}, "Memory", mem), el("label", {}, "Cores", cpu), el("label", {}, "Niceness", nice)),
      ], "Resume");
      if (!ok) return;
      try {
        const r = await api(`/api/runs/${encodeURIComponent(d.id)}/resume`, { method: "POST",
          body: { caps: { memory: mem.value.trim() || null, cpus: cpu.value ? Number(cpu.value) : null, nice: Number(nice.value || 10) } } });
        toast(`Started run ${r.run_id}`);
        state.runs.selected = r.run_id;
        saveState();
        drawList();
        openDetail();
      } catch (e) { toast(e.message); }
    }

    function addLog(lg) {
      if (!lg.exists) { logNote.textContent = "No log for this run (runs started from a terminal log there)."; return; }
      const atEnd = logPre.scrollTop + logPre.clientHeight >= logPre.scrollHeight - 20;
      if (lg.skipped) logPre.append(`… ${(lg.skipped / 1024).toFixed(0)} kB earlier left out …\n`);
      logPre.append(lg.text);
      logNote.textContent = logPre.textContent
        ? "Updates live; the start of long logs is left out (elynx runs logs shows all of it)."
        : "Nothing in the log yet. A run started straight from a terminal prints its messages there; runs started with elynx runs start (or from here, later) keep them in the log.";
      if (atEnd) logPre.scrollTop = logPre.scrollHeight;
    }

    source = new EventSource(`/api/live?run=${encodeURIComponent(r.selected)}`);
    source.addEventListener("run", (e) => {
      if (!detailBox.isConnected) { source?.close(); return; }
      drawRun(JSON.parse(e.data));
    });
    source.addEventListener("log", (e) => { if (detailBox.isConnected) addLog(JSON.parse(e.data)); });
    source.addEventListener("error", (e) => {
      if (e.data) { toast(JSON.parse(e.data).detail); source?.close(); r.selected = null; saveState(); detailBox.replaceChildren(); }
    });
  }
  openDetail();
}
