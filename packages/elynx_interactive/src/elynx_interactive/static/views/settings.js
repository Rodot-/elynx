// Settings: the explorer's own setting, and what assistants (agents) may do through the
// dashboard, and what they did.
// Only this page (the browser's token) can change the boxes; an assistant never can.
// The boxes are stored in agent_permissions.yaml next to the elynx settings.

const when = (t) => (t ? t.replace("T", " ").slice(0, 19) : "–");

export async function render(root, ctx) {
  const { api, el, toast, confirmBox } = ctx;
  root.append(el("p", { class: "status" }, "Loading…"));
  let s = await api("/api/settings/agents");
  const log = await api("/api/settings/agents/log?n=100");
  root.replaceChildren();

  const ui = await api("/api/settings/ui");
  const explorer = el("div", { class: "card", id: "explorer-settings" },
    el("h2", {}, "Explorer"),
    el("label", { class: "check-row" },
      el("input", { type: "checkbox", id: "auto-missing", checked: ui.auto_filter_missing, onchange: async (e) => {
        await api("/api/settings/ui", { method: "PUT", body: { auto_filter_missing: e.target.checked } });
        toast("Saved");
      } }),
      el("span", {}, el("strong", {}, "Hide missing values automatically"), " ",
        el("span", { class: "hint" }, "Plotted columns with missing values (NaN, or fillers such as -999 for objects without a host) get a removable missing(COLUMN) filter. Stored as ui.auto_filter_missing in the elynx settings."))),
    el("label", { class: "check-row" },
      el("input", { type: "number", id: "max-faded", min: 0, step: 1000, value: ui.max_faded_points, "aria-label": "Faded points at most", onchange: async (e) => {
        try {
          await api("/api/settings/ui", { method: "PUT", body: { max_faded_points: Number(e.target.value) } });
          toast("Saved");
        } catch (err) { toast(err.message); }
      } }),
      el("span", {}, el("strong", {}, "Faded points at most"), " ",
        el("span", { class: "hint" }, "Objects that fail a faded filter are drawn faded; above this many, a random sample is drawn. More makes the page slower. Stored as ui.max_faded_points."))));
  const card = el("div", { class: "card", id: "agent-settings" });
  root.append(explorer, card);

  async function store(values) {
    s = await api("/api/settings/agents", { method: "PUT", body: { values } });
    toast("Saved");
    draw();
  }

  function draw() {
    const v = s.values;
    const main = el("input", {
      type: "checkbox", id: "perm-enabled", checked: v.enabled,
      onchange: async (e) => {
        if (e.target.checked && !(await confirmBox("Allow agents to write files or run commands?",
          "Assistants connected to this dashboard may then use the boxes ticked below. Tick only what you need.",
          "Allow"))) { e.target.checked = false; return; }
        await store({ enabled: e.target.checked });
      },
    });
    const rows = s.permissions.map((p) => {
      const used = s.used_by[p.key] || [];
      const box = el("input", {
        type: "checkbox", id: "perm-" + p.key, "data-key": p.key, checked: v[p.key],
        onchange: async (e) => {
          if (e.target.checked && p.key === "delete_overwrite" && !(await confirmBox(
            "Let assistants delete or overwrite files?", p.risks, "Allow", { danger: true }))) {
            e.target.checked = false; return;
          }
          await store({ [p.key]: e.target.checked });
        },
      });
      return el("div", { class: "perm" + (v.enabled ? "" : " off") },
        el("label", {}, box, " ", el("strong", {}, p.title)),
        el("p", {}, p.allows, " ", el("span", { class: "hint" }, "Writes to: " + p.writes + ".")),
        el("p", { class: "hint" }, "Risk: " + p.risks),
        el("p", { class: "hint" }, used.length ? "Used by: " + used.join(", ")
          : "No action uses this yet (it comes with the exports, step 7)."));
    });
    card.replaceChildren(
      el("h2", {}, "Assistants"),
      el("p", {}, "An assistant (for example Claude Code) can use this dashboard through its API with its own token. ",
        "With no box ticked it can read everything the pages show and change what is on your screen (you get an ",
        el("em", {}, "Undo"), "). Anything that writes files or runs commands needs the main box and that action's box."),
      el("p", { class: "warn" }, el("strong", {}, "How strong this is: "),
        "these boxes stop an assistant that uses the dashboard as intended. They are not a sandbox: a program running as you ",
        "can read the token files, edit the settings file or run elynx in a terminal. Your assistant's own permission ",
        "settings (for example Claude Code's) are what limit that."),
      el("p", {}, el("label", {}, main, " ", el("strong", {}, "Allow agents to write files or run commands"))),
      el("fieldset", { disabled: !v.enabled }, el("legend", {}, "Allowed actions"), rows),
      el("h3", {}, "Connecting an assistant"),
      el("p", {}, "While the dashboard runs, its address and the agent token are in ", el("code", {}, s.connection_file),
        " (only you can read it). ", el("code", {}, "elynx ui --agent-skill"),
        " prints instructions to give the assistant."),
      el("p", { class: "hint" }, "Boxes stored in ", el("code", {}, s.file), "; log in ", el("code", {}, s.log_file), "."),
      el("h3", {}, "What assistants did"),
      log.length ? el("table", { class: "data", id: "agent-log" },
        el("thead", {}, el("tr", {}, ["Time", "Action", "Box", "Result", "Details"].map((h) => el("th", {}, h)))),
        el("tbody", {}, log.map((e) => el("tr", { class: e.outcome === "refused" ? "refused" : "" },
          el("td", {}, when(e.time)), el("td", {}, el("code", {}, e.route)),
          el("td", {}, e.permission || "–"), el("td", {}, e.outcome), el("td", {}, e.summary || "")))))
        : el("p", { class: "hint" }, "Nothing yet."),
    );
  }
  draw();
}
