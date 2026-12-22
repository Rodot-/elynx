# Dashboard (elynx-interactive), issue #144

The full plan and the user's decisions are in the issue's comments (2026-12-20). Summary for working on it:

## Decisions (Rodot-, 2026-12-20)
- **Technology:** FastAPI + plain JavaScript (no build step), with a maintenance plan: vendored, pinned libraries
  listed in THIRD_PARTY.md, headless-browser tests, monthly update check.
- **Users and launching:** one user on their own machine; launch only on the dashboard's machine (babybunny,
  ssh and SLURM launchers later).
- **Agents:** HTTP API now (MCP later). Read-only by default. Write/execute needs the Settings page: a main
  checkbox plus fine-grained boxes (LaTeX and paper exports, data exports, edit run files, start dataset runs,
  start benchmark runs, cancel/resume, delete/overwrite), all off by default, each with plain-language risks.
  Agents can never change the settings. Every agent action is logged.
- **Package:** `packages/elynx_interactive`, command `elynx ui`.
- **Extras:** all of them, in this order: copy-as-code and static snapshots, notifications and run history,
  side-by-side comparison, data-quality page, animated observing plans, alert-broker playground, virtual
  observatory.
- **LaTeX exports** for anything that could go into a paper (tables, macros, figures, .bib), with journal styles,
  reproducible from the CLI (`elynx export-latex`).
- **Docs and tutorials** on the docs site, kept current in every PR; screenshots from browser tests; tutorials run
  as tests.

## Core design rules (so future features plug in)
1. Nothing about classes, surveys or bands hard-coded (band colours from wavelength).
2. Unknown columns are still shown, plottable and filterable.
3. Object products (light curves, spectra, images, stamps) are typed lists, each with its own viewer.
4. Partial and real (no truth) datasets work.
5. Pluggable data backend: Parquet now, HATS/LSDB for millions of objects.
6. Registries for exporters, benchmark tests, launchers and agent permissions.
7. Benchmark pages read results.json generically, with optional custom views.
8. The run builder is generated from a run-file schema; a test checks every CLI command and setting is shown or
   listed as deliberately left out.
Plus: the dashboard never owns the work (run registry), one event stream, one JSON view state.

## Order (one PR each)
1. Run registry and `elynx runs` (no web): PR for step 1.
2. Read-only dataset explorer and object panel (+ copy as code, snapshots).
3. Benchmark result pages.
4. Live monitoring of runs and benchmarks (+ notifications, run history).
5. Run builder, estimates, launching.
6. Agent interface, permissions page, SKILL.md.
7. Extras in the order above; LaTeX exports alongside 2-3.

## Done
- Step 1 (branch dashboard-runs): `src/elynx/runs.py`, `elynx runs list/show/logs/start/cancel/resume/prune`,
  recording in `cli._App.__call__`, progress events in `pipeline.py`, docs/runs.md, tests/test_runs.py. Tests use a
  temporary `ELYNX_STATE_DIR` (conftest). Checked end to end: detached systemd start, lock refusal, cancel from
  another command (1.7 s), resume.
- Answers on PR #145 (Rodot-, 2026-12-20): records in ~/.local/state/elynx and settable; no caps unless given,
  but check disk/memory/cores and ask to confirm (or go back) when short; cancel at once by default, settable to
  after the current step. Built: `elynx/settings.py` + `elynx settings`, `runs.check_resources`, `--yes`,
  `runs.checkpoint()` after each class in generate, `--now/--after-step`, state `stopping`. The dashboard's
  Settings page must show the same settings (from `settings.SETTINGS`) and the same confirm dialog.

- Step 2 (branch dashboard-explorer, PR #146): `packages/elynx_interactive` (data.py, server.py, registry.py,
  codegen.py, static/), `elynx ui`, `elynx subset --ids`. Answers (Rodot-, 2026-12-20): fastapi-core + uvicorn;
  Plotly.js; Playwright OK but Firefox must be supported (browser tests run Chromium and Firefox); exports are
  copyable commands + id download; datasets given explicitly, else a folder picker starting at $ELYNX_OUTPUT_DIR.
  Browser tests: Playwright in its own env (installing it into ./env would change 36 libraries); here
  $ELYNX_DATA_DIR/envs/browsertest, with browsers in $ELYNX_DATA_DIR/playwright-browsers.
  Not done in step 2: per-visit images (draw_visits) in the object panel; a later step.

## Step 2: read-only dataset explorer (plan as written before the work)
- Package `packages/elynx_interactive` (FastAPI server + plain JS in `static/`, vendored libs), `elynx ui`.
- Data-access layer over a dataset folder (HEAD columns on demand, one object's PHOT/SPEC/HOSTSED/HOSTIMG),
  server-side downsampling for big scatter plots; view state as one JSON object (URL-restorable).
- Pages: dataset list, dataset overview, explorer (sky / any column vs any column, colour by class, hover, click),
  object panel (light curves with truth, spectrum, host images and visit stamps, host SED, HEAD values, recipe).
- Extras in this step: copy as code, static snapshots (PNG/SVG/standalone HTML).
- Exports: copyable commands only (launching is step 5).

## Step 3: benchmark result pages (branch dashboard-bench, PR #147; answers: LaTeX to clipboard only, T3+T8 custom
 views now with more in #148, folder comparison waits for the extra)
- Benchmark folders (`<out>/<name>/T*/results.json`, `report.md`, `figures/`) opened like datasets: `elynx ui -b DIR`
  or the folder picker (benchmark folders marked).
- Generic view for every test: pick a table in `results` (lists of rows), a metric, then group/colour by any label
  column; seeds averaged with min-max spread; filters on labels; sortable table under the chart.
- Custom views register per test (rule 7): T3 "gap closed", T8 held-out survey matrix, T9 when #137 merges.
- Report text (report.md via markdown-it-py, already installed), figures gallery, provenance (datasets with
  fingerprints, git commit, settings).
- Copy as code (pandas from results.json) and copy as LaTeX table (clipboard only, still read-only).
- Done as planned. Defaults: group by a model-like label, colour by a run-like one (labels with at most 8 values),
  other labels fixed to the first row's values; count columns (n, n_*) never the default metric. Rows lacking a fixed
  label are kept (T7 mixes forecast and classify rows).

## Step 4: live monitoring, notifications, run history (branch dashboard-live, plan in its PR)
- Runs page: every run in the registry (live state), per-run progress (per class for generate, per step for bench),
  log tail, events timeline, memory/CPU of the run's processes; links to the dataset (explorer) and benchmark folder.
- One live channel: Server-Sent Events (`/api/events`, no new package; works in Firefox and Chromium).
- Benchmarks write progress events (`step_start`/`step_done` with step, index, total) through `runs.event`.
- Notifications: in-page toast + browser notification when a run finishes, fails or stops responding.
- Run history: finished runs with duration, outcome, command and folder; filters.
- Answers (PR #149): read-only, cancel/resume as copyable commands (buttons in step 5, behind a confirmation);
  browser-only notifications (#150 for other ways); babybunny's runs later with the remote launcher; GPU memory via
  nvidia-smi.
- As built: `live.py` (list, progress from events, log tail with byte offsets, psutil resources + nvidia-smi GPU,
  events cache by size/mtime); SSE at `/api/live` (`runs`, `run`, `log`, `error` events; `?once=1` for tests;
  every 2 s; ": still here" comments); `app.js` keeps one `/api/live` per tab and raises the toasts/notifications
  (state change from active to ended, detected client-side); `views/runs.js`. One `step` event kind
  (`runs.step()`, `elynx_data.benchmarks.progress.Steps`), not step_start/step_done; `results` event from
  `Report.write`; generate's `class_start` has index/total. Browser test uses `fake_run.py` (one per browser).

## Step 5: run builder, estimates, launching (branch dashboard-builder, plan in its PR)
- Settings schema (`configs/schema.yaml`): every run-file setting with type, default, choices, unit and one line of
  help; a test checks it against `default.yaml` and the settings the code reads. The docs' configuration table is
  generated from it (one source).
- Run builder page: start from a run file in `configs/runs/` or a dataset's saved config; a form generated from the
  schema (common settings first, "all settings" below); a live YAML preview; a diff against the starting file;
  save as a new run file (never overwrites without asking).
- Estimates before starting: objects per class, disk (0.3 MB/object real surveys, measured extras), time and memory
  per job from past runs' events (class_done: simulated, seconds) and a shipped table measured on TRAIN_03_dev;
  shown as ranges, with the resource check of `elynx runs start`.
- Launching: `generate`, the `add-*` commands and `bench` through `runs.start` (detached, keeps going when the page
  closes), with memory/CPU caps and niceness; a confirmation dialog that shows the exact command and estimates.
- Cancel / Cancel after step / Resume buttons on the Runs page, each with a confirmation (agreed in #149).
- A test: every CLI command and every schema setting is either in the builder or listed as left out on purpose.

Step 5 as built (PR #151; answers: run files in $ELYNX_OUTPUT_DIR/run_files, generate/add-*/yields/bench from the
page, caps pre-filled with half the machine, shipped table + "Measure now" pilot, schema = run-file settings only):
- `configs/schema.yaml` (107 settings) + `elynx.schema` (check, flatten/unflatten, diff, to_yaml, markdown_table);
  docs/_ext/settings_table.py fills `<!-- settings-table -->` on configuration.md at build time.
- `configs/estimates.yaml` + `elynx.estimate`: TRAIN_03 worker-seconds/object per class (A_HISTORY.TXT timings x 16
  jobs / n), disk per object (0.3 MB both formats; parquet x0.55; 6 kB per made-up survey; host images 153 kB,
  host SEDs 1.8 kB, spectra 0.7 kB from TRAIN_03_dev), ranges x0.5..x2. Newer runs win: class_done now has
  seconds + jobs; status.json has peak_rss_mb / peak_worker_rss_mb (resource.getrusage).
- runs.estimate_needs now calls elynx.estimate (via runs.generate_config(argv)); fixed an over-count (0.3 MB is
  already FITS + Parquet). `yields` is TRACKED (pilot from the page).
- `elynx_interactive.builder`: command forms from typer's click params (typer 0.29 vendors click: duck typing,
  types from `type_descriptor.annotation`), LAUNCHABLE / LEFT_OUT (test: every CLI command is in one), to_form /
  from_form (text fields <-> settings, YAML per field), save (409-free: returns exists), preview / launch.
- Routes: /api/builder/info|commands/{name}|load|check|save, /api/launch/preview, /api/launch (needs
  confirmed: true), /api/runs/{id}/cancel|resume. Step 6 must put the agent permission check on these.
- Pages: views/builder.js ("New run"), Cancel/Resume buttons in views/runs.js, app.js confirmBox().

## Step 6 (PR #152; answers: say plainly it is not a sandbox, view changes need no box (Undo), save = edit run files, pilot = start dataset runs, token in a 600 file, MCP later on the same API)
- Two tokens: the browser's (cookie, as now) and a separate agent token from `elynx ui` (file
  `$state/ui/agent.json` with URL + token, mode 600). Requests with the agent token are "agent" requests.
- Permission registry (`elynx_interactive.permissions`): each write/execute route declares the permission it needs
  (latex_exports, data_exports, edit_run_files, start_dataset_runs, start_benchmark_runs, cancel_resume,
  delete_overwrite). Agent requests to a route need the main switch + that box; browser requests are not limited.
  A test fails if a POST route has no declared permission (or is listed as read-only).
- Stored in `~/.config/elynx/agent_permissions.yaml`; only browser-token requests to /api/settings/agents may
  change it. Refusals: 403 "permission denied: <name>" + a warning in open pages linking to the box.
- Agent log (`$state/ui/agent_log.jsonl`): time, route, permission, allowed/refused, summary; shown on Settings.
- View control: GET/PUT /api/view (the one JSON view state), pushed to open pages over the live stream.
- `/api/agent/help`: a plain description of what agents can do and the current permissions.
- SKILL.md shipped in the package (`elynx ui --print-skill` / docs page) telling agents how to connect and to ask
  the user to tick a box instead of working around a refusal.
- Honest limit: this guards a cooperating agent; a program running as the same user can read files directly.
- Built: permissions.py (PERMISSIONS, ROUTES, load/save, log, connection file), server guard()/user_only(),
  bus messages (view, notice) on /api/live, routes /api/view, /api/view/current, /api/settings/agents[/log],
  /api/agent/help; views/settings.js; agent-bar in index.html (aria-live, not role=status: tests query
  [role=status]); agent/SKILL.md; `elynx ui --agent-skill`. Copy-as-LaTeX returns text only, so it needs no box;
  latex_exports and data_exports have no route yet (step 7).

## Step 7a: LaTeX exports (PR #153; answers: texlive-publishers + texlive-science installed, default folder $ELYNX_OUTPUT_DIR/exports/latex/<name>, docs/references.bib from ADS, copy-as-LaTeX needs no box, data exports in the next PR)
- Exporter registry (registry.add_exporter already exists for copy-as-code): each LaTeX export is a function
  (kind, view state, options) -> files; same code behind the page button and `elynx export-latex VIEW.json`.
- Kinds: dataset summary table, class-count/selection tables, benchmark result tables + macros (same form as the
  paper's bench/*.tex), figures (PDF + figure block), one object, run-file settings table, .bib of what was used.
- Styles: AASTeX 7 (deluxetable), MNRAS, A&A, plain. Output: a folder (zip download) with a README and a header
  comment in each file (elynx version, dataset fingerprint, view state).
- Gated by latex_exports (agents); data exports (subset/HATS/alerts/SELDON) from the page by data_exports.
- Tests compile every kind in each style with pdflatex (skip a style whose class isn't installed).
- Built: latex.py (STYLES with class + bst per style, styles() via kpsewhich, KINDS/EXPORTERS, make/write/
  compile_preview, journal macros for ADS bib, units), routes /api/export/styles|preview, /api/export (guarded),
  /api/export/zip (only folders this dashboard wrote), views/export.js dialog + buttons on 5 pages, CLI
  export-latex. Gotchas: AASTeX and siunitx both define \tablenum (\let\tablenum\undefined first); MNRAS needs
  the usenatbib class option; plain/aa need natbib; aa.cls isn't in TeX Live; aastex7 isn't in TeX Live 2023.
  docs/references.bib: keys = anchors; two names had ADS's combining breve, written as \v{c}.
- Next (7b): data exports from the page (subset --ids, export-hats, export-dozynki, alerts, SELDON) as recorded
  runs, gated by data_exports.

## Step 7b plan: data exports started from the page (draft PR)
- New CLI `elynx export-selection DS -o DIR [--ids FILE] --formats subset,hats,dozynki,alerts,seldon`: one
  recorded run that makes the subset (if ids) then each format in turn, one run event per step; resume skips
  finished steps. Folder: `$ELYNX_OUTPUT_DIR/exports/data/<name>/{SUBSET,HATS,DOZYNKI,ALERTS,SELDON}`.
- Server: `POST /api/exports/data/preview` (read: sizes, commands, warnings) and `POST /api/exports/data`
  (guarded by data_exports; delete_overwrite to replace). Writes the ids file, then starts the run detached.
- Page: shared `views/dataexport.js` dialog; buttons on Datasets (whole dataset) and the explorer's selection
  bar (replaces "How to export…", one-line change so #154's explorer work doesn't conflict).
- Coordination with #154 (explorer enhancements): #154 owns explorer.js filters (missing values, derived
  columns, lasso filters, on/fade/off) and its item 6 export panel, which reuses this dialog for dataset
  formats and adds table exports (CSV/Parquet/FITS of chosen and derived columns) with the same box.
- Answers on #155: one recorded run with a warning before overwriting; keep SUBSET; default folder
  $ELYNX_OUTPUT_DIR/exports/data/<name>; table exports in #154's panel; exporting the filtered set is an option.
- Built: src/elynx/export_selection.py (FORMATS, steps, existing, export_selection, estimate_bytes;
  export_state.json with done/started), CLI export-selection (TRACKED, RESUMABLE, STEPPED, NO_LOCK),
  routes /api/exports/data/formats|preview and /api/exports/data (data_exports; delete_overwrite to replace;
  returns {exists} first), views/dataexport.js. HATS pictures fail for tiny catalogues ("Invalid vmin or
  vmax" from hats-import): retried without pictures. Size factors measured on TRAIN_03_dev.

## #148 part 1: views from numbers already stored (branch bench-views, plan in its PR)
Checked on train03dev results: T3 has runs (window), per_class (precision/recall/f1/n); T4 runs only (no per_class);
T5/T5nn runs (cover68/cover95, no binned); T6 runs (cover68, truth_cover68); T7 runs (horizon, cut); T1 by_class /
by_group (med/p16/p84 per side); T2 by_class (auc, auc_without_top, auc_shape_only). Views register in
registry.add_bench_view; each is one JS module (like bench_gap.js).
- Built (answers on PR #159, 2026-12-21: all eight, one-hue heatmap, part 2 after #137/#140): views in
  static/views/bench_*.js with shared bench_kit.js; T7 stores horizon bins only with cut=all and cut bins only with
  horizon=all, so the forecast view fixes the other to "all". Test folder: conftest.write_view_bench ("views_bench",
  also served in the browser tests).
- #148 part 2 plan (2026-12-21, draft PR): store confusion counts (T3, T4, T8, T9), binned ROC curves (T3 one-vs-rest,
  T9) and per-object predictions (Parquet next to results.json, first seed only); views: confusion matrix (click a
  cell: elynx objects open in the explorer), ROC curves, T5 bias/scatter vs z (binned is already stored), T9
  summary, T10 drop per family. Learning curves: own issue (need new runs).
- Part 2 answers (Rodot-, PR #162, 2026-12-22): all agreed (first seed and full light curves only; ELAsTiCC by ID
  with Copy ID; learning curves #165; build alongside #161). Built: benchmarks/stored.py (confusion_rows,
  roc_rows with None at the end thresholds, Predictions), BenchFolder.predictions + POST .../predictions, views
  bench_confusion/roc/binned/openset/drop.js. BenchFolder.results reads NaN/Infinity as None (FastAPI can't send
  NaN; T9's per_class had NaN).
