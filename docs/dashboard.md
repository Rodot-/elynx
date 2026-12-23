# The dashboard

`elynx ui` opens a dashboard in your web browser for looking at datasets and benchmark results: every object on the
sky or on any two columns, one object's light curves, spectra and host galaxy, how the dataset was made, and the
results of `elynx bench` as charts and tables, and every run as it goes. It can also make run files and start,
cancel or resume runs, always after a confirmation that shows the exact command. An assistant such as Claude Code
can use it too, with only the permissions you tick on the Settings page. It never changes a dataset or benchmark
folder by itself. It is being built in steps ([#144](https://github.com/Rodot-/elynx/issues/144)); this
page describes what is there now and what comes next.

```{figure} _static/dashboard/object_panel.png
:width: 100%
:alt: The explorer with a scatter plot of redshift against host mass, and one Type Ia supernova's light curves

The explorer (left: redshift against host-galaxy mass for three broad classes) and one object's panel (right: its
light curves in each survey, with the noiseless truth as a line).
```

## Install and start

The dashboard is a third package, next to `elynx_data`, in the same environment:

```bash
conda install -c conda-forge fastapi-core uvicorn psutil
pip install -e packages/elynx_interactive --no-deps
```

Then:

```bash
elynx ui                                                   # pick a dataset in the page
elynx ui -d $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev           # or open one (repeat -d for more)
elynx ui -b $ELYNX_OUTPUT_DIR/benchmarks/train03dev        # benchmark results (repeat -b for more)
```

It prints an address such as `http://127.0.0.1:8765/?token=...` and opens it in your browser. Options: `--port`
(default 8765; `0` picks a free one) and `--no-browser`. Stop it with Ctrl-C.

**Without `-d` or `-b`**, the page opens a folder picker that starts at `$ELYNX_OUTPUT_DIR`. Dataset folders are
marked *dataset* and folders of benchmark results *benchmarks*: click folders to move through them, click one, then
*Open*. The *Open folder…* button at the top opens more later; the *Dataset* menu switches between datasets.

**On a computer without a screen** (a server, babybunny, a cluster login node), start it with `--no-browser` and
forward the port from your own computer, as the printed line says:

```bash
ssh -N -L 8765:127.0.0.1:8765 SERVER        # then open the printed address on your own computer
```

**Browsers:** the tests run every page in Firefox and in Chromium (the engine of Chrome and Edge).

**Safety.** The dashboard listens only on your own computer (`127.0.0.1`), not on the network, and every request
needs the token in the printed address (the page keeps it in a cookie after the first visit). Anyone who can log in
to the same computer as you can't use it without the token. It reads datasets, survey cards and benchmark results
and nothing else; it never writes or runs anything in this version. Benchmark reports are shown with raw HTML turned
off, and only figure and report files inside a test's own folder are served.

## The pages

### Explorer

```{figure} _static/dashboard/explorer_sky.png
:width: 100%
:alt: All 28,554 objects of TRAIN_03_dev on a sky map, coloured by broad class

Every object of TRAIN_03_dev on the sky (Mollweide projection, RA increasing to the left as on the sky). The empty
regions are outside the LSST footprint.
```

- **What to plot:** *x axis* and *y axis* can be any number column of the HEAD table (over 600 in a full dataset),
  or *Sky map* for RA and Dec. *Colour by* can be the broad class (`GROUP`, as in the benchmarks), the class
  (`MODEL`) or any column. Known columns are shown with a plain name and unit; the others with their own name.
- **Filters:** pick a column and give a range (`min`, `max`) or, for text columns, values separated by commas
  (`SNIa,TDE`). Each filter shows as a chip; × removes it. The button at the start of a chip switches it between
  three states:
  - **on:** objects that fail it are hidden;
  - **faded:** they are drawn faded in grey, to see where they were (at most 50,000, a random sample; change it
    on the Settings page or with `elynx settings set ui.max_faded_points N`);
  - **off:** it is ignored but kept, to switch back later.
- **Missing values** of the plotted columns are hidden automatically, with a chip in italics such as
  `missing(HOSTGAL_LOGMASS)`. Missing means NaN or a filler value: -999 in host columns (objects without a host),
  -9 in spec-z and spectrum columns. A value of -1 is never treated as missing, because some columns really
  reach -1. Removing such a chip keeps it removed for that column; the setting *Hide missing values
  automatically* (Settings page, or `elynx settings set ui.auto_filter_missing false`) turns them off.
- **New columns:** *New column…* makes a column from others, for every object: for example `color_gr` =
  `MAG_g - MAG_r`, `log10(a)`, a comparison such as `REDSHIFT_FINAL > 0.5` (1 or 0), or *if a then b else c*. `a`,
  `b` and `c` are columns (earlier new columns too) or numbers; `MODEL = TDE` compares with text. Missing values
  stay missing. New columns can be used for the axes, the colour and filters. They live in the view and its link,
  not in the dataset; × on their chip removes them once nothing uses them.
- **Box and lasso filters:** choose the box or lasso tool in the plot's toolbar and draw. The shape becomes a filter
  chip such as `lasso(REDSHIFT_FINAL, HOSTGAL_LOGMASS, 3f2a9c10)` (the plotted columns and an id) and applies to
  every object, not only the sample drawn on a big dataset. On the sky map it is `box(sky, ...)`.
- **The objects that pass the filters:** with any filter of your own, the bar under the plot gives their number,
  with *Download ids*, *Export data…* and *Table for a paper…* (the first 200).
- **Hover** a point for a short summary; **click** it to open the object's panel.
- **Zoom** by dragging; double-click to zoom out.
- **Big datasets:** above 200,000 points, the plot shows a random sample in which each class keeps its share
  (small classes keep at least one point), with grey shading underneath that counts all of them. The line under the
  filters says how many are shown.
- **Colours:** classes get the eight colours of a colour-blind-safe palette in a fixed order (by how many objects
  each has in the whole dataset), so a class keeps its colour when filters change. Past eight, classes are grey
  ("Other"); filter or colour by `MODEL` to tell them apart.

```{figure} _static/dashboard/explorer_scatter.png
:width: 100%
:alt: Redshift against host stellar mass for SNe Ia, TDEs and SLSNe

Redshift against host stellar mass, filtered to TDEs; the automatic `missing(HOSTGAL_LOGMASS)` filter hides
hostless objects.
```

```{figure} _static/dashboard/explorer_filters.png
:width: 100%
:alt: A new column zz, a filter switched off, and a box filter drawn on the plot

A new column (`zz = REDSHIFT_FINAL × 2`), a filter switched off, and a box drawn on the plot as a filter.
```

### Object panel

Opens on the right when you click a point (and comes back with the same link):

- **Light curves**, one plot per survey, most-observed first. Filled points are detections, open points (hidden at
  first; click the legend) are observations without one, and the line is the noiseless flux on the half-day grid
  (when the dataset has it). Each band's colour follows its wavelength (ultraviolet magenta, *u* violet, *g* blue,
  *r* green, *i* yellow, *z*/*y* orange, near infrared red, infrared aqua), and bands also differ in marker shape.
  Fluxes are FLUXCAL (zero point 27.5), the same for every survey. Made-up surveys are folded under
  *Made-up surveys (N)* and drawn only when you open it. *Noiseless truth: shown / faded / hidden* draws the line
  normally, faintly behind the observations, or not at all, so you can see what the observations alone look like.
- **Spectra** (if the dataset has 4MOST spectra, see {doc}`spectra`): the observed spectrum, the noiseless
  transient and the host light in the fibre.
- **Host spectrum** and **host images** (if added, see {doc}`hosts` and {doc}`host_images`): the host as each survey
  would see it (noiseless reference images, north up), from the real HST pictures or the smooth models. The display
  works like SAOImage DS9:
  - **Limits** (the values shown as black and white): min–max, zscale, 99.5% to 90% of the pixels, or your own
    min and max in nJy. The limits are printed under each image. On these noiseless images most of the background
    is exactly 0, so zscale (made for noisy images) gives a very narrow range.
  - **Scale** (how values in between are stretched): linear, log, power, square root, squared, asinh (the default),
    sinh, or histogram equalization.
  - **Colours:** grey, heat, cool or viridis, optionally inverted; and the same limits for all bands (the default,
    so bands can be compared) or each band its own.

  These choices are kept in the link, like the rest of the view.
- **All values:** every HEAD column of the object, with a search box.

### Datasets

```{figure} _static/dashboard/datasets.png
:width: 100%
:alt: The Datasets page of TRAIN_03_dev

The Datasets page: facts, which optional parts the dataset has, and its classes.
```

- **Facts:** number of objects and classes, real and made-up surveys, size on disk, the elynx version and git commit
  that made it, and what it is a subset of.
- **Parts:** spectra, host spectra, noiseless curves, host images, made-up surveys and the recipe. A missing part
  shows the command that adds it, with a *Copy* button.
- **Classes:** objects per class. Click a class to see only its objects in the explorer.
- **How it was made:** the recipe (`A_RECIPE.yaml`), the history file and the `elynx rebuild` command that makes the
  dataset again (see {doc}`datasets`).

### Benchmarks

```{figure} _static/dashboard/benchmarks_chart.png
:width: 100%
:alt: The Benchmarks page: the list of tests of train03dev, and T3's balanced accuracy per model and run

The Benchmarks page on the TRAIN_03_dev pilot: every test with when it ran, and T3's balanced accuracy per model,
coloured by run (transfer, elynx, upper, guess), for one window, level and feature set.
```

The *Benchmarks* page shows the results of `elynx bench` (see {doc}`benchmarks`). A benchmark folder
(`<out>/<name>`, made by `elynx bench`) holds one folder per test, `T1`, `T2`, …, each with `results.json`,
`report.md` and `figures/`. Open one with `elynx ui -b FOLDER` or the *Open folder…* button.

- **Tests:** every test with what it measures, when it ran, the code version (git commit) and the datasets used.
  Click one to open it.
- **Chart, for every test.** Each `results.json` stores tables of rows (`runs`, `per_class`, `binned`, …). Columns
  with text are *labels* (model, run, survey, window…), columns with numbers are *metrics* (balanced accuracy,
  NMAD, …). Pick a table and a metric, *Group by* one label (the x-axis) and *Colour by* another (8 values at most).
  - **No mixing by accident:** every other label is fixed to one value (its menus are under the chart's choices),
    so different settings are never averaged together. Pick *(average all)* to average over a label on purpose.
  - **Seeds:** rows that still repeat, usually the same setting with several seeds, are averaged; the line on each
    bar shows the lowest and highest, and the table under the chart gives the numbers. Click a column title to sort.
  - **New tests need nothing new:** since every test stores the same shape, T10, T11 and later tests appear here as
    soon as they have run.
- **Custom views** for tests where a special plot says more:
  - **T3, gap closed:** how much of the gap between a class-frequency guess and training on ELAsTiCC itself is closed
    by training on elynx, per model and feature set.
  - **T8 and T8nn, held-out survey × training:** a matrix of the survey that was held out against what the model was
    trained on.
  - **T3, per-class heatmap:** F1 (or precision, recall) of every class for each model, classes sorted by their
    mean, so the classes that fail everywhere sit together at the bottom.
  - **T3, precision vs recall:** one point per class, sized by its number of objects. Below the diagonal a class is
    predicted too often; above, too rarely.
  - **T3, score vs window:** how the score changes from the first 30 days to the whole light curve, a line per
    model.
  - **T7, forecast error:** the error (top) and the share of points inside the 68% band (bottom, target 0.68)
    against days ahead, or against how many points were seen (the *x axis* menu).
  - **T5nn and T6, coverage:** the share of true values inside the 68% and 95% error bars against those targets.
    Below the line the error bars are too narrow; above, too wide.
  - **T1, elynx vs ELAsTiCC:** for one quantity, each class's median and middle 68% in both datasets, side by side.
  - **T2, feature leakage:** how well a classifier tells elynx from ELAsTiCC per class (AUC), with all features,
    without the most useful one, and from light-curve shape only.
  - **Seed spread (T3 to T8nn):** each seed's value as a dot next to the mean, to see which differences are larger
    than chance.

  - **T3, T4, T8 and T9, confusion matrix:** the true class (rows) against the class it was put in (columns), as
    counts or as the share of each row. For T9, where each unknown class is put. Click a cell to list its objects,
    most confident first (T3, T4 and T8; first seed only, and for T3 full light curves only). An elynx object opens
    in the explorer when its dataset is open; any other object has a *Copy ID* button.
  - **T3 and T9, ROC curves:** the share of a class found against the share of other objects wrongly flagged, as
    the threshold moves, with the AUC in the legend. T3: one class against the rest; T9: unknown against known.
  - **T5, score vs redshift:** bias, scatter or outlier share in bins of the true redshift, a line per run, so it's
    clear where along redshift the estimate goes wrong.
  - **T9, unknown classes:** the AUC (or share caught) of every score and model, then the same per unknown class
    as a heatmap.
  - **T10 and T10nn, drop per family:** how much a held-out family's recall drops, one bar per family grouped by
    broad class, one colour per setting.

  Each has *Copy as code*, PNG and SVG, and a table of its numbers. Tests run before these views were added don't
  have the confusion, ROC and per-object numbers: rerun them to fill those tabs. Learning curves are
  [#165](https://github.com/Rodot-/elynx/issues/165).

```{figure} _static/dashboard/bench_heatmap.png
:width: 100%
:alt: T3's per-class heatmap: F1 of 21 classes for two models, light for low and dark for high scores

T3 on the TRAIN_03_dev pilot: F1 of each class trained on elynx and tested on ELAsTiCC, with the number in each cell.
```
- **Report:** the test's `report.md`, with its tables and figures.
- **Figures:** the saved figures, larger on click.
- **How it was made:** when it ran, the git commit, each dataset's folder and fingerprint (`A_DATASET.json`
  checksum), and the full settings.

```{figure} _static/dashboard/benchmarks_matrix.png
:width: 100%
:alt: T8's matrix of held-out survey against training set, coloured by balanced accuracy

T8 on the TRAIN_03_dev pilot: balanced accuracy on each held-out survey (rows) for each training set (columns).
```

### Runs

```{figure} _static/dashboard/runs.png
:width: 100%
:alt: The Runs page: two generate runs going, a finished benchmark run, and one run's details and progress

The Runs page in the browser tests: two made-up `generate` runs going and a finished benchmark run, with one run
open (its record, progress per class and, further down, resources, commands and log).
```

The *Runs* page follows every long elynx command on this machine: `generate`, the `add-*` commands, exports and
`elynx bench`, whether it was started from a terminal, with `elynx runs start`, from the *New run* page or by
another session. It reads the run records of {doc}`runs` and updates live (every 2 seconds).

- **Going now:** each run's state, how long it has run, its progress and a rough time left, and its latest message.
- **History:** finished, failed, cancelled and interrupted runs, newest first. *Show* filters by state; *Search*
  by command or folder.
- **One run** (click it; the open run is in the link):
  - **Record:** command, folder, start and end, what started it, the machine and process, the elynx version, and the
    error if it failed.
  - **Progress:** `generate` shows each class with its objects kept so far; the `add-*` commands and benchmarks show
    their current step ("step 5 of 24: fine lc seed 1"). The time left assumes the rest goes as fast as so far.
  - **Resources:** memory and CPU of the run's processes (100% CPU is one core) and their GPU memory (with
    `nvidia-smi`).
  - **Links:** *Open the dataset* and, for benchmarks, *Open results* for each test it wrote.
  - **Buttons**, each after a confirmation that shows the command:
    - *Cancel now* stops the run at once (the step it was in is redone when it is resumed);
    - *Cancel after the current class* (`generate` only) lets it finish the class it is working on;
    - *Resume…* (`generate` and `add-survey`, once they have stopped) starts a new run that continues where this one
      stopped, with memory, core and niceness limits pre-filled with half of this machine.

    Only runs on this machine have buttons.
  - **Commands:** the same actions as `elynx runs cancel`, `cancel --after-step`, `resume`, `logs -f` and `show`,
    to copy into a terminal.
  - **Log:** the run's log as it grows (the last 64 kB at first; `elynx runs logs` shows all of it), and the events.
    A run started straight from a terminal prints its messages there instead, so its log here stays short; runs
    started with `elynx runs start` keep everything in the log.
- **Notifications:** when a run that was going finishes, fails, is cancelled, is interrupted or stops responding,
  a message shows at the bottom of the page, whichever page is open. *Turn on browser notifications* also shows them
  as system notifications, so you see them in other tabs and windows. They need a dashboard tab open somewhere;
  [#150](https://github.com/Rodot-/elynx/issues/150) plans ways without one.

Runs on other machines (babybunny, a cluster) are shown only when their records are on this machine; following them
from here comes with the remote launcher.

### New run

```{figure} _static/dashboard/builder.png
:width: 100%
:alt: The New run page: the estimate for a run file, where it was saved, and the form for elynx generate

The *New run* page in the browser tests: the estimate for a small run file (two classes, 100 objects each), where
it was saved, and the start of `elynx generate`'s form with the saved file and an output folder filled in.
```

The *New run* page makes run files and starts runs. Nothing starts without a confirmation.

**1. Settings**

- **Start from** a shipped run file (`configs/runs/`), one you saved before, the settings of an open dataset, or the
  defaults only.
- **The form** lists every run-file setting from `configs/schema.yaml` (the same list as the table on
  {doc}`configuration`), with its default, unit and one line of help. The most used settings come first; *All
  settings* shows the rest by group. An empty field keeps the default; changed fields are marked. Lists and mappings
  are typed as in the file, for example `[rubin, ztf]` or `{SLSN-I: 0.5}`.
- **Check:** mistakes are listed as you type: an unknown setting (usually a typo, with a suggestion), a value of the
  wrong kind, or a value that isn't one of the choices.
- **Estimate:** objects per class, disk space, time and memory, each as a range (see below).
- **Run file text** shows the file as it will be saved, and *Changes from the start point* lists what you changed.
- **Save** writes the file to `$ELYNX_OUTPUT_DIR/run_files/` (or any folder you type). It never replaces a file
  without asking.

**2. Start a run**

- **Command:** `elynx generate`, `add-survey`, `add-host-images`, `add-host-seds`, `add-spectra`, `yields` or any
  `elynx bench` test. The form shows the command's own options (the ones `--help` lists), so new options appear by
  themselves. For `generate`, the saved run file and an output folder under `$ELYNX_OUTPUT_DIR` are filled in.
- **Limits:** memory, cores and niceness, pre-filled with half of this machine. Empty means no cap. Caps need
  systemd (as `elynx runs start`; see {doc}`runs`).
- **Check and start…** shows the exact command (`elynx runs start ... -- generate ...`, which you could also type in
  a terminal), the estimate, and whether this machine has enough free disk, memory and cores. *Start* runs it in the
  background, so it keeps going when you close the page, and opens it on the *Runs* page.
- **Measure class sizes now…** starts `elynx yields` with the saved run file: a short pilot run per class that
  measures how many objects pass the trigger. Rate and tempered class sizes need it; once it has finished, the
  estimate uses its results instead of an even split.

**How the estimates are made** (`elynx.estimate`, numbers in `configs/estimates.yaml`):

- **Objects:** exact for fixed sizes; for rate and tempered sizes, from the cached pilot runs, or an even split (with
  a note) when they haven't been measured yet.
- **Disk:** 0.3 MB per object for the real surveys with FITS and Parquet (TRAIN_03), about half of that in Parquet
  only, plus 6 kB per object for each made-up survey and small amounts for spectra and host spectra (measured on
  TRAIN_03_dev).
- **Time:** worker-seconds per object for each class, from TRAIN_03's own log (7 real surveys), divided by the
  workers. Each class that finishes in a later run records its time, and the newest measurement of a class is used
  instead. More surveys than TRAIN_03's take longer.
- **Memory:** from the most recent finished run of the same command (each run records its peak memory and its
  largest worker's), times the workers; otherwise a measured value (4 GB per worker for `add-survey`) or "not
  measured yet".
- **Ranges** go from half to twice the estimate, because other surveys and settings change the cost.

### Settings and assistants

An assistant (for example Claude Code) can use the dashboard through the same API as the page, with its own token.
The Settings page decides what it may do.

```{figure} _static/dashboard/settings.png
:width: 100%
:alt: The Settings page with the main box and the boxes for each kind of action

The Settings page: the main box, one box per kind of action with what it allows, where it writes and its risk, and
(further down) the log of what assistants did.
```

- **Always allowed:** reading everything the pages show, and changing what is on your screen (the page shows a bar
  "Changed by an assistant" with its note and an *Undo* button).
- **Needs a box:** anything that writes files or runs commands needs the main box ("Allow agents to write files or
  run commands") and that action's box. All are off until you tick them:

  | Box | Allows | Risk |
  |---|---|---|
  | LaTeX and paper exports | *Export for a paper* (see below) | can replace a paper's generated files |
  | Data exports | *Export data…* and *Export table…* (see "Exporting data" and "Exporting a table") | disk space |
  | Edit run files | saving run files on the New run page | later runs use the saved file |
  | Start dataset runs | `generate`, the `add-*` commands and `yields` | cores, memory and disk for hours |
  | Start benchmark runs | `elynx bench` tests | cores, memory and GPU for hours |
  | Cancel or resume runs | the Runs page's buttons | cancelling loses the unfinished class |
  | Delete or overwrite | replacing a file that exists (asks again when ticked) | can't be undone |

  Ticking only *LaTeX and paper exports* allows exactly that.
- **Refusals:** a request without its box gets `403 permission denied: <box>`. Your open page shows which box it
  needs, with a link to Settings, and the assistant is told to ask you instead of working around it.
- **Only you change the boxes:** they are stored in `~/.config/elynx/agent_permissions.yaml` and only the browser's
  token may change them.
- **Log:** every assistant action that writes or runs, and every refusal, is listed at the bottom of the page
  (`~/.local/state/elynx/ui/agent_log.jsonl`).
- **How strong this is:** the boxes stop an assistant that uses the dashboard as intended. They are not a sandbox:
  a program running as you can read the token files, edit the settings file or run `elynx` in a terminal. Your
  assistant's own permission settings (for example Claude Code's) are what limit that.

**Connecting an assistant.** While `elynx ui` runs, the address and the agent token are in
`~/.local/state/elynx/ui/agent.json` (only you can read it; removed when the dashboard stops).
`elynx ui --agent-skill` prints instructions for the assistant, a `SKILL.md` for Claude Code (save it as
`~/.claude/skills/elynx-dashboard/SKILL.md`):

```{literalinclude} ../packages/elynx_interactive/src/elynx_interactive/agent/SKILL.md
:language: markdown
```

## Saving and sharing

- **The link is the view.** The address bar holds the whole view (dataset, axes, colours, filters and the open
  object). Bookmark it or send it: the same link gives the same view, as long as the dashboard on that computer has
  the dataset open.
- **Copy as code** copies a short Python script that makes the same plot with `elynx_data`, pandas and matplotlib,
  for a notebook or a paper. The object panel's *Copy as code* copies the lines that load that object.
- **Benchmark tables:** *Copy as code* copies pandas lines that make the same table from `results.json`. *Copy as
  LaTeX table* copies the table under the chart as a LaTeX `tabular` (with `booktabs`: `\toprule`, `\midrule`):
  groups in rows, colours in columns, each cell the mean with the lowest and highest in brackets. Nothing is saved;
  paste it into your paper. *Export for a paper* (below) writes the table and its macros as files.
- **Save the plot** as PNG, SVG, or one standalone HTML file that keeps the plot interactive and works offline (it
  includes the plotting library, so it is about 5 MB).
- **Selections:** a box or lasso becomes a filter; the bar under the plot then has *Download ids* (one id per line)
  and *Export data…* for all the objects that pass the filters (see "Exporting data" below).

### Exporting data

**Export data…** on the Datasets page (the whole dataset) and in the bar under the explorer's plot (the objects that
pass the filters) starts an export in the background:

```{figure} _static/dashboard/export_data.png
:width: 100%
:alt: The Export data dialog with four formats, the name, the folder, the estimate and the command

Choose the formats; the dialog shows the objects, the steps, a rough size and the exact command before anything starts.
```

- **Formats:** HATS catalogues (for LSDB), a dozynki vetting database, ELAsTiCC-style alerts with DIA tables, and the
  SELDON training file (see {doc}`sharing`). A format whose packages aren't installed is greyed out, with what to
  install.
- **Filtered objects:** a smaller dataset of only them is made first (`SUBSET`, a normal dataset with its own
  recipe, kept), and every format is made from it. The whole dataset is exported as it is, without a copy.
- **Folder:** `$ELYNX_OUTPUT_DIR/exports/data/<name>/`, one folder per format (`SUBSET`, `HATS`, `DOZYNKI`,
  `ALERTS`, `SELDON`), plus `selection_ids.txt`. Another folder can be typed in the dialog.
- **Before starting:** the dialog asks to confirm with the exact command. If the folder already has a format's
  folder that this export didn't make, it says so and asks again before deleting and remaking it.
- **While it runs:** it is one recorded run (`elynx export-selection`), so the Runs page shows which format it is
  on, with notifications when it ends. Cancel stops it; *Resume* (or running the same command again) skips the
  formats already made and redoes the one that was interrupted.
- **Size:** the estimate is rough (measured on TRAIN_03_dev: alerts about 0.2, HATS about 0.6 of the chosen objects'
  share of the dataset). A class with long light curves can be twice that.
- **Without the browser:** the same command works in a terminal:

  ```bash
  elynx export-selection $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev -o MY_EXPORT --ids selection_ids.txt \
      --format hats --format alerts
  ```
- **Assistants** need the *Data exports* box, and *Delete or overwrite* to replace folders.

### Exporting a table

**Export table…** in the explorer's toolbar (and in the bar under the plot) writes chosen columns of the objects the
view shows (on the plot and passing its filters) as a table, for TOPCAT, a spreadsheet or your own code:

```{figure} _static/dashboard/export_table.png
:width: 100%
:alt: The Export table dialog with columns, formats, options and the folder, after writing: the files and a full progress bar

Choose columns, formats and options; before writing, the dialog shows the rows, a rough size, warnings and the
command. Here the table has been written: the files are listed under a full progress bar.
```

- **Where:** a *Choose a folder* dialog opens first, starting at `$ELYNX_OUTPUT_DIR/exports/tables/`; the table goes
  in a new folder `<name>/` there. *Choose…* changes it later. A folder that doesn't exist yet is made.
- **Columns:** any dataset column and any new column (made with *New column…*). SNID, MODEL, the plotted columns
  and the new columns are ticked to start with.
- **Formats:** CSV, Parquet, FITS and ECSV (`table.csv`, `table.parquet`, ...), each one file.
- **Faded objects:** left out unless *Include faded objects* is ticked; then a `FADED` column (true/false) says
  which. The dialog warns how many objects that adds, and warns too when no filter of your own is on (the whole
  dataset).
- **Missing values:** kept as stored (-999, -9 fillers) unless *Write missing values as empty* is ticked (then NaN).
- **Also written:** `view.json` (the view, columns and options) and `README.md` (in words: the dataset, the filters,
  how each new column is made, the row count). The dataset itself is never changed.
- **Before writing:** the dialog asks to confirm; if the folder already has these files, it asks again before
  replacing them.
- **Progress:** tables up to 5 million cells (rows × columns) are written at once with a progress bar; larger ones
  run in the background as `elynx export-table` (on the Runs page).
- **Without the browser, or for another dataset:**

  ```bash
  elynx export-table $ELYNX_OUTPUT_DIR/exports/tables/MY_TABLE/view.json -o NEW_FOLDER -f fits \
      -d $ELYNX_OUTPUT_DIR/ELYNX_FULL_01
  ```
- **Assistants** need the *Data exports* box, and *Delete or overwrite* to replace files.

### Exporting for a paper

Every page has an **Export for a paper…** button that writes LaTeX for a journal, with numbers taken from the data
(never typed by hand):

| Page | Button | What it writes |
|---|---|---|
| Datasets | *Export for a paper…* | a table of the classes (objects, median redshift and the range of 90%, model reference) and one of the surveys |
| Explorer | *Export for a paper…* | the plot as a PDF figure (matplotlib, the same code as *Copy as code*) and its `figure` block |
| Explorer, with filters | *Table for a paper…* | a table of the first 200 objects that pass the filters (id, class, redshift and the plotted columns, with units) |
| Object panel | *Export for a paper…* | its light curves as a PDF figure and a table of its values |
| Benchmarks | *Export for a paper…* | the table under the chart, and a macro for every number in it (`macros.tex`) |
| New run (after saving) | *Settings table for a paper…* | the settings that differ from the defaults, with what each does |

```{figure} _static/dashboard/export.png
:width: 100%
:alt: The Export for a paper dialog with the journal style, the files and the first table

The dialog: journal style, units with siunitx, the files it will write and the first table, before anything is written.
```

- **Journal styles:** AASTeX (ApJ, AJ), MNRAS, A&A or plain LaTeX: `deluxetable` for AASTeX, `table` with
  booktabs otherwise; figures sized to one or both columns with 8 pt fonts. `elynx export-latex --styles` lists which
  are installed here and what to install for the rest: AASTeX 6.31 and MNRAS come with the TeX Live package
  `texlive-publishers` (AASTeX 7 from the AAS), `siunitx` with `texlive-science`, and A&A's class with the A&A
  author kit (it isn't in TeX Live). A style that isn't installed still writes its files; only `preview.tex` won't
  compile, and the README says why.
- **What the folder holds** (`$ELYNX_OUTPUT_DIR/exports/latex/<name>/`): the snippets to `\input`, the PDFs, a
  `references.bib` with the papers cited (models, surveys, LightCurveLynx), a `preview.tex` that puts everything in
  a document of the chosen style, `view.json` and a README. The dialog shows the files first, writes them, checks
  that `preview.tex` compiles, and offers a zip.
- **Remaking it:** each file starts with a comment saying where it came from. `elynx export-latex view.json -o DIR`
  makes the same files without the browser; change the dataset path in `view.json` to remake them for another
  dataset (for example ELYNX_FULL_01).
- **References** come from `docs/references.bib`: one entry per reference on {doc}`references`, fetched from NASA
  ADS. A model's reference is the one cited in its row on {doc}`classes`.
- **Assistants** need the *LaTeX and paper exports* box, and *Delete or overwrite* to replace an export.

## Limits

- **Memory:** columns are read when a plot needs them and kept in a cache of at most 1 GB
  (`ELYNX_UI_CACHE_MB` changes it). One HEAD column of a million objects is 8 MB. An object's light curves are read
  from its own chunk file only.
- **Speed:** on TRAIN_03_dev (28,554 objects, 20 GB) the sky map takes about 1 second the first time, and an object
  panel about 1 second.
- **Live updates:** the live channel looks at the run records every 2 seconds, and a run's resources every 2
  seconds while it is open. Reading them takes a few milliseconds for hundreds of runs; `elynx runs prune` removes
  old records.
- **Not yet:** images at each observation (`draw_visits`); see the next section.
- **Starting runs:** the page can start, cancel and resume runs for whoever has its link (the token), as the
  terminal can. Assistants have their own token and only the permissions ticked on Settings. Comparing two
  benchmark folders side by side is planned as an extra.

## What comes next

The dashboard grows in steps, one pull request each (plan in [#144](https://github.com/Rodot-/elynx/issues/144)):

1. Run registry and `elynx runs` (done: {doc}`runs`).
2. **Dataset explorer** (this page).
3. **Benchmark result pages** (this page).
4. **Following runs and benchmarks live**, with notifications and run history (this page).
5. **Making run files and starting runs**, with estimates of time, disk and memory (this page).
6. **Assistants and the Settings page** (this page). An MCP server on top of the same API and permissions comes
   later.
7. Extras, one pull request each: **LaTeX exports for papers** and **data exports started from the page** (this
   page);
   side-by-side comparison, a data-quality page, animated observing plans, an alert-broker playground and a
   "virtual observatory" for teaching.

## For contributors

The code is in `packages/elynx_interactive`:

| Part | What it does |
|---|---|
| `data.py` | The only code that reads datasets: summary, columns, plot points (with sampling), one object |
| `bench.py` | The only code that reads benchmark results: tests, tables (labels and metrics), averages, LaTeX |
| `live.py` | The only code that reads run records (`elynx.runs`): list, progress from events, log tail, resources |
| `builder.py` | The run builder: settings form (from `elynx.schema`), command forms (from the command line's options), saving run files, previews and starting runs |
| `server.py` | The HTTP API (`/api/...`; the full list is at `/api/docs` while it runs), the token checks, and the live channel (`/api/live`, Server-Sent Events) |
| `latex.py` | Export for a paper: journal styles, tables, macros, figures, the `.bib` and `preview.tex` (also `elynx export-latex`) |
| `permissions.py` | What assistants may do: the boxes, which action needs which box (`ROUTES`), the agent connection file and the log |
| `agent/SKILL.md` | Instructions for assistants (`elynx ui --agent-skill`) |
| `registry.py` | Pages, exporters and custom benchmark views register here, so new ones need no changes elsewhere |
| `codegen.py` | Copy as code |
| `static/` | The pages: `index.html`, `app.js` (shell, view state, folder picker), `colors.js`, `views/*.js` |
| `static/vendor/` | Plotly.js, copied in at a fixed version (`THIRD_PARTY.md`) |

**Rules that keep it easy to extend** (from #144):

- Nothing about classes, surveys or bands is written into the code: they come from the dataset, the class map and
  the survey cards. Band colours come from each band's wavelength.
- Columns the dashboard doesn't know are still shown, plotted and filtered.
- An object's products (light curves, spectra, images) are a typed list; each type has its own viewer, so a new kind
  of product needs only a new viewer.
- Every page action is an API call, and the view is one JSON object in the address bar.
- A part a dataset lacks is shown as "not added", with the command that adds it.

**Adding a page:** write `static/views/NAME.js` exporting `render(root, ctx)` and call
`registry.add_page("NAME", "Title", "views/NAME.js", order)` (`needs_dataset=False` for a page that works without a
dataset). **Adding an export:** call `registry.add_exporter(...)` with its command.

**Adding a custom benchmark view:** write `static/views/bench_NAME.js` exporting `render(root, ctx)` (`ctx.test`,
`ctx.folder`, `ctx.table` and `ctx.desc`, the table's labels and metrics; fetch averages from
`/api/benchmarks/{folder}/tests/{test}/tables/{table}/aggregate`, and a test's objects from
`POST /api/benchmarks/{folder}/tests/{test}/predictions` with `{"fixed": {...}}`) and call
`registry.add_bench_view("NAME", "Title", "views/bench_NAME.js", ["T3"], "table")`. A test with no custom view still
gets the generic chart, so a new benchmark test doesn't need one.

**Live updates:** pages call `ctx.onRuns(fn)` to get the run list whenever it changes (one connection per tab,
opened by `app.js`, which also shows the notifications). A page can open its own `EventSource("/api/live?run=ID")`
for one run's details and log.

**Progress of a new long command:** add it to `TRACKED` in `elynx/runs.py`, then call `runs.step(label, i, n)` at
each step (or `runs.event("class_start", ...)` and `progress` events, as `generate` does). Benchmarks use
`elynx_data.benchmarks.progress.Steps`, which does nothing when `elynx` isn't installed. The Runs page shows them
with no changes.

**A new run-file setting:** add it to `configs/schema.yaml` (type, default, group, one line of help). The form, the
checks and the docs' settings table pick it up; `tests/test_schema.py` fails if a setting in `default.yaml` or a
run file is missing there. **A new command:** add it to `builder.LAUNCHABLE` (it can then be started from the page,
with a form made from its options) or to `builder.LEFT_OUT` with the reason; `tests/test_builder.py` fails
otherwise.

**A new action that writes or runs** (any route that isn't a GET): list it in `permissions.ROUTES` with the box it
needs (or `read`, `view`, `user only`), and call `guard(request, "<box>")` in the route before doing anything;
`tests/test_agents.py` fails if a route isn't listed. A new kind of action gets a new entry in
`permissions.PERMISSIONS` (off by default) with what it allows, where it writes and its risk.

**A new export kind:** add a function to `latex.EXPORTERS` (and a line to `latex.KINDS`) that adds its files to
the `Export`, and a case to `views` in `tests/test_latex.py`: the test builds every kind in every installed style
with pdflatex. Buttons open `views/export.js`'s dialog with `{kind: ..., ...}`.

**JavaScript:** plain modules, no framework, no build step and no npm. Libraries are copied into `static/vendor/` at
a fixed version and listed in `THIRD_PARTY.md` with their checksum and licence; nothing is loaded from the internet.
Update one library per pull request, after running the browser tests.

**Tests:**

- `packages/elynx_interactive/tests`: the API on a tiny made-up dataset and benchmark folder, and checks of the static files (every page
  and import exists, nothing loads from the internet, every library is listed).
- `packages/elynx_interactive/tests/browser`: every page in Chromium and Firefox with Playwright, plus a syntax
  check of every JavaScript module. Playwright lives in its own small environment; see the `README.md` there. The
  screenshots on this page come from the same steps, run on TRAIN_03_dev; the Runs page's comes from the tests'
  made-up runs (`fake_run.py`).
