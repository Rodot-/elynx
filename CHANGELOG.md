# Changelog

All notable changes to elynx are listed here, newest first.

Versions are `MAJOR.MINOR.PATCH`. While MAJOR is 0: MINOR goes up for new features or anything that
changes simulated values or file formats; PATCH goes up for bug fixes and documentation.
The version is set in one place, `src/elynx/__init__.py`, and each release has a git tag (`v0.1.0`).

Before the first tag, all code already called itself `0.1.0`. So TRAIN_02 and TRAIN_03 say
`ELYNXVER = 0.1.0`, although they were made at different commits: use `ELYNXGIT` to tell them apart.

## Unreleased

- **Host spectra from LePhare's own best fits (#115).** New run option `hosts: {sed: true, sed_model: lephare}`
  (and `elynx add-host-seds --model lephare`) rebuilds each COSMOS2020 host's spectrum from the LePhare BC03 fit
  COSMOS2020 made for its stellar masses (template, age, E(B-V), dust law; emission lines as LePhare adds them),
  instead of the EAZY-template fit. Only the brightness is fitted to the photometry. New HEAD columns
  `SIM_HOSTSED_LP_*`. Hosts without a LePhare fit (NSA galaxies) keep their EAZY spectrum. The rebuilt spectra
  give back COSMOS2020's stellar masses to 0.014 dex (median; 68% within 0.002-0.024 dex). New scripts
  `fetch_lephare_bc03.py` (templates from the LePhare data repository, values from IRSA) and
  `fit_host_seds_lephare.py`. EAZY stays the default, so existing run files give the same results.
- **Benchmark T14: real ZTF transients (#143).** New `elynx bench real-ztf` tests classifiers trained only on elynx
  on the ZTF Bright Transient Survey (7,149 spectroscopically classified transients at 19 mag or brighter, with
  ZTF alert light curves from ALeRCE; `scripts/fetch_ztf_bts.py`). It compares the scores on simulated and real
  ZTF data for three training sets: a new ZTF-triggered elynx sample (`configs/runs/ztf_bts_dev.yaml`), the real
  surveys except ZTF, and the randomized surveys only. `configs/runs/ztf_bts.yaml` makes the paper-size sample
  (ELYNX_ZTFBTS_01, 1,000 per class) to go with ELYNX_FULL_01. With TRAIN_03_dev the classifier trained on simulated ZTF
  drops from 0.34 to 0.23 balanced accuracy on real data; the ones that never saw ZTF drop only 0.02-0.04.
- **Fix: very nearby objects with a peculiar velocity towards us (#143).** When the velocity made the observed
  redshift zero or negative the run stopped ("Redshift must be non-negative"); those objects now get the
  velocity's sign flipped. Runs that worked before give the same results.
- **Infrared tail checked against JWST spectra, and a late-phase shape (#124).** Real JWST NIRSpec spectra of
  four nearby supernovae show the λ⁻² tail past a model's red edge is too faint. `sed_extension.index: 1.2`
  matches Type II SNe at 3-5 micron in their first two months. New `sed_extension.late_shape`: SNe get a
  measured shape at 2-5 micron, blended in 100-230 days after t0 (SN Ia from SN 2021aefx; Type II and
  stripped-envelope from SN 2022acko, 2023ixf and 2024ggi; `src/elynx/models/late_ir_shapes.csv`, built by
  `scripts/build_late_ir_shapes.py`). The training run file (ELYNX_FULL_01) uses both. Run files without
  `late_shape` give the same results as before.
- **Pierel et al. 2018 templates replace the s11 classes (#124).** New classes SNII-P18 (24 II-P) and SNIbc-P18
  (7 Ib, 8 Ic): the SDSS, SNLS and CSP templates extended to 2.5 micron with colours fitted to near-infrared
  photometry (sncosmo `snana-*` version 2.0; `name@version` now picks a source version). They replace SNII-s11 and
  SNIbc-s11, which stop at 1.49 micron and are now `retired: true`: left out of `transients` and `all`, but still
  usable by name, so datasets made with them can still be extended. The class count stays 50.
- **T11 with T8's network (#163).** New `elynx bench survey-model-transfer-nn` (report in `T11nn`): T11's four
  cells with T8's GRU on T8's export, for JWST and Roman by default (`survey_model_transfer_nn` section). On
  TRAIN_03_dev, trained on randomized surveys without the family, the network sorts Roman's other objects better
  than the trees (balanced accuracy 0.65 against 0.37), but misses the left-out family more often.
- **T11 tested on ELAsTiCC (#164).** `elynx bench survey-model-transfer` also tests on ELAsTiCC's LSST objects of
  the models elynx shares with it (`survey_model_transfer.elasticc`, on by default; skipped without the ELAsTiCC
  dataset). T8's wavelength-grid features are computed for them once (`survey_features_elasticc.parquet`).
- **Benchmark T13: 4MOST spectra (#138).** `elynx bench spectra` asks how much one classification spectrum
  helps. On the T3 objects with a TiDES-like spectrum (split per class 70/10/20), it compares T4's network on the
  light curve (`lc`), a small 1D convolutional network on the spectrum (`spec`) and both (`lc+spec`), with scores
  by the spectrum's S/N and per class, and the redshift from spectra against host photo-zs. `spectra.more` adds
  training spectra from a copy of the dataset made with `elynx add-spectra --visits all`.
  (Docs: the fine-level light-curve score is 0.14, not 0.15; its mean, 0.145, had been rounded up by hand.)
- **False (bogus) detections (#90).** A run file's `bogus` section adds false detections at the object's position:
  each visit has a small chance (LSST 450 per square degree per visit, ZTF 160; other surveys none unless set),
  with an S/N just above the detection limit added to `FLUXCAL`. Optionally more on bright hosts
  (`host_factor`). They look like real detections in `PHOTFLAG`; the truth is in `SIM_BOGUS` (PHOT) and
  `SIM_NBOGUS_<SURVEY>` (HEAD). They never set off the trigger unless `count_for_trigger: true`. Off by
  default; own random numbers, so nothing else changes.
- **Named splits stored in a dataset (#187).** A dataset's train, validation and test splits can live in its
  `SPLITS/` folder as small files that pick its rows and columns: `base.yaml` + `base.parquet` (which part each
  object is in; 80/10/10 with templates kept together by default), and child splits that only narrow their parent
  (models, surveys per part, columns, days). Loaded by name (`elynx_data.named_splits.load_split("ELYNX_FULL_01_TEST")`).
  New `elynx split make|child|check|list`, and a run-file `splits` section that draws `base` when the run ends (on in
  the ELYNX_FULL_01 run file).
  The benchmark run file can name a stored split (`split: ELYNX_FULL_01_TEST`): T3 and T5 then train on its train
  part and T3 tests on its test part, for every seed.
- **Fixed: `add-survey` crashed** (`'list' object has no attribute 'step'`) since the dashboard's live runs (#149):
  a local list of the dataset's runs hid the progress module. It stopped before writing any data, leaving the run
  marked unfinished; running the same `add-survey` again continues it.
- **A different atmosphere for every visit (#57).** Made-up ground surveys can give each visit its own airmass
  (from the site's latitude, the object's declination and the hour angle) and water vapour (per night), with
  `atmosphere: {per_visit: true}` or `atmosphere_per_visit: true` in the run file (off by default). Each visit is
  calibrated on a G star (the Sun's CALSPEC spectrum; `scripts/fetch_star_spectrum.py`), so only the colour error is
  left. New PHOT columns `SIM_AIRMASS`, `SIM_PWV_MM`, `SIM_ATM_DMAG`. New made-up ground surveys record a site
  `latitude`.
- **Ready for the next LightCurveLynx (#102).** SED templates are built with LightCurveLynx's new grid constructor
  when it has one (their PR #1123, after 0.8.5), and the 0.8.5 fast path also sets `baseline_interp`, which the
  new `evaluate_sed` reads. Unsorted or repeated axes are sorted here (first value kept), because `from_components`
  is deprecated and no longer sorts.
- **HST host stamps on the sky's frame (#167).** GalSim's COSMOS pictures (and their bulge+disk fits) came in the
  HST camera's frame; they are now mirrored and turned by 260.2°, so a stored stamp has north up like the real
  survey stamps (exact matches: median 0.4° from Legacy Surveys, was 40.5°). `HOSTIMG.json` and `BULGE.json` are
  version 2; remake older stamps with `elynx add-host-images --overwrite`, which now keeps the real survey
  stamps (`real_*`) when the host list is unchanged (it used to delete them).
- **Spec-z like ELAsTiCC's (#135).** New `hosts.specz.model: elasticc`, from PLAsTiCC's public efficiency files
  (Kessler et al. 2019): host spec-z chance by true redshift, separate for LSST deep fields (by position, or
  `ddf_by: visits`), and a spectroscopic classification of the transient by its true i-band peak times ELAsTiCC's
  per-class factor (by broad class; settable per class). New HEAD columns `SIM_PEAKMAG_LSST_i`, `SIM_LSST_DDF`,
  `SIM_SPEC_CONFIRMED`. New `elynx add-specz` gives a finished dataset the same values a new run would. `simple`
  stays the default and the training run file keeps `tides`.
- **Real JWST host images (#25).** `elynx add-real-host-images -s jwst` cuts 256×256 stamps (0.06" pixels) in F115W,
  F150W, F277W and F444W from the COSMOS-Web DR1 NIRCam mosaics, for the third of hosts they cover (TRAIN_03_dev: 5,936 of 17,533).
  `scripts/fetch_host_image_sources.py jwst` downloads the mosaics (59 GB). When a source's tiles are tilted and
  resampled, the stamp now also keeps the noise image.
- **Benchmark T11, survey and model transfer together (#142).** New `elynx bench survey-model-transfer`: for each
  held-out real survey and family of models, four classifiers (real or randomized surveys × with or without the
  family) are tested on the family's objects seen by that survey. The report gives each effect on its own, both
  together, and their interaction. Uses T8's features and T10's families; small cells are skipped and listed
  (`survey_model_transfer.min_test`).
- **TRAIN_03 deleted (#168).** The docs now call TRAIN_01 to TRAIN_03 development datasets (TRAIN_04 is the one to be
  released, #28) and say TRAIN_03 was deleted on 2026-12-22. Examples, `--help` texts and docstrings use TRAIN_03_dev,
  and the slow real-dataset tests use TRAIN_03_dev in place of TRAIN_03. Numbers measured on TRAIN_03 stay as they
  were.
- **Benchmark T9, unknown classes (#88).** New `elynx bench openset`: models trained on elynx score ELAsTiCC's 10
  non-transient classes (AGN, variable stars, dwarf novae, flares, microlensing) against the shared classes, with
  T3's class probabilities, T4's probabilities and internal-representation distances, and an isolation forest;
  AUC and the share of unknowns caught when 95% of known objects pass, for full light curves and the first 30
  days. T3 and T4 now save their elynx-trained models of the first seed (`save_models`, on by default).
- **More benchmark views, part 2 of #148.** T3, T4, T8 and T9 now also store confusion counts; T3 and T9 store ROC
  curves; T3, T4 and T8 store each test object's result (`predictions.parquet`). New tabs on `elynx ui`'s
  Benchmarks page: a confusion matrix (click a cell to list its objects; elynx objects open in the explorer), ROC
  curves, T5's scores against redshift, a T9 summary, and T10's drop per family. Rerun a test to fill its new tabs.
- **Fix:** the Benchmarks page no longer fails on results with NaN in them (T9's per-class table had some).
- **Run registry and `elynx runs` (#144, first step of the dashboard).** Long commands (`generate`, `add-*`,
  exports, `bench ...`) record themselves in `~/.local/state/elynx/runs/`: command, folder, progress events,
  heartbeat and log. `elynx runs list/show/logs/cancel/resume/prune` works from any terminal, on runs started
  anywhere. `elynx runs start -- <command>` starts a run detached (a `systemd --user` service with optional memory
  and CPU caps), so it keeps going when the terminal closes. A second command writing to a dataset folder already
  in use is refused. `generate` writes progress events per class. Before `elynx runs start`, free disk, memory and
  cores are checked against the run's needs, and you are asked to confirm if they look short. New
  `elynx settings show/set/reset` (stored in `~/.config/elynx/settings.yaml`): where the records live
  (`runs.state_dir`), how cancel stops a run (`runs.cancel`: at once, the default, or after the current class), and
  the resource check (`runs.check_resources`).
- **Explorer filters, part 2 of #154.** In `elynx ui`'s explorer:
  - **Filter states:** each filter chip switches between on (hide), faded (draw grey; at most
    `ui.max_faded_points`, default 50,000) and off (ignore).
  - **Missing values:** plotted columns get a removable `missing(COLUMN)` filter (NaN, -999 host fillers, -9
    spec-z and spectrum fillers, from `elynx_data.missing`); setting `ui.auto_filter_missing`, also on the
    Settings page.
  - **New columns:** *New column…* builds columns from others (arithmetic, log10, comparisons, and/or, if/else),
    evaluated on the server with numpy and kept in the view's link.
  - **Box and lasso filters:** a drawn shape becomes a filter `box(x, y, ID)` or `lasso(x, y, ID)` applied to every
    object; the bar under the plot exports or downloads all objects that pass the filters (replacing the
    selection of plotted points).
  - **Copy as code** and *Export for a paper* reproduce all of these.
- **Explorer table exports, part 3 of #154.** *Export table…* in `elynx ui`'s explorer writes chosen dataset and
  new columns of the objects the view shows as CSV, Parquet, FITS or ECSV, in a new folder with `view.json` and a
  plain-words `README.md` (never into the dataset). A folder dialog asks where first (default
  `$ELYNX_OUTPUT_DIR/exports/tables/`); options to include faded objects (with a `FADED` column; the dialog warns how
  many that adds, and when no filter is on) and to write missing values as empty. Small tables are written at once
  with a progress bar; above 5 million cells it runs as `elynx export-table`, a recorded run. New command
  `elynx export-table VIEW -o DIR [-d DATASET]` remakes a table, also for another dataset. *New column…* now offers
  text columns only where they work (as *a* in = and ≠). *Export data…* also gets the *Choose…* folder dialog.
- **More benchmark views, part 1 of #148.** Eight new tabs on `elynx ui`'s Benchmarks page, from numbers the tests
  already store: T3 per-class heatmap, precision vs recall and score vs window; T7 forecast error against horizon or
  cut (error and coverage in two panels); T5nn/T6 coverage against its targets; T1 elynx vs ELAsTiCC per class; T2
  feature leakage; and seed spread for T3–T8nn. Each has copy as code, PNG/SVG and a table of its numbers.
- **Fix: Benchmarks page error on quick clicks.** Clicking another test or tab while the *Chart* tab was still
  loading could show a "Cannot read properties of undefined" error, because the older render carried on with
  choices that no longer matched its table. Older renders now stop as soon as a newer one starts. Found as a
  browser test that failed about one run in ten while the machine was busy.
- **Dashboard step 7b: data exports from the page (#144).** *Export data…* on the Datasets page (whole dataset) and
  in the explorer's selection bar (selected objects; replaces *How to export…*) starts a recorded run.
  - **New command `elynx export-selection DS -o DIR -f FORMAT [--ids FILE]`:** with ids, first a smaller dataset of
    them (`DIR/SUBSET`, kept), then each format (`HATS`, `DOZYNKI`, `ALERTS`, `SELDON`). One step per format on the
    Runs page; `DIR/export_state.json` records finished formats, so resuming skips them and redoes an interrupted
    one. Folders it didn't make are only replaced with `--overwrite` (the page asks first).
  - HATS: very small catalogues are now made without hats-import's sky pictures, which fail for them.
  - Assistants need *Data exports* (and *Delete or overwrite* to replace folders).
- **Dashboard step 2: explore a dataset in the browser (#144).** New package `packages/elynx_interactive` and command
  `elynx ui [-d DATASET]` (read-only). Without `-d`, a folder picker opens at `$ELYNX_OUTPUT_DIR`.
  - **Explorer:** every object on a sky map or on any two HEAD columns, coloured by broad class, class or any column,
    with filters, hover, click to open, and box/lasso selection. Above 200,000 points, a sample that keeps each
    class's share, over shading of all points.
  - **Object panel:** light curves per survey with the noiseless truth (made-up surveys folded), 4MOST spectra, host
    spectrum, host images, and every HEAD value.
  - **Datasets page:** facts, which optional parts exist (with the command that adds a missing one), classes, and the
    recipe and rebuild command.
  - **Sharing:** the view is in the address bar; copy as code (Python with `elynx_data`); PNG, SVG and standalone
    HTML; download the ids of a selection and copy the export commands.
  - **Safety:** listens on 127.0.0.1 only and needs the printed token. Plotly.js 4.3.1 is copied in
    (`THIRD_PARTY.md`); nothing loads from the internet.
  - **Tests:** API tests on a tiny dataset, and browser tests in Chromium and Firefox (Playwright, in its own
    environment). Docs: a new page, "The dashboard", and tutorial 7.
- **`elynx subset --ids FILE`** keeps exactly the listed objects (for example a dashboard selection). The list is saved
  as `A_SUBSET_IDS.txt` and in the recipe, so `elynx rebuild` keeps the same objects.
- **Dashboard step 3: benchmark result pages (#144).** `elynx ui -b FOLDER` (or the folder picker, which now marks
  benchmark folders) opens the results of `elynx bench`, read-only.
  - **Every test:** what it measures, when it ran, the git commit and the datasets used.
  - **A generic chart for every test:** pick a table and a metric, group by one label, colour by another; other
    labels are fixed to one value or averaged on purpose; seeds are averaged, with the lowest and highest shown;
    a sortable table below. Later tests (T10, T11) need no dashboard changes.
  - **Custom views:** T3 gap closed, and a held-out survey × training matrix for T8 and T8nn. More ideas: #148.
  - **Report, figures and provenance** (settings, dataset fingerprints) per test.
  - **Copy as code** (pandas from `results.json`) and **Copy as LaTeX table** (booktabs; to the clipboard, no file).
  - **Fixed:** quickly switching pages could add an older page's content to the new one.

- **Dashboard step 4: follow runs live (#144).** A new *Runs* page in `elynx ui`, read-only.
  - **Every recorded run** on this machine (`generate`, `add-*`, exports, `bench`), whatever started it, with its
    live state, progress and rough time left; history filters by state and by command or folder.
  - **One run:** progress per class (`generate`) or per step (`add-*`, benchmarks), memory, CPU and GPU memory of its
    processes, the log as it grows, the timeline of events, and links to the dataset or benchmark results it made.
    Cancel and resume are commands to copy; buttons come with step 5.
  - **Notifications:** a message in the page, and a browser notification if allowed, when a run finishes, fails, is
    cancelled, is interrupted or stops responding (only while a dashboard tab is open; #150 is for other ways).
  - **Progress events:** benchmark tests report each step (usually one seed of one setting) and where their results
    went; `add-survey`, `add-spectra` and `add-host-seds` report each class, `add-host-images` each batch of hosts,
    and `generate` numbers its classes. New helper `elynx.runs.step()`.

- **Explorer enhancements, object panel (#154).** Host images get DS9-like display choices: limits (min–max,
  zscale, percentiles or your own), scales (linear, log, power, square root, squared, asinh, sinh, histogram
  equalization) and colour maps, with one set of limits for all bands or one per band (`static/imagescale.js`).
  The noiseless truth curves can be shown, faded or hidden. Both choices are kept in the link.
  - New `elynx_data.missing`: which values mean "missing" in each column (NaN or empty always; -999 in host
    columns; -9 in spec-z, hostless photo-z and spectrum columns), for the explorer's automatic filters next.
- **Dashboard step 7a: LaTeX exports for papers (#144).** *Export for a paper…* on the Datasets, Explorer, object,
  Benchmarks and New run pages, and `elynx export-latex VIEW.json -o DIR` without the browser (module
  `elynx_interactive.latex`).
  - **Kinds:** class and survey tables of a dataset (with each model's reference), a table of selected objects
    (with units), the explorer's plot and one object's light curves as PDF figures with `figure` blocks, benchmark
    tables with one macro per number, and a table of a run file's settings.
  - **Styles:** AASTeX (6.31 or 7), MNRAS, A&A and plain LaTeX, with siunitx units as an option; missing classes are
    listed with what to install (`elynx export-latex --styles`), and the files are still written.
  - **Each export** is a folder (`$ELYNX_OUTPUT_DIR/exports/latex/<name>`) with a `preview.tex` that compiles the
    snippets, a `references.bib`, `view.json` to remake it and a README; downloadable as a zip.
  - **New `docs/references.bib`:** BibTeX from NASA ADS for all 137 references on the references page, keyed by
    their anchors; `tests/test_references.py` checks that each matches the page's DOI, arXiv id or ADS link.
  - Assistants need *LaTeX and paper exports* (and *Delete or overwrite* to replace one). Tests build every kind in
    every installed style with pdflatex.
- **Dashboard step 6: assistants and the Settings page (#144).** An assistant (for example Claude Code) can use
  `elynx ui` through its HTTP API with its own token (header `X-Elynx-Agent-Token`; `elynx ui` writes the address
  and token to `~/.local/state/elynx/ui/agent.json`, readable only by you, and removes it when it stops).
  - **Always allowed:** reading everything the pages show, and changing what is on your screen (`PUT /api/view`; the
    page shows "Changed by an assistant" with *Undo*).
  - **Settings page:** a main box plus one box per kind of action (LaTeX and paper exports, data exports, edit run
    files, start dataset runs, start benchmark runs, cancel or resume runs, delete or overwrite), all off by
    default, each with what it allows, where it writes and its risk. Stored in
    `~/.config/elynx/agent_permissions.yaml`; only the browser can change them.
  - **Refusals:** `403 permission denied: <box>`, and open pages show which box is needed. Every assistant action
    and refusal is logged and listed on Settings.
  - **Instructions:** `elynx ui --agent-skill` prints a `SKILL.md` for assistants; `GET /api/agent/help` says what
    is allowed now.
  - **Tests:** every route that isn't a GET must say which box it needs (`permissions.ROUTES`); API tests for each
    box and refusal; a browser test in Chromium and Firefox. Docs: the dashboard page and tutorial 11.
- **Dashboard step 5: make run files and start runs (#144).** A new *New run* page in `elynx ui`:
  - **Settings form** made from `configs/schema.yaml`, a new list of every run-file setting (107) with type,
    default, choices, unit and one line of help. Start from a shipped run file, a saved one, an open dataset's
    settings or the defaults; mistakes (unknown settings with a suggestion, wrong types, bad choices) are listed as
    you type; the run file's text and the changes are shown; save to `$ELYNX_OUTPUT_DIR/run_files/` (never replaces a
    file without asking). New module `elynx.schema` (`check`, `flatten`, `diff`). The Configuration page's table of
    settings is now made from the same list when the docs are built, so it covers every setting (it listed about 20).
  - **Estimates** (new module `elynx.estimate`, numbers in `configs/estimates.yaml`): objects per class (cached
    pilot runs for rate and tempered sizes, else an even split), disk, time and memory, as ranges. Time per object
    per class comes from TRAIN_03's log and is replaced by newer runs: `generate`'s `class_done` events now record
    `seconds` and `jobs`, and every run records its peak memory in `status.json`. `elynx runs start`'s disk check uses
    the same estimates; it counted the 0.3 MB per object as Parquet only and doubled it for FITS, but 0.3 MB already
    includes both.
  - **Starting runs:** `generate`, `add-survey`, `add-host-images`, `add-host-seds`, `add-spectra`, `yields`
    (*Measure class sizes now*) and every `bench` test, with forms made from each command's own options and limits
    pre-filled with half of the machine. A confirmation shows the exact `elynx runs start` command, the estimate and
    any resource warnings first. `elynx yields` is now a recorded run.
  - **Runs page buttons:** *Cancel now*, *Cancel after the current class* and *Resume…*, each after a confirmation.
  - **Tests:** every CLI command is startable from the page or listed as left out with a reason; every setting in
    `default.yaml` and the run files is in the schema with the same default; browser tests for the new page and the
    buttons in Chromium and Firefox. Docs: the dashboard page, tutorial 10, the runs page and the Configuration page.
- **4MOST spectra (#37).** New run setting `spectra:` and command `elynx add-spectra`: objects picked by TiDES's
  live selection (LSST, 5σ in 3 bands over 2 nights, brighter than 22.5 mag, a 4-day queue that each later bright
  observation extends by 4 days) get one 4MOST spectrum
  when 4MOST next visits their field (random visits, 14 days apart on average; or `visits: all`). Spectra use
  SNANA's 4MOST table through LightCurveLynx (287 bins, 3,900-8,205 Å, 2,700 s), include the host's light in a
  1.45" fibre, and are stored in `*_SPEC.parquet`, with `SPEC_*` and `SIM_SPEC_*` HEAD columns. A classifiable
  spectrum gives `SPEC_Z`. On in the training run file; off by default. `elynx subset` now also copies
  `*_HOSTSED.parquet` and `*_SPEC.parquet`. The spec-z model and spectra settings are now part of a dataset's
  fingerprint.
- **Benchmark T10, model transfer (#139).** New `elynx bench model-transfer`: in each broad class with more than
  one model, one model or one family of models is left out of training and the classifier is tested on it, within
  elynx, within ELAsTiCC and from elynx to ELAsTiCC; reports the drop in recall against having it in training.
  Families are set in the run file (`model_transfer.families`). `elynx bench model-transfer-nn` does the same with
  T4's GRU on the light-curve points, family-out folds only (report in `T10nn`; settings `model_transfer_nn`).
- **Spec-z selection like 4MOST's TiDES (#37).** `hosts.specz.model: tides` gives a host a spectroscopic redshift
  only if the object is in the 4MOST footprint, its LSST light curve passes TiDES's host selection (detected in 3
  bands over 2 nights, rose and faded in 2 bands, then 50 days undetected), the host has r ≤ 24, and a success
  chance (50% at r = 23.5) passes. New HEAD column `SIM_SPECZ_SELECTED`. Default stays `simple`; the training run
  file uses `tides`.
- **Host images: colour gradients and per-visit images (#30).** `elynx add-host-images` also writes bulge maps
  (from GalSim's bulge+disk fits) and, with host spectra, bulge spectra (an old-star template scaled to the fit's
  F814W share); `--bulge-only` adds them to an existing `HOSTIMG/`, and `elynx subset` and `elynx rebuild` carry
  them. In `elynx_data`, `gradients=True` draws bulge and disk with their own colours (band totals unchanged);
  `HostImages.draw_visits` gives science, reference and difference images per observation (the visit's own PSF,
  sky noise and photon noise, plus the transient); `read_visits` reads one survey's PHOT rows;
  `HostImageLoader(gradients=, visits=)`; the new command `elynx visit-stamps` writes per-visit images of chosen
  objects to FITS. Off by default: existing code gives the same images. TRAIN_03_dev has the new files (27% of
  hosts have a usable fit). Docs: "Host-galaxy images" page.
- **Alerts and DIA tables (#35):** new command `elynx alerts` (module `elynx_data.alerts`, optional package
  `fastavro`) writes a dataset's LSST points as alerts in ELAsTiCC's Avro schema (`elasticc.v0_9_1`; same schema
  fingerprint as ELAsTiCC's files), one file per night, each with 365 days of earlier detections and forced
  photometry, plus DiaObject, DiaSource, DiaForcedSource and Truth tables (Parquet). FLUXCAL by default,
  `--flux-unit nJy` as an option. The dataset is only read. Docs: "Sharing datasets" page.

- **More models (#32), step 4 (PR #131):** no code. MOSFiT and the microlensing packages (pyLIMA, BAGLE,
  VBMicrolensing) are not on conda-forge. MOSFiT is skipped, since redback and the PLAsTiCC MOSFiT grids already
  cover its models; microlensing moves to the non-transient classes (#33).

- LightCurveLynx 0.8.5 (issue #102). Simulated values are unchanged: a seeded run of 5 classes (SNIa-SALT3, TDE,
  SLSN-I-Magnetar, SNIax, KN_B19; 30 each; Rubin, ZTF and JWST; seed 7) gives identical values with 0.8.4 and 0.8.5.
  0.8.5 includes LightCurveLynx's faster template building (their PR #1112), but it is still 10-14 times slower than
  elynx's own (all SNIax templates: 42 s against 3.9 s; KN_K17: 136 s against 9.9 s; same values), so elynx keeps
  `grid_sed_template`. Most of the time goes to sorting every grid cell three times while unpacking a three-column
  table; a constructor that takes the grid directly was requested upstream (lincc-frameworks/lightcurvelynx#1122; draft in #130).
- Docs (review of code, docs and paper): References lists the ATLAS (Tonry et al. 2018, Smith et al. 2020) and
  SkyMapper (Onken et al. 2024, Bessell et al. 2011) papers, linked from the Surveys page; Limitations names every
  synthetic schedule (PS1, Roman, DECam, ATLAS, BlackGEM) and says `host_noise` adds the host's noise.
- Two new classes (#32, step 3b; docs/models/rare.md), both with ELAsTiCC's ILOT classid (2244):
  - **LRN** (luminous red novae, stellar mergers; gentype 190): new model kind `lrn`, the Matsumoto & Metzger
    (2022) shell model (`elynx.models.lrn`): H/He recombination in expanding ejecta, blackbody spectra.
    Rate 7.8 × 10⁻⁵ per Mpc³ per year for −16 ≤ M_r ≤ −11 (Karambelkar et al. 2023). Option
    `model.emitting_radius_scale` (default 1, the paper's) tunes the blackbody temperature.
  - **ILRT** (intermediate-luminosity red transients; gentype 191): redback `csm_nickel`, a weak explosion into
    dense gas with a little ⁵⁶Ni, tuned to Cai et al. 2021; rate 2 × 10⁻⁵ per Mpc³ per year for M_r ≤ −12.
  - New library option `model.luminosity_function` ({band, slope, range}): weights templates so peak magnitudes
    follow dN/dL ∝ L^slope. `TemplateLibrary.peak_absmag(band)` gives peak magnitudes in any band.

- Three new classes (#32, step 3a; docs/models):
  - **SNIa-03fg** (03fg-like / super-Chandrasekhar SNe Ia): SALT3-NIR with x1 from 0 to 3 and a brighter peak
    (Ashall et al. 2021); rate 0.12% of SNe Ia (ASAS-SN). SALT3 classes accept `x1`/`c: {uniform: [lo, hi]}`.
  - **SNIa-CSM**: new model kind `ia_csm`, a SALT3 SN Ia plus a slow MOSFiT SN IIn interaction template, tuned to
    the ZTF sample of Sharma et al. 2023; rate 29 per Gpc³ per year.
  - **KN-GW**: kilonovae kept by gravitational-wave detection (new class option `gw_detection`, `elynx.gw`), not
    the optical trigger; out to the GW horizon. HEAD gets `TRIGGER_GW` and `SIM_GW_SNR`.
- New follow-up survey `rubin_too` (Rubin target-of-opportunity sequence for GW alerts, Andreoni et al. 2024).
  Follow-up surveys can set filters and exposure time per epoch (`epochs:`).

- New run option `sed_extension` (#32, step 2): spectra continue past each model's red edge as a power law in
  f_nu (index 2, the Rayleigh-Jeans tail, by default) matched to the model's last 100 Angstrom, so infrared
  bands are kept for every class. PHOT gets `SIM_SEDEXT`, the share of the band past the model's edge. Off by
  default (runs without it are unchanged); a compatibility key for `add-survey` and appended runs. On in
  the training run file (TRAIN_04), with no wavelength limit. Far-infrared models: #124.
- SLSN-II classes (#121): SLSN-II-CSM (gentype 141, redback `csm_interaction`) and SLSN-II-Magnetar (142,
  `basic_magnetar_powered`), classid 2247 (new; not an ELAsTiCC class). Priors tuned to the 107 ZTF SLSNe II of
  Pessi et al. 2025; rate from Quimby et al. 2013 (1.04e-7 Mpc^-3 yr^-1 at z = 0), 80% CSM, 20% magnetar.
  The `broad` class map puts 2247 with SLSN-I under `SLSN`; the benchmark map has a separate `SLSN-II` group.
- New template-model option `peak_absmag_max` (SNANA libraries, sncosmo templates, redback): objects brighter
  than this peak M_B are drawn again. The three SNIIn classes now stop at −20 (SLSN-II takes over) and their
  rates are lowered by the share removed (SNIIn-MOSFIT 0.4%, SNIIn-Nugent 6.5%, SNIIn+HostXT_V19 16.6%).
  **Changes the SNIIn draws**: datasets made before this differ for those classes.

- Hosts matched to GHOST (#67): new host-model option `grid: ghost_snia | ghost_snii | ghost_snibc` (with
  `base: uniform`) weights each galaxy by how much more often a galaxy of its rest-frame brightness and colour
  (M_r, g − r, from its host spectrum) hosts that class in GHOST (Gagliano et al. 2021), compared with the
  NASA-Sloan Atlas at z < 0.1; galaxies fainter than M_r = −15.25 are weighted by their light. Grids ship in
  `src/elynx/ghost_grids.json`; rebuilt with `scripts/fetch_ghost.py` and `scripts/build_ghost_grids.py`. New
  modules `elynx.ghost`, `elynx.nsa`; new `elynx.hostsed.svo_filters`. No class file uses the option yet.
- Nearby hosts (#67): `hosts: {nearby: nsa}` (on in the training run file) adds 555,424 NSA galaxies (z < 0.15,
  r < 17.77) to the host library; below z = 0.12 bright galaxies come from the NSA and faint ones from
  COSMOS2020, each counted per unit sky area. Masses and SFRs are put on the COSMOS2020 scale from rest-frame
  colours and M_r. Built by `scripts/build_nsa_hosts.py` (`hosts/nsa_hostlib.parquet`, `hosts/nsa_seds.parquet`).
  Median mass of mass-weighted hosts at z = 0.03–0.06 goes from 10^7.9 to 10^10.7. Off by default.
- Host library above z = 4.6 (#67): 11,505 COSMOS2020 galaxies at z = 4.6–9.8 (i < 27 or y < 27) in
  `hosts/cosmos2020_hostlib_highz.parquet`, used when present (`hosts.highz_library`). Hosts below z ≈ 4.4
  are drawn exactly as before. `scripts/fit_host_seds.py --append` fits only new galaxies. The start-up log
  no longer fails when the G18 photo-z file is missing.
- Host spectra in host noise and host pictures (#116). Host noise (`host_noise: true`) takes each band's host light
  from the host's spectrum through that survey's filter curve when the run makes spectra (`hosts: {sed: true}`, on
  in the training run file); runs without spectra are unchanged, seeded runs identical. Host pictures
  (`elynx_data.host_images`) take each band's brightness from the dataset's `*_HOSTSED.parquet` files, new option
  `band_flux="auto" | "spectrum" | "catalogue"` (default `"auto"`: the spectrum when the dataset has one) in
  `draw`, `draw_surveys` and `HostImageLoader`; new `read_host_spectra` and `spectrum_band_magnitudes`. Biggest
  changes in the UV (Swift UVW2 0.77 mag fainter) and past Ks (JWST F444W 0.44 mag fainter), where the catalogue
  magnitudes had to be held flat. TRAIN_03_dev's host pictures now use its spectra (no files rewritten).
- Host spectra: per-band zero-point corrections (#117), on by default in `scripts/fit_host_seds.py`. Each pass
  keeps only the band-to-band part (a smooth cubic in log wavelength is taken out, since it never settled) and
  anchors the HSC bands at zero; passes repeat until nothing moves by more than 0.002 mag (5 passes). The spectra
  now match the HSC photometry to 0.016 mag (was 0.066) and `HOSTGAL_MAG_r/i` to 0.03 mag. Options
  `--zp-iterations` (0 turns them off), `--zp-tol`, `--zp-smooth-degree`. `A_DATASET.json["host_seds"]` records
  the fit's settings and shifts (`elynx.hostsed.fit_info`). TRAIN_03_dev's host spectra were redone.
- Host spectra (#78): each host galaxy's spectrum, from EAZY's 13 `corr_sfhz_13` templates fitted to its COSMOS2020
  photometry in up to 37 bands (`scripts/fetch_cosmos2020_photometry.py`, `scripts/fit_host_seds.py`; option
  `--bands stored` fits only the 10 stored magnitudes). With `hosts: {sed: true}` (on in the training run file) or
  `elynx add-host-seds` for an existing dataset, every object gets `SIM_HOSTSED_C00`..`C12` and `SIM_HOSTSED_ZTEMPL`
  in HEAD and the DUMP, and `parquet/<stem>_HOSTSED.parquet` with its host's observed spectrum (250 wavelengths,
  1000 Å to 5 µm). `elynx.hostsed.host_sed` rebuilds a spectrum on any wavelength grid. Truth only for now.
- Benchmarks T7 (#86): `elynx bench forecast` cuts light curves 3-30 days after the first detection,
  forecasts the next 30 days (last value, straight line, T6's Gaussian processes, a GRU) and classifies
  from the cut curve (a GRU trained on cut curves, and one trained on whole curves), elynx to ELAsTiCC.
  T6 and T7 now score twice: at the detected points only, and at every point (non-detections included);
  T6's `points` task also hides 20% of each object's non-detections.
- Benchmarks T6 (#85): `elynx bench interpolate` hides 20% of the detected points (or a whole band) and
  predicts them with straight lines, a Gaussian process (as AVOCADO; fit per object, or with a time scale
  learned on one side) and a neural process trained on elynx or ELAsTiCC. Scores check whether the
  predicted errors are right on ELAsTiCC.
- `elynx rebuild DATASET -o NEW` (#108) makes a dataset again from its recipe. Each step reads the configs stored
  with it. It checks code, data and package versions first: code differences warn (`--strict` stops), and changed
  input data stops unless `--allow-data-changes`. A rebuilt dataset matched its original value for value.
- Dataset recipes (#108): every command that changes a dataset adds a step to `A_RECIPE.yaml`. A step holds the
  resolved settings, the code version (and any uncommitted changes), a copy of the `configs/` folder, the package
  versions and checksums of the input data files, so a deleted dataset can be made again. New commands
  `elynx recipe show` and `elynx recipe reconstruct` (for older datasets).
- Benchmarks with networks (#107): `elynx bench regress-nn` (T5 with T4's GRU and transformer, each estimate with
  an honest-or-not width: 68% and 95% coverage, pulls, likelihood) and `elynx bench surveys-nn` (T8 with the GRU,
  shown one survey at a time; classes, broad groups and redshift with widths; Roman and JWST held out by default).
- Benchmarks T4 (#83): `elynx bench sequence` trains a GRU and a small transformer on the light-curve points
  (band given by its wavelength and width from the survey card) and compares them with T3's feature-based
  classifiers on ELAsTiCC.
- `elynx_data` exports accept object IDs written `<model>:<number>` (as in ELAsTiCC) and store the number.
- Benchmarks: LightGBM now runs in its deterministic mode in T3, T5 and T8, so a rerun with the same seed gives the
  same numbers (with many threads it did not; T8's small test sets moved by up to 0.10). T3's and T5's published
  numbers are unchanged at the precision shown.
- Benchmark T8 (issue #87): `elynx bench surveys` trains LightGBM on some surveys (LSST; the other real surveys; the
  randomized surveys; both) and tests on a real survey never seen, using features placed on a fixed wavelength grid
  from the survey cards, so any filter set can be read; classes, broad groups and redshift. `object_features` takes
  any band names.
- Benchmark T5 (issue #84): `elynx bench regress` trains a random forest and LightGBM on elynx features to estimate
  redshift, time of peak, apparent r magnitude at peak and (SNIa-SALT2) x1 and c, and tests them on ELAsTiCC, against
  training on ELAsTiCC and the training mean; bias, NMAD and outlier share, in bins of redshift and S/N, inside the
  redshift range both cover. Feature files now carry the first-detection time and the true values.
- Benchmark T2 (issue #81): `elynx bench domain` trains a random forest to tell elynx from ELAsTiCC objects of each
  shared class (and all together), with 5-fold cross-validated AUC, the top five features by permutation importance,
  the AUC without the top feature and the AUC from light-curve shape features alone.
- LightCurveLynx 0.8.4 (issue #100). Simulated values are unchanged: a seeded run of 5 classes (SNIa-SALT3, TDE,
  SLSN-I-Magnetar, SNIax, KN_B19) on Rubin, ZTF and JWST gives identical values with 0.8.3 and 0.8.4. The faster
  template building LightCurveLynx merged after 0.8.4 (their PR #1112) is not in a release yet; elynx keeps its own
  fast path until it is.
- Benchmark T3 (issue #82): `elynx bench classify` trains a random forest and LightGBM on elynx features
  and tests them on ELAsTiCC, with elynx-only, ELAsTiCC-only (upper bound) and class-frequency baselines,
  for the 21 shared classes and 11 groups, with and without host features, with all points and with the
  first 30 days; balanced accuracy, macro F1, rate-weighted accuracy, "gap closed", recall per class and
  confusion matrices. Features can be cut at N days after the first detection (`windows`); feature files
  carry the host photo-z. scikit-learn and LightGBM added to `environment.yml` and the `bench` extras.
- Benchmark T1 (issue #40): `elynx bench compare` compares elynx and ELAsTiCC distributions per shared
  class and per group (true redshift, peak magnitudes, rise and decline, duration, detections, cadence,
  colours, S/N, host magnitude, separation and mass), ranked by a scale-free distance, with histograms.
  New cadence features `samenight` and `gap_night`; feature files now carry five host columns and are
  recomputed automatically when older.
- Benchmark tools (T0 of the generalization tests, issue #80; plan #79), in `elynx_data.benchmarks`
  (install `elynx_data[bench]`): `elynx bench convert-elasticc` turns ELAsTiCC's training set into elynx's
  Parquet layout (read straight from the tarball, resumable); a class map (21 shared classes, 12 groups,
  10 open-set classes); a run file; light-curve features (LSST, times from the first detection); a report
  writer that records the dataset fingerprints and git commit. `elynx bench features` caches the features
  of both sides. New docs page "Benchmarks".
- BlackGEM survey (issue #36, step 2): `-s blackgem`, a made-up schedule from published numbers (three telescopes at
  La Silla from 2023-04, south of dec +30, a q exposure plus u or i per visit) with BlackGEM's measured
  whole-system filter curves (Groot et al. 2024, Table 5; `scripts/fetch_blackgem_filters.py`), and its survey
  card. LS4 waits for published filter curves.
  Options: `second_bands: []` for q only, and `fast_area` for a faster cadence in an RA/dec box.
- Docs: a **Models** section (issue #89), one page per family of classes and one subsection per class: what the
  model is and where it comes from, every setting and why, options and limits, plus a page of shared choices
  (brightness, dust, time windows, rates, hosts, distances). Each subsection ends with a settings table read from
  the class's YAML file at build time, including the comments next to each setting (local Sphinx extension
  `docs/_ext/class_settings.py`). `tests/test_model_docs.py` fails if a class has no subsection. Host dust is
  now documented as CCM89 (as the code uses; the Milky Way uses F99). New references: Cardelli et al. 1989,
  Li et al. 2011, Hosseinzadeh et al. 2017, Perley et al. 2022. Class files (comments only, no setting changed): the 21
  ELAsTiCC2 class files start with a note that their settings come from the ELAsTiCC2 README unless a comment
  says otherwise; our own approximate choices (redback priors, rough rates, some host dust) are marked "to
  revisit, #92"; the six `+HostXT_V19` files have a blank line so their host-dust note shows as a file note.
- README rewritten (issue #94): what elynx does now (43 classes, ten real surveys, made-up surveys, hosts, outputs,
  training data), install with both folder settings, a quick start that includes PyTorch batches, the datasets
  including TRAIN_03_dev, and links to the online docs. The stale pointer to `data/README.md` is gone. New overview figure at the top (`overview()` in `scripts/make_docs_figures.py`).
- Weak lensing (issue #31): run option `weak_lensing: {map}` draws a magnitude shift per object from SNANA's
  probability map (`PLANCKCOSMO`, Shah et al. 2025, default; `MICECAT`, ELAsTiCC's; or a file), own random
  numbers; new HEAD column `SIM_LENSDMU`; `SIM_DLMU` stays without lensing; strongly lensed classes are left
  alone; `add-survey` rebuilds with it. On (PLANCKCOSMO) in the training run file; off otherwise.
- Host noise (issue #31): run option `host_noise: true` adds Poisson noise from the host's light inside each
  visit's PSF (exponential disk, COSMOS2020 magnitudes at the band's wavelength), for every survey and in
  `add-survey`. New PHOT column `SIM_HOSTGAL_PSFFLUXCAL`. On in the training run file; off otherwise.
- Peculiar velocities (issue #31): run option `peculiar_velocity: {sigma}` [km/s] draws a line-of-sight velocity
  per object (own random numbers); light at z_obs = (1 + z)(1 + v/c) − 1, distance scaled by (1 + z_obs)/(1 + z)
  (Davis et al. 2011). New HEAD column `SIM_VPEC`; `add-survey` uses the same redshift. On (300 km/s, as
  ELAsTiCC) in the training run file; off otherwise, so existing settings give the same results.
- Detection efficiency (issue #38): a survey's `detection` section replaces the hard S/N >= 5 cut with a
  probability against S/N from a SNANA `SEARCHEFF_PIPELINE` file (positive S/N only; own random numbers for the
  draws; noiseless fluxes unchanged, docs/surveys.md explains why some noisy fluxes still change). New PHOT column `SIM_DETECT_PROB`. The training run file (TRAIN_04) uses PLAsTiCC's
  LSST curve, DES for DECam, Pantheon for Pan-STARRS1 and SNANA's step for Roman. New download script
  `scripts/fetch_sndata_root.py` (SNANA's public data folder, Zenodo, CC-BY-4.0); `fetch_plasticc_searcheff.py`.
- TDE hosts favour green-valley galaxies (issue #68): new `host_model` key `ssfr_peak: {center, width}`
  (a Gaussian in log sSFR); the TDE class uses centre −11.0, width 0.5 on top of mass weighting. Only runs with
  `hosts.class_models: true` (the training run file) change; TRAIN_01–03 settings give the same results.
- Post-starburst host option `psb_boost: {factor}`: flags galaxies above 10^9.5 Msun with the UVJ selection of
  Whitaker et al. 2012, from EAZY rest-frame colours (`scripts/fetch_cosmos2020_restframe.py`). Off for TDEs
  (too few such galaxies in COSMOS2020 at low redshift; docs/hosts.md).
- **Docs brought up to date (review, Dec 22).** The roadmap lists only open issues; the per-visit atmosphere
  (#57) is no longer described as planned in the roadmap or the limitations.
- **TRAIN_04 is now called ELYNX_01 (#28).** The dataset for the paper keeps this name through rebuilds during
  development; its splits will be `ELYNX_TRAIN_01`, `ELYNX_VAL_01` and `ELYNX_TEST_01`. Docs, comments and the
  benchmark run file say ELYNX_01; older entries in this changelog and in the plan files still say TRAIN_04.
- **Real/bogus scores (#176).** With an `rb_score` section in the run file, every LSST and ZTF detection gets a
  made-up score from 0 to 1 (`SIM_RB` in PHOT), fitted to ZTF's published error rates (Duev et al. 2019) and Rubin's
  (DMTN-337), lower near the detection limit and on bright hosts. An optional `cut` drops detections below it before
  the trigger. Off by default; on, without a cut, in the ELYNX_FULL_01 run file. Fixed on the way: `bogus: {}` (an empty
  section) now turns false detections on with the defaults, as the docs say; it was read as off.
- **Benchmark T12: host pictures (#138).** `elynx bench host-images` asks whether a picture of the host helps
  classify, beyond its catalogue values: T4's GRU on the light curve, plus the catalogue values, plus a small
  convolutional network on the host's simulated LSST picture, on the same test objects split by host picture.
  T12b trains with simulated DECam pictures and scores the same objects with simulated and with real Legacy
  Surveys stamps. Settings in `host_pictures` of the run file.
- **Per-visit atmosphere for LSST and ZTF (#172).** With `atmosphere_per_visit_real: true` in the run file, each
  LSST and ZTF visit's curve uses the airmass its schedule records, with water vapour drawn per night, calibrated on
  a G star as for made-up surveys (#57). LSST's standard atmosphere (airmass 1.2) is divided out first; ZTF's curves
  have none. Off by default; settings in a `visit_atmosphere` section of `rubin.yaml` and `ztf.yaml`. PHOT gets
  `SIM_AIRMASS`, `SIM_PWV_MM` and `SIM_ATM_DMAG`. On in the ELYNX_FULL_01 run file. The made-up-survey docs had the sign
  of the colour error the wrong way round: at high airmass, hot objects read fainter and cool ones brighter.
- **Per-visit atmosphere for Pan-STARRS1, DECam, ATLAS, SkyMapper and BlackGEM (#172).** `atmosphere_per_visit_real`
  now covers every real ground survey. SkyMapper uses the airmass in its DR4 image table; the made-up schedules of
  ATLAS and BlackGEM get each exposure's airmass from the site and the time (new `airmass` columns); Pan-STARRS1 and
  DECam, whose made-up schedules have no time of night, draw it from the site's latitude and the hour angle, as
  made-up surveys do (#57). The atmosphere in their curves (airmass 1.2; 1.0 for BlackGEM; assumed for ATLAS and
  SkyMapper) is divided out first. On in the ELYNX_FULL_01 run file, as for LSST and ZTF.
- **ELYNX_01 is now called ELYNX_FULL_01 (#28).** The full dataset for the paper; its splits will be stored as
  files that select rows and columns from it (#187), named `ELYNX_FULL_01_TRAIN`, `_VAL` and `_TEST` (plus
  `_<suffix>`), since `ELYNX_TRAIN_01` is already a development dataset. Docs, comments and the benchmark run file
  say ELYNX_FULL_01.

### Added (more models, #32)
- Classes SNII-s11 and SNIbc-s11: the eight Sako et al. (2011) SDSS templates (sncosmo `s11-*`), one drawn per
  object; brightness and rates as the Nugent classes.
- Class SNIa-SNEMO and model kind `snemo`: SNEMO7, each object with the published shape coefficients of one of the
  171 SNfactory supernovae (`scripts/fetch_snemo_coeffs.py`, 68 kB). Outside SNEMO's 3305-8586 A, SALT3-NIR is
  joined on, scaled to meet SNEMO at each edge (`model.extend: none` keeps it optical-only). SUGAR waits for a
  manual download (issue #77).

### Changed
- New surveys (issue #36, step 1): **ATLAS** (made-up schedule from published numbers, real SVO filter curves) and
  **SkyMapper** (the real DR4 exposures, downloaded once with `scripts/fetch_skymapper_visits.py`). Both have survey
  cards and are in the TRAIN_04 run file; neither is a trigger. ATLAS keeps every exposure; the option
  `nightly_stack: true` combines each night's exposures of a field into one point. Survey cards now note curves
  that are normalized to a peak of 1 (SkyMapper). Both were added to **ELYNX_TRAIN_03_dev** (17.8 million rows,
  rebuilt check objects exact).
- Docs: the datasets page gives the size per object (about 0.3 MB for the real surveys, 0.9 MB with made-up
  surveys and host images, 0.5 MB in Parquet only) for planning bigger runs.
- Data folder on another disk: `elynx paths` also lists the library cache folders and warns when one points outside
  `ELYNX_DATA_DIR/cache` (for example after moving the data folder); `scripts/fetch_ztf_obslog.py` and
  `scripts/fetch_cosmos2020_hosts.py` save into `ELYNX_DATA_DIR` instead of the project's `data/`. The install page
  explains how to move the data folder to a big disk.

- SELDON training configs (issue #42): `scripts/make_seldon_config.py` writes a SELDON config from
  `ModularSELDON.yaml` for our data: our 40 models in SELDON's `class_mapping` (14 SELDON classes for TRAIN_03,
  with new `GRB` and `FBOT`), a filter curve per survey and band from the survey cards (`BandIndexMap(mode="files")`,
  so made-up surveys work), and two presets, `jepa` (4 views) and `autoencoder` (1 view). Both trained with
  SELDON's own `train.py` and loader on TRAIN_03_dev within 4 GB of GPU memory. `to_seldon_parquet.py` band maps
  now also hold lower-case names, as SELDON `575c4d6` looks them up. `SeldonDataModule` makes SELDON `575c4d6`
  batches: `redshift_error`, and SELDON's views with `num_views` (a global view `_g0` and local views `_v0`, ...).
  Checked against SELDON `575c4d6`.

- `elynx export-dozynki DIR OUT`: writes some simulated objects (LSST and ZTF points, LSST cutouts made from the
  simulated host images, the true class as classifier scores, the true host) to a database the
  [dozynki](https://github.com/jkarcheski/dozynki) vetting tool opens without asking any broker (#60).
- `elynx subset SRC OUT --per-class N`: a smaller dataset of the same objects, with all their rows and host images,
  Parquet only; no value changes (only the PHOT row pointers are renumbered). Used to make **ELYNX_TRAIN_03_dev**
  (28,554 objects, 17 GB), after which babybunny's copy of TRAIN_03 was deleted (the main machine's copy is kept).
- Faster model building (issue #41): SED template models (SIMSED and NON1A libraries, redback grids) are now built
  straight from their grid instead of through LightCurveLynx's `SEDTemplate.from_components`, whose unpacking loop took
  6-15 minutes for the largest libraries. SNIax's templates now build in 3 s instead of 344 s, KN_K17's in 9 s; a
  20-object run of KN_K17 takes 3.1 instead of 16.5 minutes. Two more savings in every run: the visit tables'
  `filter` and `field_group` columns are stored as plain NumPy object columns (with pandas 3 they were Arrow-backed,
  and LightCurveLynx converted the whole column for each object), and the dust curves (Milky Way F99, host CCM89) are
  cached per wavelength grid instead of rebuilding an astropy model call each time. A 40-object SNII-Templates run
  now takes 0.5 instead of 1.7 minutes, TDE 0.2 instead of 1.3. Simulated values and Parquet schemas are identical.
  GPU/JAX evaluation was not added: evaluating the SEDs is now under 10% of the run time.

- Host galaxies by class (issues #61 and #29): with `hosts.class_models: true`, each class's new `host_model`
  section chooses hosts and places the transient as in SCOTCH (Lokken et al. 2023): powers of stellar mass,
  cuts and fades in specific star formation, a metallicity term (Mannucci et al. 2010, 2011), SCOTCH's formula
  for SLSNe, and the SN Ia stretch-mass link. Core-collapse weights keep star formation as their base, and TDEs
  keep stellar-mass weighting (SCOTCH's versions give too-small hosts on COSMOS2020; see the docs). Offsets
  are drawn with Hubble galaxy sizes (a fit from ground-based sizes); TDEs stay in the inner 30% of the light, kilonovae out of the inner 20%; objects beyond 4
  host radii are reported without a host. SALT SNe Ia get a 0.06 mag host mass step, and three classes'
  host dust grows with host mass (Garn & Best 2010). New columns: `SIM_HOSTLESS`, `SIM_HOST_TRUE_OBJID`,
  `SIM_HOST_LOGMASS`, `SIM_HOST_LOGSSFR`, `SIM_HOST_LOGOH`, `SIM_HOST_RE_PLACE`. Off by default, so existing run
  files give identical results; on in `configs/runs/training.yaml` (TRAIN_04). See `docs/hosts.md`;
  `scripts/check_host_models.py` compares the hosts of two datasets. Follow-ups: GHOST matching (#67),
  green-valley TDE hosts (#68).

- Atmosphere for made-up ground surveys (issue #55): a survey file's `atmosphere: {airmass, pwv_mm}` multiplies its
  curves by the atmosphere's transmission (Rubin standard atmosphere in the optical, Gemini ATRAN for Cerro Pachón in
  the near infrared; `python scripts/fetch_atmosphere.py` downloads them), fixed per survey. Curves that already
  include an atmosphere (LSST, SVO filters measured on the sky) are not multiplied again. Recipes give every ground survey
  an atmosphere by default (airmass 1.0-1.6, water 2.3-10 mm; or your own ranges); the `default` and `set_b` recipes
  and the recipe copies saved with sets A and B say `atmosphere: none`, so sets A and B are unchanged.
  Survey cards now say whether their curves include the atmosphere (`curves.includes_atmosphere`; LSST, PS1 and DECam
  do, ZTF doesn't) and have a plain-language `notes` section; `SurveyCard.includes_atmosphere` and `.notes` read them.
  The built-in cards and the set A and B cards were rewritten with these fields; their values and curves are
  unchanged.

- Docs (issue #58): the front page is now an Introduction: what elynx is for, a "Getting Started" table of the
  user guide, an "About" section with example figures (a light curve in four surveys, joint LSST + ZTF and
  Roman + JWST photometry, the classes, real and made-up filter curves, host images) and a short "Limitations" section. New "Contributing" page and a short
  `CONTRIBUTING.md`, with how to report bugs, limitations and ideas, and the rules every change follows.
  `scripts/make_docs_figures.py` remakes the figures from ELYNX_TRAIN_03. The project now has an MIT license
  (`LICENSE`), and GitHub issue forms for bugs, limitations and feature requests.
- Swift UVOT (issue #22): new follow-up survey `swift` (UVW2, UVM2, UVW1, U, B, V). Objects are chosen by brightness
  (default: noiseless LSST *g* or *r* brighter than 18.5 mag), redshift, a random fraction, or every object; visits follow the Swift
  supernova programmes after the LSST trigger, or (`schedule: full`) cover the object's whole time window. Depths from
  UVOT zero points and sky backgrounds; exposure split as UVOT mode 0x223f or equal. Survey card `SWIFT`; in the
  TRAIN_04 run file (`configs/runs/training.yaml`), not in TRAIN_01-03. JWST follow-up is unchanged.
- Docs (issue #47): GitHub Pages shows the built documentation. A GitHub Actions workflow
  (`.github/workflows/docs.yml`) builds the docs on every pull request and publishes them on every push to `master`;
  docs tools listed in `docs/requirements.txt`.
- Docs: the planned features page links each feature to its GitHub issue (#22, #25-#43).
- Made-up surveys (issue #26): `elynx_data.checks.card_coverage` lists the survey-card features of test surveys
  that lie outside the training surveys' range, and `cross_survey` warns about them. New filter shape `tilted`
  (lopsided top-hat) and `normalize` for `real` filters; recipes can draw `tilted` and `real` bands (a pool of real
  filters, moved and stretched). New recipe `configs/madeup/set_b.yaml`. Set A is drawn exactly as before.
  Fix: `elynx add-survey --class X` marked the surveys as added to the whole dataset, so later calls for other
  classes were refused; the run now stays open until every class has the surveys.
  New band feature `skew_robust` (lopsidedness from the 10/50/90% light wavelengths; LSST u: −0.16, where `skew`
  gives 10.8 because of a faint red tail).
  Set B added to ELYNX_TRAIN_03 (365 M rows, about 48 GB). With sets A and B, the tiny test model scores 0.61 on
  unseen made-up surveys (set A alone: 0.31) and 0.23 on the real surveys (0.21); details on the roadmap page.
- Type checking (issue #43): `mypy` now checks the command-line module, `elynx add-survey`, plotting, rates
  and the survey builders too, and requires type hints on every function in them. Rates, plotting and the
  survey builders are on the API page. No results or command help text changed.
- Sharing datasets (issue #39): `elynx checksums` writes `SHA256SUMS` and `A_FILES.json` for a dataset and
  checks copies with `--verify`; `elynx export-hats` writes `objects` and `sources` HATS catalogs for LSDB
  (optional extra `[hats]`: `lsdb`, `hats-import`); `elynx package-zenodo` builds the files for a Zenodo
  record (archives, Parquet only unless `--fits`, README, `.zenodo.json` with CC-BY-4.0, checksums) without
  uploading. New docs page "Sharing datasets and large-scale use".
- Docs (issue #49): new References page listing the papers, data sets and software that the docs and the code use,
  each with where it is used, and a "How to cite" section. Short citations in the docs link to it. Corrected
  "Dhawan et al. 2019" to 2020 (ApJ 888, 67).

- Host-galaxy images (issue #20): new command `elynx add-host-images` adds a picture of each object's host galaxy
  to a dataset (`HOSTIMG/`), with no stored value changed. Pictures are real HST images from the GalSim COSMOS
  sample: the host itself when it is in the sample, otherwise an HST look-alike (closest in magnitude, size and
  redshift); smooth bulge+disk models are an option. Each picture is turned so the stored offset lands on the most
  light. New module `elynx_data.host_images`: `HostImages.draw` makes reference images for any survey card (blur,
  pixels, brightness per band, sky noise at card depth + 1.25 mag) on the CPU or GPU, `HostImageLoader` adds them to
  batches (with turns and flips), and `Split.make(method="host", host_images=...)` keeps each picture in one part.
  Added to TRAIN_03 (3.9 GB). New in the environment: `galsim`. New input: the GalSim COSMOS 25.2 sample (6 GB). New
  docs page "Host-galaxy images"; `limitations.md` now says that TRAIN_01-03 offsets use ground-based galaxy sizes.
- Real survey images of hosts (PR #21): new command `elynx add-real-host-images -s {legacysurveys,panstarrs1,sdss,ztf}`
  cuts a 64x64 stamp of each host from that survey's own images (`HOSTIMG/real_<survey>.*`: stamps in nJy, bad-pixel
  mask, noise, PSF size, host position and a per-tile calibration check against COSMOS2020). New script
  `scripts/fetch_host_image_sources.py` downloads the tiles covering COSMOS, one file at a time. New folder setting
  `ELYNX_HOST_IMAGE_SOURCES`. `HostImages.draw_real` and `HostImageLoader(real=[...])` in `elynx_data`. Added to
  TRAIN_03 for all four surveys (8.3 GB). Real JWST (COSMOS-Web) stamps are planned as a follow-up (issue #25).

- Niceness (issue #48): data-making commands (`generate`, `yields`, `add-survey`, `add-host-images`,
  `add-real-host-images`) run at niceness 10 by default (lower CPU priority; worker processes inherit it). Set it with
  `--niceness N` or the `niceness` setting (0-19). No simulated values change.

- Docs: `limitations.md` now says that every class has the same spread of host offsets, that no object is
  hostless, and that SLSN/LGRB/FBOT hosts aren't dwarfs; the roadmap lists host-galaxy images (issue #20, plan
  under discussion).

- LightCurveLynx 0.8.3 (issue #23). Simulated values are unchanged: a seeded run of 6 classes on all 7
  surveys gives identical values with 0.8.1 and 0.8.3. New optional survey setting `noise_model: uncle_val`
  (Rubin only by default): errors corrected by LightCurveLynx's uncle-val model, trained on real Rubin Data
  Preview 2 measurements (about the same for faint sources, up to 2.7 times larger for bright ones). With
  `store_uncorrected: true` the simple error is kept as the new optional PHOT column `SIM_FLUXCALERR_UNCORR`.
  New in the environment: `onnxruntime` (CPU build). `tests/test_uncle_val.py`.

- Tutorials (issue #18): five Jupyter notebooks in `docs/tutorials`, shown in the docs under "Tutorials", with
  diagrams and plots: a first dataset; how observations and their noise are made; training data with `elynx_data`;
  hiding points, augmentations and views; made-up surveys. `tests/test_tutorials.py` (slow) runs them. New in the
  environment: `myst-nb`, `ipykernel`, `sphinxcontrib-mermaid`. Importing `elynx.plotting` no longer switches
  matplotlib to the `Agg` backend (it turned off plots in notebooks); `elynx plot` is unchanged.

- Installing without a GPU (issue #14): the environment was checked on Linux without and with a GPU and on Macs (Apple
  silicon and Intel), and the tests pass with the CPU build of PyTorch. New docs section "Computers with and without a
  GPU". `elynx_data`: `in_memory="cuda"` without a GPU now says to use `in_memory=True`, instead of PyTorch's error.

- Install: `environment.yml` now solves on macOS (Apple silicon): it asks for `pytorch` instead of the CUDA-only
  build, which conda-forge still picks when a GPU is present. Roman: the effective-area table is downloaded from the
  new path in roman-technical-information (the one LightCurveLynx 0.8.x uses now returns 404). Tests that need the
  downloaded Rubin or ZTF schedules (`test_cards.py`, the Rubin case of `test_negative_flux.py`) are marked `slow`.

- Docs: known bugs and planned features updated for the SELDON tools; why real surveys score lower than made-up ones
  (filter shape, infrared, shallow surveys) on the planned-features page, the made-up surveys page and the
  limitations page.

- SELDON compatibility (issue #10): `scripts/to_seldon_parquet.py` converts datasets into a Parquet file that SELDON's
  `FlexibleLightCurveDataLoader` reads unchanged, and `elynx_data.seldon.SeldonDataModule` is a drop-in data module
  whose batches have SELDON's format but come from `elynx_data` exports, loaders and augmentations.

- Data: the 40 made-up surveys of set A were added to TRAIN_03 (466 million observations; 55 -> 118 GB). See the
  datasets page. `elynx_data`: `Catalog.open` no longer warns about a fragmented frame on datasets with many
  surveys.

- Fixed: adding made-up surveys to SNIa-BayeSN stopped with "Input x outside of range defined for F99". A very
  wide made-up band (MUA015 `b4`, 1228-24181 A) reaches below 1000 A in the rest frame at z > 0.23, where the host
  dust law is not defined; beyond 25000 A the BayeSN template also diverges. BayeSN's flux is now 0 outside
  1000-25000 A (rest frame). Values inside that range are unchanged: 400 existing TRAIN_03 BayeSN objects (11,724
  noiseless-curve rows) rebuild exactly.

- Made-up surveys in `elynx_data` (plan G, second part):
  - Cards stored in datasets (`A_CARDS/`) are found (`Catalog.cards()`), copied into exports (`cards/`) and read
    by the loaders; different cards for the same label are refused.
  - `balance.survey_sets` now returns a yes/no table (object x survey) instead of bit masks, so any number of
    surveys works (bit masks stopped at 63).
  - `Balance(survey_groups=...)` balances by groups of surveys (e.g. real vs made-up).
  - New `split_surveys`, `cross_survey` and `recipes.cross_survey`: train on some surveys, test on unseen ones.
  - Made-up surveys keep 20 copies of their schedule by default (was 100): 40 surveys with 100 copies ran out of
    memory.
  - `add-survey` counts each object once in its summary ("objects with data") when several surveys are added.
  - Set A of made-up surveys (`configs/surveys/madeup/A`, 40 surveys, `--n 40 --seed 1`), used for ELYNX_TRAIN_03.

- Made-up surveys (plan G, first part):
  - New survey builder `custom`: invented filters (top-hat, Gaussian, from a file, or a real filter shifted and
    stretched), a schedule (tiers, seasons, cadence, weather, coverage) or a visit table, and a telescope (aperture,
    pixels, PSF, sky, read noise, exposures). Depth is given, or worked out from the telescope; with LSST's values it
    gives LSST's published depths to within 0.07 mag.
  - New command `elynx make-surveys`: draws random surveys from a recipe (`configs/madeup/default.yaml`), redraws
    impossible ones, writes their cards and prints a rough size estimate.
  - Made-up surveys never trigger unless asked, and write no TRUEGRID rows by default.
  - Datasets that use them store each survey's file (`A_SURVEYS/`) and card (`A_CARDS/`).
  - Survey names can be paths to YAML files, or files in subfolders of `configs/surveys`.
  - Examples: `configs/surveys/madeup/examples/`. New docs page: "Made-up surveys".
  - No change to the built-in surveys' results. Made-up copies of DECam and ZTF give exactly their noise.
  - Found: ZTF's `delta_wave: 10` setting has no effect (curves are sampled at 5 Angstrom); listed in known bugs,
    not changed.

- `elynx_data` phase 5:
  - New targets: the noiseless light curve (`noiseless`, from the TRUEGRID files, on a grid of times from the anchor)
    and host-galaxy properties (`host`).
  - Interpolation and forecasting: `Interpolate` and `Forecast` hide points and return them as `query_*`.
  - Early-time data: `Truncate`.
  - Augmentations: `PointDropout`, `TimeShift`, `TimeCrop`, `AddNoise` and `FluxScale`. Each says which targets it
    makes untrue.
  - Exports can hold per-object rows of a fixed width, used for the noiseless curves, in both file formats.
  - Exports with no object inputs can now be written as Parquet.

- `elynx_data` phase 6:
  - Views for self-supervised training (`elynx_data.views`: `View`, `GlobalLocalViews`, `survey_split`;
    `make_loader(views=...)`, `multi_view_loader`).
  - JEPA masks by time, band or survey (`MaskBlocks`).
  - More augmentations: `Gaps`, `CropDays`, `KeepPoints`, `KeepBands`, `KeepSurveys`, and `Redshift` (approximate).
  - Ready-made loaders by use case (`elynx_data.recipes`), and `to_device` for batches with views.

- Code style (no simulated values change; a seeded run gives the same values in every table):
  - All code is formatted to PEP 8 with `ruff format`, lines up to 99 characters, and passes `ruff check`.
  - Every function, class and method on the API page has a numpy-style docstring (Parameters, Returns, Raises) and
    type hints, checked with `mypy`. The API page shows the new sections.
  - Two command help lines were shortened (`add-survey`, `survey-cards`); the other help text is unchanged.
  - Corrected: `elynx_data` targets return NumPy arrays (the loader turns them into tensors), not tensors as the
    docs said.
  - `TemplateLibrary.raw_flux_scale` is now a declared field. `Prepare.true_curve_times` raises `ValueError`
    instead of `TypeError` when no span is set.
  - New `tests/test_code_style.py`; new "Code style" section in the installation page.
- Model settings checked against the literature (issue #92, step 1). **Host dust of SN Ia classes:**
  SNIa-BayeSN keeps $\tau_A$ = 0.252, now labelled correctly as the W22 population (M20's own is 0.329). The
  template SN Ia variants (Hsiao, 91T-Nugent, SNEMO) use BayeSN M20's population, $\tau$ = 0.329 and $R_V$ = 2.9,
  instead of 0.25 and 2. New option: `host_dust.rv: {mean, sigma}` draws one $R_V$ per object (stored as
  `SIM_host_rv`), for example the Thorp & Mandel (2022) SN Ia population. **SNIa-Lensed:** inputs set so that the objects kept by the trigger have
  the published LSST values: 30% quads (Oguri & Marshall 2010), median magnification 6 and median longest delay
  25 days (Goldstein et al. 2019); new `scripts/calibrate_lensing.py` finds the inputs again. Finished datasets are unchanged.
- Rates checked against the literature (issue #92, step 2). New rate model `pisn_plk12` (SNANA's fit to the Pan,
  Loeb & Kasen 2012 curve), now used by PISN instead of the Madau & Dickinson shape. New rate option
  `lensing: {model: sis}`: the chance of being multiply imaged by a galaxy, 1.5e-4 at z = 1 and 5.6e-4 at z = 2
  (Turner, Ostriker & Gott 1984; Choi, Park & Vogeley 2007), now used by SNIa-Lensed instead of a flat 5e-4; its
  magnification input is 5.1 (was 5.2) so the kept objects keep the published medians. Sourced shares of the
  core-collapse rate: SNIb-CSMShock 0.54% (Das et al. 2024; was 0.5%), SNIIb-ShockCooling 4.4% (Ayala et al. 2025;
  was 5%), FBOT-Magnetar 5.5% (Drout et al. 2014; was 1%). SNIb-CSMShock and SNIIb-ShockCooling now take their
  share out of their parent's rate (rate groups `SNIb` and `SNIIb` with SNIb+HostXT_V19 and SNIIb+HostXT_V19), so
  together they keep the ELAsTiCC2 Ib and IIb rates.
- Redback class settings checked against the literature (issue #92, step 3). **SLSN-I-Magnetar:** spin period,
  magnetic field and ejecta mass are lognormals with the medians and 1-sigma ranges of Nicholl et al. (2017) (2.4 ms,
  0.8e14 G, 4.8 solar masses; were uniform or log-uniform ranges). **SNIcn-CSM:** ejecta mass up to 3 solar masses
  (was 8; Pellegrino et al. 2022). **SNIb-CSMShock:** a wider ejecta-mass prior (Das et al. 2024). **FBOT-Magnetar:**
  peak range down to -15.75 (was -16.5; Pursiainen et al. 2018). **GRB-Afterglow:** $\epsilon_B$ is log-normal around
  10^-4.5 (Santana et al. 2014; was log-uniform 10^-4 to 10^-1.5). **Host dust:** SNIbn-CSM and SNIcn-CSM use WV07
  like the other core-collapse classes (was an exponential with tau = 0.2). Every remaining prior is labelled "our
  choice" in its class file. Finished datasets are unchanged; new runs make new templates for these classes.

## 0.4.0 (2026-12-05)

- New separate package `elynx_data` (`packages/elynx_data`, version 0.1.0). It turns finished datasets into training
  data, and it does not import `elynx`.
  - Phase 1: `Catalog` (objects of one or more datasets, keyed by dataset and SNID); `ClassMap` (broad, per-model,
    thermonuclear vs. core-collapse, or your own); `Split` (by template, object, model or host galaxy; the same seed
    gives the same split).
  - Phase 2: `Prepare` (which inputs the model sees, time window, anchor, shortening, cleaning, targets; columns that
    give away the answer are refused); `export` (safetensors files plus a manifest); `ExportReader`; `shortcut_check`
    (can the class be guessed from length or time span?).
  - Survey cards: facts about each of the 7 surveys (filter curves, depth, PSF width, pixel size, telescope size), shipped
    with the package. They give per-band features for a model, and new point columns in the same units for every
    survey (`psf_fwhm`, `sky_noise`, `njy_per_e`). For datasets made before 0.3.0, `exptime` falls back to the card's
    value.
  - Phase 3: PyTorch loaders (`make_loader`): padded or packed batches built many objects at a time from memory-mapped
    files, in memory or on the GPU. The same seed gives the same batches with any number of workers. Several GPUs each
    get an equal share, and training can stop and resume part way through an epoch. Also new: batches grouped by
    length (`max_points`, `bucket`); balancing by class, model, redshift, length, survey and dataset (`Balance`,
    `class_weights`); survey and band dropout; class and redshift targets, and your own; leave-one-survey-out loaders
    (`leave_out`); band tables and rest-frame filter curves for models (`elynx_data.encodings`); a speed tool
    (`elynx_data.bench`). A tiny test-only model learns through the loaders. On TRAIN_03 it also shows that times and
    bands alone give away much of the class (see the limitations page).
  - Phase 4: Parquet export (`export(..., file_format="parquet")`): one row per object, points as lists, readable by
    pandas, polars and others; half the size of safetensors and as fast once opened. Loading on several GPUs tested
    with several processes, including a model trained with `DistributedDataParallel`. New docs page "Training data
    for PyTorch", and the package is in the API reference.
  - `elynx_data` 0.1.0 is its first release. It is released together with elynx 0.4.0.
- No simulated values change in 0.4.0.
- New command `elynx survey-cards`: writes the survey cards from the surveys as simulated.
- New setting `ELYNX_OUTPUT_DIR`: the folder where your datasets are kept (default: `output/`). `elynx_data` can open a
  dataset in it by name, and its slow tests look there. New command `elynx paths` shows the folders in use.
- Docs and run files no longer contain paths from the author's computer.
- Internal: the code for the PHOT columns `PSF_SIG1`, `SKY_SIG`, `ZEROPT` and `EXPTIME` moved into one function
  (`simulate.obs_noise_columns`), so the cards use the same formulas. A seeded run gives identical files before and after.

## 0.3.0 (2026-12-04)

- New PHOT column `EXPTIME`: the exposure time of each observation in seconds, taken from the survey's schedule
  (LSST and ZTF: real per-visit values; other surveys: the per-band values in their configs).
- Only datasets made with 0.3.0 or later get it (`phot_columns` in `A_DATASET.json`). Older datasets stay as they were,
  also after `--append`, `--resume` or `add-survey`, so every file in a dataset has the same columns.
- No simulated values change.

## 0.2.1 (2026-12-03)

- Fixed: parallel runs are now repeatable. Batches are kept in the order they were started, not the order they
  finished, so results no longer depend on `--jobs` or timing. Small pilot runs no longer simulate extra batches.

- Training-data settings, all off by default: tempered class sizes, `mixture` redshifts, `window.baseline_days` /
  `random_offset_days`, spec-z errors, `hosts.safe_columns`, `truth.template_key`; preset `configs/runs/training.yaml`.
- Fixed: expected yields with a non-rate redshift distribution now use rate weights.
- `elynx yields` now follows the configured class-size mode.
- Docs: planned-features page.
- Known bug added: parallel runs are not exactly repeatable (fixed in this release).

## 0.2.0 (2026-12-03)

- **Changes simulated values:** new setting `negative_flux` (default `zero`): negative model fluxes become 0.
  `keep` gives the old behaviour; the TRAIN_01-03 run files use it, so those datasets can still be rebuilt exactly.
- `--append`, `--resume` and `add-survey` refuse to mix the two settings in one dataset (`--force-append` / `--force` override,
  except for `--resume`; `add-survey` always rebuilds with the dataset's own setting).
- NaN rows removed from TRAIN_01 (489) and TRAIN_02 (300), with a backup.
- `scripts/drop_nan_rows.py` backs up the files it replaces.
- Known-bugs page: cause and size of the negative model fluxes.

## 0.1.0 (2026-12-03)

First versioned release. It covers everything made so far.

### Features
- Simulation of transient light curves with LightCurveLynx, in an ELAsTiCC2-like format (FITS and Parquet).
- Surveys: Rubin, ZTF, Pan-STARRS1, Roman, Euclid, DECam, and JWST follow-up after an LSST trigger.
- 40 transient classes: 21 ELAsTiCC2 models, 11 model variants and 8 redback classes (SNIbn, SNIcn, SNIb with
  CSM shock, SNIIb with shock cooling, magnetar SLSN-I, FBOT, LFBOT, GRB afterglow).
- Redshifts and class sizes from volumetric rates, or uniform / fixed.
- `class_sizes.rate_factors`: rescale a class's expected yield without changing its class config.
- Noiseless flux at every observation and on a half-day grid.
- Run modes `--overwrite`, `--append`, `--resume`, with provenance in every data file.
- `elynx add-survey`: observe an existing dataset's objects with another survey.
- `elynx --version`, this changelog and a known-bugs page.

### Fixed
- NaN fluxes when a model flux is negative (`8164e1d`). `scripts/drop_nan_rows.py` removes such rows.
- SNIbn and LFBOT rates were too high; the two SLSN-I models now share one rate in TRAIN_03 (`608a269`).
- KN_B19 temperature overwrote the HEAD column `SIM_T0` (`7712728`).
- `add-survey` wrote duplicate README entries after a resume (`8098e6c`).
- BayeSN fluxes diverged outside the model's phase range (`c578d89`).

### Datasets made with this version
- ELYNX_TRAIN_01: 21 classes, 210,000 objects.
- ELYNX_TRAIN_02: 32 classes, 199,992 objects (DECam added later).
- ELYNX_TRAIN_03: 40 classes, 200,002 objects (270 NaN rows removed).

See the known-bugs page (`docs/known_bugs.md`) for what is still wrong.
