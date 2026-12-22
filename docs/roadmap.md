# Planned features

Nothing on this page exists yet unless it says so. Order and details may change. Finished work is in the {doc}`changelog`;
open bugs are in {doc}`known_bugs`.

| Feature | Status |
|---|---|
| [Training-data settings](#training-data-settings) | built, trial done |
| [Generator fixes](#generator-fixes) | done (0.2.1, 0.3.0) |
| [Data module for PyTorch](#data-module) | all 6 phases built (phases 1-4 released in 0.4.0) |
| [Survey cards](#survey-cards) | built, with leave-one-survey-out loaders |
| [Views and augmentations (JEPA)](#views-and-augmentations) | built (phase 6, not yet released) |
| [Made-up surveys](#made-up-surveys) | in progress: code built, set A added to TRAIN_03, real-survey gap explained; next: choose a fix |
| [SELDON compatibility](#seldon) | built (not yet released) |
| [Docstrings, type hints and code style](#code-style) | done (not yet released) |
| [Other ideas](#other-ideas) | not scheduled |

Each planned feature has a GitHub issue, where the work is discussed:

| Issue | Feature |
|---|---|
| [#22](https://github.com/Rodot-/elynx/issues/22) | Swift photometry as a survey |
| [#25](https://github.com/Rodot-/elynx/issues/25) | Real JWST (COSMOS-Web) host-galaxy stamps |
| [#26](https://github.com/Rodot-/elynx/issues/26) | Made-up surveys: close the gap on real surveys |
| [#27](https://github.com/Rodot-/elynx/issues/27) | Made-up surveys: a different random survey for each object |
| [#28](https://github.com/Rodot-/elynx/issues/28) | Full balanced training dataset (TRAIN_04) |
| [#30](https://github.com/Rodot-/elynx/issues/30) | Host-galaxy images: colour gradients and a stamp per observation (in review: PR #133) |
| [#31](https://github.com/Rodot-/elynx/issues/31) | Host light in the photometry and other host effects |
| [#32](https://github.com/Rodot-/elynx/issues/32) | More transient models and classes |
| [#33](https://github.com/Rodot-/elynx/issues/33) | Non-transient classes: AGN, variable stars, flares, microlensing |
| [#34](https://github.com/Rodot-/elynx/issues/34) | Survey-wide test-set mode |
| [#35](https://github.com/Rodot-/elynx/issues/35) | ELAsTiCC-style alerts and DIA tables (done: PR #132, `elynx alerts`) |
| [#36](https://github.com/Rodot-/elynx/issues/36) | More surveys: ATLAS, Argus, SkyMapper, LS4, BlackGEM, ULTRASAT/UVEX |
| [#37](https://github.com/Rodot-/elynx/issues/37) | Spectra and a realistic spec-z selection (spec-z selection done: PR #134; spectra in review: PR #136) |
| [#38](https://github.com/Rodot-/elynx/issues/38) | Detection efficiency curves (in review: PR #75); bogus detections: [#90](https://github.com/Rodot-/elynx/issues/90) |
| [#39](https://github.com/Rodot-/elynx/issues/39) | HATS/LSDB export and Zenodo packaging (in review: PR #53) |
| [#40](https://github.com/Rodot-/elynx/issues/40) | Automated comparison with ELAsTiCC (test T1 of the generalization test suite, [#79](https://github.com/Rodot-/elynx/issues/79)) |
| [#41](https://github.com/Rodot-/elynx/issues/41) | Faster model building: cached interpolators and GPU evaluation |
| [#42](https://github.com/Rodot-/elynx/issues/42) | SELDON compatibility: later steps |
| [#43](https://github.com/Rodot-/elynx/issues/43) | Type checking for the remaining modules |

(training-data-settings)=
## Training-data settings

`configs/runs/training.yaml` makes balanced data that gives away fewer clues about the class or redshift: more even class sizes,
mixed redshifts, one time span for every class, realistic spec-z errors, and LSST or ZTF triggers. All of it is off in the default settings. A trial with
100 objects per class (`output/DEV_TRAINING`, 2026-12-03) showed:

* Guessing the class from the number of points and the time span alone: 14% right for TRAIN_03, 3% for the trial
  (2.5% is pure chance with 40 classes). Using the number of points per survey: 15% vs. 7%.
* Reported redshift exactly equal to the true one: 30% of TRAIN_03 objects, 0.2% in the trial.
* Objects with at least 2 ZTF detections: 2% in TRAIN_03, 18% in the trial.
* Size per object about the same (270 vs. 295 kB). A 200,000-object dataset would be about 55 GB.

A full TRAIN_04 is up to the user ([#28](https://github.com/Rodot-/elynx/issues/28)).

(generator-fixes)=
## Generator fixes

* **Repeatable parallel runs (done, 0.2.1):** the same seed gives the same objects with any number of workers, and after `--resume`.
* **Exposure time (done, 0.3.0):** an `EXPTIME` column for every observation in new datasets.

(data-module)=
## Data module for PyTorch (`elynx_data`)

A separate package that turns finished datasets into training data. It only reads datasets, and includes no training loop or models.
Its code is in `packages/elynx_data`.

**Built:** catalog, class maps, splits, chosen inputs, time windows, export to safetensors, reading exports back, a check
for class "shortcuts", and survey cards. Exporting all of TRAIN_03 (200,000 objects, 40 million points) takes about
3 minutes, uses 4 GB of memory and gives 582 MB of files.

**Also built (phase 3):** PyTorch DataLoaders (one or several GPUs; seeded; resumable; memory-mapped, in memory or on
the GPU), batches grouped by length, balancing, survey dropout, class and redshift targets, and leave-one-survey-out
loaders. On this machine the loaders deliver 20,000-250,000 objects per second.

**Also built (phase 4, released in 0.4.0):** Parquet export, loading on several GPUs (tested with several processes), and
a docs page ({doc}`training_data`).

**Also built (phase 5, not yet released):** noiseless-curve and host targets, filling in and forecasting hidden points,
early-time data, and augmentations.

**Also built (phase 6, not yet released):** views and JEPA masks for self-supervised training, more augmentations,
and ready-made loaders by use case. All planned phases of the data module are now built.

* **Catalog:** open one or more datasets and filter objects.
* **Class maps:** 12 broad classes by default, all 40, or the user's own (for example thermonuclear vs. core-collapse).
* **Splits:** training, validation and test. Objects from one template stay together where a class has enough templates (default 20).
* **Chosen inputs:** the user lists every input. Nothing is shown by default, and columns that reveal the truth are blocked.
* **Time windows:** days around an event, a number of points, or the whole light curve, including long stretches with no detections.
* **Balancing:** class, redshift, length and survey, alone or together.
* **Files:** safetensors first, parquet as an option.
* **DataLoaders:** for one or several GPUs, with no assumptions about the machine.
* **Targets:** class and redshift first; then interpolation, forecasting, noiseless curves and host galaxies. Users can add their own.

(survey-cards)=
## Survey cards

Facts that any survey would publish, such as filter response curves, depth, pixel size and noise, so a model can be used on a new survey without
retraining.

**Built:** a card for each of the 7 surveys (`elynx survey-cards`), checks for hand-written cards, per-band features for
a model, and conversion of PSF width and sky noise to the same units for every survey (see {doc}`surveys`).

**Also built:** loaders that leave one survey or band out, and filter curves shifted to the object's rest frame (for
models that may know a redshift, such as a photo-z).

(views-and-augmentations)=
## Views and augmentations

For JEPA-style training: a library of augmentations, a chosen number of global and local views (by time, filter or survey), and hidden targets.
**Built (phase 6):** a wrapper around the normal loaders, plus ready-made loaders for common uses (see {doc}`training_data`).

(made-up-surveys)=
## Made-up surveys

Surveys with invented filters, schedules and properties, written by hand or drawn at random. They can be used in a new dataset or added to an
existing one with `elynx add-survey`. They give many more surveys for testing models on ones they have not seen.

**Built (not yet released):** the `custom` survey builder, `elynx make-surveys`, impossibility checks, size estimates,
and cards for made-up surveys stored in each dataset (see {doc}`madeup_surveys`).

**Also built (not yet released):** `elynx_data` support: cards found in datasets and copied into exports, any
number of surveys, balancing by survey groups, survey splits and cross-survey loaders (see {doc}`training_data`).

**Pilot (2 classes of TRAIN_03, 40 made-up surveys):** about 61 GB for all of TRAIN_03 (see
{doc}`madeup_surveys`). A tiny test-only model trained on 24 made-up surveys scored (balanced accuracy, chance 0.5):
0.98 on its training surveys, 0.82 on 8 unseen made-up surveys, and 0.61 on the 7 real surveys.

**Set A added to TRAIN_03 (December 2026):** 466 million observations, 59 GB (see {doc}`datasets`). The same tiny
model, trained for 20 minutes on 24 made-up surveys with all classes (balanced accuracy, chance 0.083):

| Tested on | Score |
|---|---|
| its 24 training surveys | 0.77 |
| 8 unseen made-up surveys (validation) | 0.48 |
| 8 other unseen made-up surveys (test) | 0.32 |
| the 7 real surveys | 0.21 |

Two things stand out: the score on unseen surveys depends a lot on which surveys they are (0.48 against 0.32), and
real surveys score lowest. For comparison, the same model trained on the real surveys scores 0.92 on them.

**Why real surveys score lower (December 2026).** Scores of the same model on each real survey (balanced
accuracy, chance 0.083):

| Survey | Score | Score with the filter "skew" feature held fixed |
|---|---|---|
| LSST | 0.18 | 0.50 |
| Roman | 0.34 | 0.33 |
| DECam | 0.20 | 0.20 |
| PS1 | 0.14 | 0.14 |
| JWST | 0.14 | 0.14 |
| ZTF | 0.12 | 0.12 |
| all 7 together | 0.19 | 0.40 |
| all except JWST | 0.20 | 0.52 |

Three causes:

1. **Filter shape.** Every set A filter is symmetric (box or bell shaped), so the card feature that measures how
   lopsided a filter is ("skew") is always 0 in training. Real filters are lopsided, so the model sees values it never
   learned. Holding that feature fixed raises LSST from 0.18 to 0.50, as good as on unseen made-up surveys (0.34
   to 0.48).
2. **Infrared.** Set A filters stop at 1.9 micron, and 95% of them are below 1 micron. JWST reaches 4.4 micron and is
   also deeper and sharper than any set A survey, so the model can't use it.
3. **Shallow surveys.** ZTF and PS1 are much shallower than LSST; their errors agree with their card depths, so their
   low scores look like a real limit of the data, not a mistake.

**What was done ([#26](https://github.com/Rodot-/elynx/issues/26), December 2026):** `elynx_data` warns when test
surveys have card features outside what training saw (`card_coverage`); a new card feature `skew_robust` measures
lopsidedness without being thrown by faint filter tails; and a second set of 40 made-up surveys, **set B**, with
lopsided and real-like filters reaching 5 micron, was added to TRAIN_03.

**Set B result.** The same tiny model, 10 minutes on the GPU, all 40 classes (chance about 0.025), trained on set A
alone or on sets A and B, scored on the same test objects:

| Balanced accuracy | Set A only | Sets A + B |
|---|---|---|
| made-up surveys used in training | 0.76 | 0.76 |
| made-up surveys never seen | 0.31 | **0.61** |
| all 7 real surveys | 0.21 | **0.23** |
| DECam / Euclid / JWST | 0.16 / 0.21 / 0.12 | 0.19 / 0.25 / 0.17 |
| LSST / PS1 / Roman / ZTF | 0.14 / 0.16 / 0.40 / 0.16 | 0.14 / 0.12 / 0.39 / 0.15 |

Set B doubles the score on made-up surveys the model never saw, and helps most on the real surveys it was built
to cover (DECam, Euclid, JWST). Real surveys still score well below unseen made-up ones (0.23 against 0.61), so the
gap is smaller but not closed. One seed each; the A+B model made fewer passes over the data in the same time (103
against 148). Made-up ground surveys can now have an atmosphere ([#55](https://github.com/Rodot-/elynx/issues/55)); it
is off in sets A and B and will be turned on for the TRAIN_04 surveys. A per-visit atmosphere is
[#57](https://github.com/Rodot-/elynx/issues/57).

(seldon)=
## SELDON compatibility

Built (not yet released; issue #10): a script that writes a Parquet file SELDON's loader reads unchanged, and
`elynx_data.seldon.SeldonDataModule`, a drop-in for SELDON's data module whose batches come from our exports, loaders
and augmentations (see {doc}`training_data`). Both were checked against SELDON's own code.

Later steps ([#42](https://github.com/Rodot-/elynx/issues/42)):
- done: `scripts/make_seldon_config.py` writes a SELDON training config (classes through SELDON's `class_mapping`,
  a filter curve per band, JEPA and autoencoder presets), and a test runs SELDON's own loader on it (when SELDON is
  installed);
- done: the drop-in data module follows SELDON's batch format of commit `575c4d6` (`redshift_error`, views with
  `num_views`).

## Host-galaxy images

Done (not yet released; issue #20, see {doc}`host_images`):
- a picture of each object's host galaxy, from real Hubble images (the galaxy itself, or an HST look-alike),
  with smooth models as an option, drawn on the fly for any survey (its blur, pixel size, bands and depth);
- added to TRAIN_03; split by picture, augmentations and a loader for training;
- real survey stamps of every TRAIN_03 host from Legacy Surveys DR10, Pan-STARRS1, SDSS DR17 and ZTF
  (`elynx add-real-host-images`), and JWST stamps from COSMOS-Web for the quarter of hosts it covers.

Still to do:
- real JWST stamps from COSMOS-Web (about a quarter of the hosts; [issue #25](https://github.com/Rodot-/elynx/issues/25));
- long GRBs and superluminous supernovae on the brightest regions of their hosts (per-class hosts,
  central TDEs, outlying kilonovae, hostless objects and dwarf hosts are done for new datasets:
  {doc}`hosts`);
- colour gradients (bulges redder than disks) and an image at each observation (host plus transient) are in review
  ([#30](https://github.com/Rodot-/elynx/issues/30), PR #133).

(other-ideas)=
## Other ideas

* Non-transient classes: AGN, variable stars, flares and microlensing ([#33](https://github.com/Rodot-/elynx/issues/33)).
* Everything else in the table above: more transient classes, more surveys, alerts, spectra and more ([#31](https://github.com/Rodot-/elynx/issues/31), [#32](https://github.com/Rodot-/elynx/issues/32), [#34](https://github.com/Rodot-/elynx/issues/34)-[#41](https://github.com/Rodot-/elynx/issues/41)).
* A full balanced dataset (TRAIN_04), if the trial looks good ([#28](https://github.com/Rodot-/elynx/issues/28)).
* An interactive dashboard in the browser: explore datasets and benchmark results, follow and start runs, export
  for papers, and let an assistant help, with permissions you control
  ([#144](https://github.com/Rodot-/elynx/issues/144)). Step 1, the run registry and `elynx runs`, step 2, the
  dataset explorer, step 3, the benchmark result pages, step 4, following runs live, step 5, making run files
  and starting runs with estimates, step 6, assistants and the Settings page, and the first extra, LaTeX exports
  for papers ({doc}`dashboard`), are done.
  An MCP server on the same API and permissions comes later.

(code-style)=
## Docstrings, type hints and code style

Done (not yet released):
- numpy-style docstrings for every user-facing function, class and method;
- type hints on the same functions and methods, checked with `mypy`;
- the whole codebase formatted to PEP 8 with `ruff`, with a test that keeps it so;
- the same results before and after, checked with the tests and a seeded run.

Also done ([#43](https://github.com/Rodot-/elynx/issues/43), not yet released): the command-line module,
`elynx add-survey`, plotting, rates and the individual survey builders are fully typed and checked with
`mypy` too; rates, plotting and the survey builders are on the API page.
