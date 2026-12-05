# Plan: data API for training PyTorch models

Status (2026-12-05): phases 1-3 built in packages/elynx_data. Phase 1: Catalog, ClassMap, Split (needs pandas too).
Phase 2: Prepare, export, ExportReader, shortcut_check, SurveyCard + 7 cards (`elynx survey-cards`), band features,
unit conversion (psf_fwhm, sky_noise, njy_per_e), exptime fallback from cards.
Phase 3 (branch elynx-data-phase3, PR for review): PointStore (memory-mapped), make_loader/LightCurveDataset/
BatchSampler/Loader (padded or packed, __getitems__ batches, ranks, resume, in_memory cpu/cuda), Balance +
class_weights, targets (class, redshift, custom), survey/band dropout, leave_out, encodings (band_table,
rest_frame_curves), bench.loader_speed, tiny test-only model. Not done from 3.8: a Dataset reading a dataset directly
(without an export); the export takes 3 min for TRAIN_03, so it was not needed. Phase 4 (branch elynx-data-phase4): Parquet export (file_format; list columns, zstd; 609 MB vs 1.2 GB for TRAIN_03,
same batch speed, 1 s to open), multi-rank tests with gloo + DDP (2 and 3 processes), docs page training_data.md,
API docs, elynx 0.4.0 (elynx_data 0.1.0 first release), tag v0.4.0.
Phase 5 (branch elynx-data-phase5): targets noiseless (TRUEGRID resampled to window grid, entries.* + entry_offsets)
and host; transforms.py (FlatBatch; PointDropout, TimeShift, TimeCrop, AddNoise, FluxScale, Truncate, Interpolate,
Forecast; breaks + allow_broken_targets).
Phase 6 (branch elynx-data-phase6): views.py (View, GlobalLocalViews, survey_split), MaskBlocks (time/band/survey),
Gaps, CropDays, KeepPoints, KeepBands, KeepSurveys, Redshift (approximate), recipes.py, multi_view_loader, to_device.
All phases built. Next: FUTURE_FEATURES H (docstrings, type hints, ruff at line length 99, mypy).

## 1. Goal and limits

Turn finished datasets into ready-to-use training, validation and test data for PyTorch.

- Reads finished datasets and never changes them. Does not simulate anything.
- Data handling only. No public training loop or public models. Test code may contain a tiny model and loop.
- Must run on this machine (for testing), H100 servers, and GH200 (ARM processor).

Decisions by the user (2026-12-03): targets stay open (class, redshift, interpolation/forecasting, host
properties), with class then redshift first; broad classes by default, user-defined class maps allowed; templates kept
in one split where possible; safetensors first, parquet as an option; balancing over length, survey, redshift and class.

## 2. A separate package: `elynx_data`

It lives in this repository (`src/elynx_data/`) but does not import `elynx`, because `import elynx`:
- sets OMP/MKL threads to 1 and changes cache folders, which would slow or confuse a training job;
- belongs to a package that depends on LightCurveLynx and others, which should not be needed for training.

Needs only: numpy, pyarrow, pyyaml, safetensors, torch. All must be available for x86 and ARM (check before adding).
It should also be installable on its own (own pyproject, e.g. `packages/elynx_data/`); decide in phase 1.

## 3. Steps

dataset -> catalog -> splits -> prepare -> export -> DataLoader -> the user's own model

### 3.1 Catalog
- Open one or more datasets; read only HEAD tables.
- Filter by class, redshift, survey, detections, length.
- Object key is (dataset, SNID). SNIDs repeat: 7,862 are shared by TRAIN_01/02, 4,677 by TRAIN_02/03, 4,609 by TRAIN_01/03.
- Report which columns each dataset has (TRAIN_01 has only 4 surveys).

### 3.2 Class maps
A YAML file (or dict) maps models to labels. Built in: `broad` (default, SIM_CLASSID: 12 classes in TRAIN_03), `model` (all 40),
`thermonuclear_vs_cc`. Example:

    name: thermonuclear_vs_cc
    unlisted: drop            # drop | error | other
    classes:
      thermonuclear: [SNIa-*, SNIax]
      core_collapse: [SNII*, SNIb*, SNIc*]

Rules: a model may match only one label; the map and label order are saved with every export.
SLSN, TDE, kilonovae and fast transients are not in this example, so they are dropped.

### 3.3 Splits
- Saved as a table: dataset, SNID, split, group. Same inputs and seed give the same split.
- Methods: `template` (default), `random`, `model` (hold out whole models), `host`, or the user's own table.
- `template`: every template goes into one split. Group = (model, SIM_selected_template).
  Classes below a minimum number of templates (default 20, configurable) fall back to random, and are listed in a report.
- What TRAIN_03 allows: V19, NON1A and 91bg classes have 6-24 templates. Seven Nugent classes and Hsiao have one.
  SALT2, SALT3, BayeSN and lensed SNe have none. `model` is the strictest test for these.
- Keep class proportions similar in every split; warn when a class has too few objects in a split.
- Hosts come from one library and repeat. For host-property targets use `host`.

### 3.4 Prepare
- Drop rows with NaN, optional S/N or saturation cuts. Option for SIM_FLUXCAL_TRUE < 0 rows in TRAIN_01-03.
- Time window, set by the user (default: 30 days before to 100 days after the first detection). Without one, length reveals the class.
  Choices, which can be combined: days around an anchor (first detection, trigger, peak of measured flux, or a time the user gives);
  the whole light curve; first/last/random/brightest N points; random crop (training only).
- Long stretches of non-detections (e.g. ZTF DR2) must work: an object may have no detection near the window edges, or none
  at all; no anchor may be assumed at inference time. Models can be trained with random offsets so peaks are not always at the same place.
  `Prepare` is usable on tables that did not come from elynx (documented column names), without labels.
- Time zero and scaling. Scaling statistics come from training objects only and are saved.
- Band numbers: one fixed list of (survey, band) saved with the export, plus effective wavelength.
- Choose surveys; choose the maximum length and how to shorten (one object in TRAIN_03 has 37,210 rows; the median is 579).
- Inputs: the user lists what the model sees, in groups or single columns: `lightcurve` (each column separately), `host_mags`,
  `host_properties`, `position`, `mwebv`, `redshift.photoz`, `redshift.specz`, ... Nothing is assumed, not even the light curve, and
  a batch holds only what was asked for. No redshift by default.
- Targets are never inputs. Columns that reveal the truth are blocked unless `allow_truth=True`:
  all `SIM_*`; `HOSTGAL_SPECZ*`, `REDSHIFT_HELIO*`, `REDSHIFT_FINAL*` (a spec-z equals the true redshift);
  `HOSTGAL_ZTRUE_LIB`, `HOSTGAL_OBJID` (the library galaxy is chosen within 0.02(1+z) of the truth); file and SNID order.
  When redshift is the target, the host magnitudes and photo-z stay allowed, as in photometric redshift work.
- A missing-value mask goes with every optional column.

### 3.5 Targets
Each target is a small object that adds tensors to a sample:
- class label; redshift (phase 3, used for testing);
- interpolation (hide some points), forecasting (hide points after time t), noiseless curve (TRUEGRID), host properties (phase 5).
Users can add their own.

### 3.6 Balancing
Imbalance to handle: class (92,849 to 100 objects in TRAIN_03), redshift, survey coverage (Euclid and DECam observe about 12% of objects),
and length. Tools, all optional and for training data only:
- sampling weights from any mix of class, model, redshift bin, length bin and survey set, with a limit on repeats;
- the same weights as a tensor for use in the loss;
- a fixed number of objects per class (cap or repeat);
- batches grouped by length, limited by total points (`max_points`), to save memory;
- survey dropout, so a model sees different survey combinations.
Validation and test keep their natural proportions unless asked. A report shows counts before and after.
Very small classes cannot be fixed by weights alone: repeats add no new information.

### 3.7 Export
- One folder: `manifest.json` (datasets, elynx version and git commit, filters, class map, split, scaling, band list,
  format version, checksums), `train-00000.safetensors`, `val-...`, `test-...`.
- Points of many objects are stored end to end with an offsets array: compact, no padding, quick random access.
- safetensors first; parquet (one row per object, list columns) as an option. Large files are cut into shards.
- Written to a temporary name, checked, then renamed. An existing export is never overwritten without a flag.
- Sizes: PHOT is 7.5 GB per dataset in parquet, so one dataset's points should be roughly 5 GB in 32-bit numbers.
  Check the storage limits before exporting.

### 3.8 DataLoaders
- Map-style Dataset reading the export (memory-mapped) or a dataset directly.
- `collate`: padded (with mask) or packed (flat points + offsets). Output is a plain dict of tensors:
  time, flux, flux_err, band, survey, mask, length, object features, targets, key.
- Multi-GPU ready: rank-aware sampler, seeded workers, same order for the same seed and epoch, saves and restores position.
- Options: pinned memory, or load the whole export into CPU or GPU memory (useful on GH200 and H100).
- No assumption about GPU size or CPU count; batch size and workers are the user's choice.

### 3.9 Survey information (user request 2026-12-03)
Goal: encoders that use what a survey *is*, so a trained model can read a new survey without new learned embeddings.

Rule: only include what any future survey would publish. No learned survey or band IDs are needed; IDs are still offered as an option.

`SurveyCard`: one file per survey (YAML plus response curves), with units, sources and version.
- Per band: response curve (wavelength, total throughput; stated as photon- or energy-counting, with or without atmosphere), effective and
  pivot wavelength, width, 5-sigma depth, typical PSF width, saturation limit, AB zero point.
- Per survey: collecting area or aperture, pixel scale, read noise, dark current, gain, typical exposure times, ground/space, cadence summary,
  sky footprint summary. Missing values are allowed and come with a mask.
- Every field is a separate choice for the user, like any input.

Per observation: PSF width in arcsec, sky noise, zero point, exposure time, flux error. Today `PSF_SIG1`, `SKY_SIG` and `ZEROPT` are stored for all
7 surveys (none missing), but PSF and sky are per pixel, and Roman's are defined differently (noise-equivalent area). They must be converted to
common units (arcsec, flux per area) first. Exposure time: datasets made with elynx >= 0.3.0 have an `EXPTIME` column
(`phot_columns` in A_DATASET.json); TRAIN_01-03 and DEV_TRAINING do not. For those, use the card's value, or match `MJD_NATIVE` and band to the schedule.

Ready-made encodings (no training needed, same size for every band):
- the response curve on a fixed wavelength grid (default log-spaced 0.1-30 micron), as a normalised shape plus total throughput;
- curve summaries: pivot wavelength, width, skew, optional low-order moments;
- the same shape shifted to the rest frame, only if the user allows a redshift input;
- depth and PSF in log units.
Bands get their description from `band_features[band_index]`, so the batch holds small integers and one table (saves memory).

New surveys: write a card (check with `SurveyCard.validate()`), load light curves with the generic columns, and run a trained model unchanged.
If a band's curve is unknown, users may give a Gaussian or top-hat from centre and width; it is flagged as approximate.

Tests for "works on a new survey":
- leave-one-survey-out and leave-one-band-out splits (for example train without DECam, test on DECam);
- made-up bands as augmentation are not possible from existing photometry, since the spectrum is unknown. Made-up
  surveys must come from the generator (FUTURE_FEATURES section G). Available here: band and survey dropout,
  small errors in curve position or width (kept small and flagged), and zero-point errors;
- report scores on seen and unseen surveys separately.

JEPA views by survey: global view = several surveys, local view = one survey or a few bands; context from some surveys and targets from others
(the predictor gets time and band description, never the hidden flux). Choose by name, by property (e.g. infrared only), or at random.
Objects without enough data in a survey are skipped or masked. Time axes: surveys are placed on one common time axis per object (simulated shifts), so
cross-survey views see the same event at the same time.

Where the cards come from: one-time export from the response curves and settings already in this project, by a script in the generator
(`elynx export-survey-cards`), then shipped with each export (manifest lists a checksum). Data sources and licences noted on each card.

## 4. Example (not final)

    from elynx_data import Catalog, ClassMap, Prepare, export, make_loader

    cat = Catalog.open(["ELYNX_TRAIN_03"]).filter(surveys=["LSST", "ZTF"])
    split = cat.split("template", train=0.8, val=0.1, test=0.1, seed=1)
    prep = Prepare(classes=ClassMap.load("broad"), window=(-30, 100), max_points=512)
    export(cat, split, prep, "exports/lsst_ztf")
    train = make_loader("exports/lsst_ztf", "train", targets=["class", "redshift"], balance=["class", "redshift"])
    for batch in train: ...          # the user's own training code

## 5. Tests
- No object, and no template where promised, appears in two splits.
- Scaling uses training data only; SIM_* never reaches the inputs.
- Shortcut check: try to guess the class from length, time span and which bands exist. Report the score so leaks are visible.
- Export then load gives the same numbers; same seed gives the same batches with 0 or several workers and 1 or several ranks.
- Balancing reaches the requested proportions.
- Private test-only model: class, then redshift, on a small sample. It must learn; chance level is the failure line.
- Runs without `elynx` installed. Test on CPU; on this GPU stay under 8 GB.

## 6. Phases
1. Package skeleton, catalog, class maps, splits, tests.  Adds torch and safetensors to `./env`; stop and report
   if any existing package would change.
2. Prepare, export (safetensors), loading, shortcut check; survey cards and unit conversion (3.9).
3. DataLoaders, survey encodings, leave-one-survey-out splits, balancing, class and redshift targets, test-only model, speed test.
4. Parquet export, multi-GPU tests (CPU-only), documentation, changelog, known bugs, new version (0.3.0).
5. Later: interpolation, forecasting, noiseless-curve and host targets; early-time data; augmentation.
6. Views and augmentations for JEPA-style training (user request 2026-12-03; after phases 1-4 work):
   - Augmentation library: small seeded functions on a sample dict, combined with `Compose`. Point dropout, survey/band dropout,
     time crop, time shift, gaps, added noise (errors grow with it), brightness scaling, and redshifting only if physically consistent
     (flag as approximate). Each states what it changes, so labels that stop being true (e.g. redshift) are flagged.
   - Views: `GlobalLocalViews(n_global, n_local, ...)`. Global = long span, most surveys; local = short span or few bands.
     Sizes set by days or points; choose overlap, minimum points/detections, and whether targets are noisy or noiseless.
   - Views by survey, as in 3.9.
   - JEPA masks: context and target index sets in time, band or survey blocks, with no overlap unless asked; target positions
     (time, band) are given to the predictor without their fluxes.
   - Packaging: a wrapper, `MultiViewLoader(loader, views)`, over the normal loader, plus ready-made loaders by use case
     (classify, redshift, forecast, JEPA). No losses, encoders or EMA teachers: those stay with the user.
   - Tests: no target flux in the context, same seed gives same views, works with objects that have very few points, per-rank seeds
     differ, masks cover what they claim, speed with many views.
Each phase ends with tests, a short report and a commit.

## 7. Generator defaults for training data (main project)

Aim: make new datasets easier to train on. Existing datasets and their run files do not change; a new preset,
`configs/runs/training.yaml`, holds these settings, so a survey-like dataset can still be made with the current defaults.

Facts measured in TRAIN_03 (2026-12-03):
- 16 different `window_rest` settings, from [-5, 150] to [-100, 1000] days. Length can reveal the class.
- Every spec-z equals the true redshift exactly, although its stated error is 1e-4. 31% of objects have one; 44% at z < 0.1 and about 0% above z = 1.5.
- `REDSHIFT_FINAL` mixes spec-z and photo-z with nothing but the error size to tell them apart.
- Classes: 92,849 to 100 objects (12 broad classes). Only 1.6% of objects have 2 or more ZTF detections.
- Trigger is LSST only, so ZTF-like samples are not represented.

| Issue | New setting | Preset default | Effect |
|---|---|---|---|
| Class balance | `class_sizes.mode: tempered`, `power` p | p = 0.5, floor 1,000, cap 20,000 per model | size ~ yield^p; 1 = today, 0 = equal. Report true yields for weighting |
| Broad classes with many models | `class_sizes.group_by: classid` | on | sizes are shared per broad class, not per model |
| Redshift balance | `redshift.distribution: mixture` | half rate, half uniform up to z_max | adds high-z and rare-z objects; `SIM_RATE_WEIGHT` holds the correction |
| Length leak, long non-detections | `window.baseline_days` | [-365, 365] observer days around t0, same for all classes | model flux is 0 before the start and fades after the end. Keeps today's windows if unset |
| Off-centre events | `window.random_offset_days` | 60 | event is not always in the middle of the baseline |
| Spec-z too good | `hosts.specz.scatter`, `outlier_fraction` | 1e-4 (1+z), 0 | spec-z is no longer exactly the truth |
| Redshift mixing | separate columns | REDSHIFT_PHOTOZ, REDSHIFT_SPECZ, flag for which is in REDSHIFT_FINAL | no guessing from error size |
| Library redshift in HEAD | rename to `SIM_HOST_ZLIB`, `SIM_HOST_OBJID` | on (new datasets) | truth columns all start with SIM_ |
| Trigger | `trigger.surveys` | [LSST, ZTF], any | adds ZTF-found objects; z_max limits change |
| Exposure time missing | `EXPTIME` in PHOT | on (new datasets) | survey encodings use the real value |
| Splits at source | `SIM_TEMPLATE_KEY` | on | one clear name for the template group |

Costs and cautions:
- Longer baselines add many points. Measure size with a small run before a full one; stay under 250 GB.
- The late fading beyond a model's range is an extrapolation (0.025 mag/day unless a class sets its own).
- Balanced data is not survey-like. Weights recover the natural mix; rare-class floors need more simulations (slow: PISN, KN).
- Adding these settings to the compatibility checks (`COMPAT_KEYS`) so datasets cannot be mixed; this clears the pilot cache once.
- `add-survey` and TRAIN_01-03 must still rebuild exactly (tested as for `negative_flux`). New version, as it changes values.

Phase G (before or alongside phase 1): G1 settings and tests; G2 a small trial (about 100 objects per class), with measured size, speed
and the shortcut check on old versus new data; G3 user decides whether to make a full TRAIN_04.

## 8. Decisions (2026-12-03)
Separate package: yes. Redshift inputs: none by default; inputs are fully user-chosen. Window: 30/100 days, configurable.
Minimum templates: 20, configurable.
## 9. Risks
- ARM builds of every needed package have not been checked.
- GH200 and H100 are not available here, so speed and multi-GPU on them cannot be tested.
- PS1, Roman, Euclid, DECam and JWST cadences and some depths are synthetic or approximate, so "real survey" claims need real data.
- With 7 surveys, "new survey" skill is tested on few examples; the response curve is the part most likely to carry over.
- Class-dependent band coverage may still leak the class after windowing. The shortcut check measures it but does not fix it.
