# Command-line interface

```{eval-rst}
.. code-block:: text

   elynx generate        Generate light curves (see options below)
   elynx yields          Expected observed yields and rate-based class sizes (pilot runs)
   elynx add-survey      Observe the objects of an existing dataset with another survey
   elynx add-host-images Add host-galaxy pictures (HST and smooth models) to a dataset
                         (--bulge-only: only the colour-gradient files)
   elynx add-host-seds   Add each object's host-galaxy spectrum to a dataset
   elynx add-spectra     Add 4MOST live spectra (TiDES selection) to a dataset
   elynx add-specz       Redraw spectroscopic redshifts as ELAsTiCC did (model elasticc)
   elynx add-real-host-images  Cut real survey stamps of each host (Legacy Surveys, PS1, SDSS, ZTF)
   elynx list-classes    List available classes
   elynx list-surveys    List available surveys
   elynx inspect DIR     Summarise a generated dataset
   elynx plot MODEL_DIR  Plot one object (data, true flux, half-day grid)
   elynx zmax            Compute/cache detectability limits
   elynx subset SRC OUT  A smaller dataset with the same objects (up to N per class, or a list; Parquet only)
   elynx visit-stamps DS -o OUT  Per-visit host + transient images of chosen objects (FITS)
   elynx survey-cards    Write survey cards (facts about each survey) for elynx_data
   elynx make-surveys    Draw random made-up surveys from a recipe (one YAML file each)
   elynx paths           Show the folders in use and the variables that change them
   elynx recipe ...      Show or reconstruct the record of how a dataset was made
   elynx rebuild DS -o NEW  Make a dataset again from its recipe
   elynx bench ...       Benchmarks against ELAsTiCC (needs elynx_data[bench]; see Benchmarks)
   elynx runs ...        Long runs: list, follow, start detached, cancel, resume (see Long runs)
   elynx ui [-d DS] [-b BENCH]  The dashboard in your browser: datasets and benchmark results (needs elynx_interactive; see Dashboard)
   elynx export-latex VIEW -o DIR  LaTeX tables, macros, figures and .bib for a paper (as the dashboard's Export for a paper)
   elynx export-selection DS -o DIR -f FORMAT  Several exports in one resumable run, optionally of listed objects (--ids)
   elynx export-table VIEW -o DIR [-f FMT] [-d DS]  A table of chosen columns of filtered objects (as the explorer's Export table)
   elynx settings ...    Your settings: show, set, reset (see Long runs)
   elynx --version       Print the version
```

Long commands are recorded so other sessions can follow, cancel or resume them; see {doc}`runs`.

`elynx generate` options:

| Option | Meaning |
|---|---|
| `--output-dir/-o DIR` | **required**: dataset directory (see {doc}`datasets`) |
| `--overwrite` / `--append` / `--resume` / `--force-append` | run mode when `DIR` exists |
| `--config/-c FILE` | run YAML |
| `--class NAME` | class (repeatable); default from config (`transients`) |
| `--n N` | same number of objects for every class (`class_sizes.mode = fixed`) |
| `--n-class NAME=N` | size of one class (repeatable) |
| `--n-total N` | total for rate-based class sizes (`class_sizes.mode = rate`) |
| `--zdist rate/uniform/rate_weighted_uniform` | redshift distribution (see {doc}`rates`) |
| `--surveys rubin,ztf,ps1,roman,euclid,decam,jwst` | surveys; first = reference time axis (`euclid_truth`, `jwst_truth`, `miri_truth`: noiseless bands only; made-up surveys by name, e.g. `madeup/A/MUA001`, or by file path) |
| `--zmin`, `--zmax` | redshift range (before the detectability cut) |
| `--no-zmax-cut` | disable the a-priori detectability cut |
| `--pre-detection-days`, `--post-detection-days` | observation window around detections |
| `--trigger-surveys LSST` / `any` / `LSST,ZTF` | surveys allowed to trigger (default `LSST`) |
| `--min-detections N` | detections needed for the trigger (default 2) |
| `--no-truegrid`, `--grid-step` | half-day truth grid controls |
| `--genversion`, `--format fits/parquet/both` | outputs |
| `--jobs` (<=16), `--batch-size`, `--seed` | execution |
| `--niceness N` | CPU priority, 0 (normal) to 19 (lowest); default: the `niceness` setting, 10 |
| `--time-shift random/fixed`, `--ps1-mode 3pi/mds` | survey options |
| `--set key.sub=value` | any other configuration value |
| `-v` | verbose logging |

The commands that make data (`generate`, `yields`, `add-survey`, `add-host-images`, `add-real-host-images`) lower
their CPU priority to niceness 10 unless told otherwise (`--niceness N` or the `niceness` setting), so other work on
the machine stays responsive; worker processes inherit it. Niceness only goes up: a command started with `nice -n 15`
keeps 15.

Other commands:

* `elynx yields [-c RUN.yaml] [--class NAME] [--n-total N]` runs (or reads cached) pilot batches
  and prints, per class, z_max, the intrinsic number per year in the sky band, the trigger
  efficiency, the expected observed number per year and the rate-based class size.
* `elynx add-survey -d DIR -s SURVEY [-s ...] [-c RUN.yaml] [--class NAME] [--jobs N] [--verify N]
  [--force] [--overwrite-survey]` adds survey(s) to an existing dataset: the same objects are
  rebuilt from their HEAD rows and observed by the new survey; existing data are unchanged (see
  {doc}`datasets`).  Re-run the same command to continue an interrupted run. With `--class`, a run can be
  split over several calls (for example one class at a time); the surveys count as added once every class has
  them, and until then each call with the same surveys continues the same run.
* `elynx add-host-images -d DIR [--class NAME] [--jobs N] [--seed S] [--overwrite]` adds a picture of each
  object's host galaxy (`HOSTIMG/`; needs the GalSim COSMOS sample, see {doc}`data`). No stored value changes.
  `--overwrite` remakes them and keeps the real survey stamps (`real_*`) when the hosts are the same.
* `elynx add-host-seds -d DIR [--class NAME] [--fit FILE]` adds each object's host-galaxy spectrum: 13 template
  weights in HEAD and the DUMP, and a spectrum file per chunk (needs `scripts/fit_host_seds.py` once; see
  {doc}`hosts`). No other value changes; running it again replaces them.
* `elynx add-spectra -d DIR [-c RUNFILE] [--class NAME] [--visits {random,all}] [--jobs N] [--seed N]
  [--set-redshift]` gives objects a 4MOST classification spectrum, chosen as TiDES will (`*_SPEC.parquet` and new HEAD
  columns; see {doc}`spectra`). Light curves don't change; neither do redshifts unless `--set-redshift`. Running it
  again replaces the spectra.
* `elynx add-specz -d DIR [-c RUNFILE] [--ddf-by {position,visits}] [--class NAME]` redraws which hosts get a
  spectroscopic redshift and which transients are classified from a spectrum, as `hosts.specz.model: elasticc`
  does (see {doc}`hosts`); the same values a new run would give. Rewrites the redshift columns and adds
  `SIM_PEAKMAG_LSST_i`, `SIM_LSST_DDF` and `SIM_SPEC_CONFIRMED`; light curves don't change. Needs the noiseless
  curves (TRUEGRID).
* `elynx add-real-host-images -d DIR -s {legacysurveys,panstarrs1,sdss,ztf,jwst} [--images DIR] [--jobs N] [--overwrite]`
  cuts a real stamp of each host from that survey's downloaded tiles (`HOSTIMG/real_<survey>.*`; run
  `add-host-images` first; tiles from `scripts/fetch_host_image_sources.py`, kept in `ELYNX_HOST_IMAGE_SOURCES`).
  `elynx_data` draws survey images from it (see {doc}`host_images`).
* `elynx inspect DIR` prints, per model, the number of objects, mean and maximum redshift and the
  fraction triggered by each survey, followed by `A_MODEL_SUMMARY.TXT`.
* `elynx plot MODEL_DIR [--snid ID] [--out FILE]` writes a PNG with one panel per survey.
* `elynx zmax [--class NAME] [--config FILE]` computes and caches the detectability limits.
* `elynx survey-cards [-s SURVEY ...] [-o DIR]` writes one card per survey: two files with the filter curves, depth,
  PSF width, pixel size, exposure times and telescope size (see {doc}`surveys`). By default it writes all built-in surveys
  into the `elynx_data` package (`packages/elynx_data/src/elynx_data/cards/`). Run it after changing a survey.
  Made-up surveys work too (`-s madeup/A/MUA001`).
* `elynx make-surveys [--recipe NAME] --n N --seed S [-o DIR] [--overwrite] [--no-cards] [--n-objects N]
  [--window-days D]` draws `N` made-up surveys from a recipe in `configs/madeup` (default:
  `configs/surveys/madeup/<set>/`), checks that each is possible, writes their cards and prints a rough size estimate
  (see {doc}`madeup_surveys`).
* `elynx checksums DIR [--verify] [--jobs N]` writes `SHA256SUMS` and `A_FILES.json` (size, SHA-256 checksum,
  class and kind of every file) at the top of a dataset, or with `--verify` checks a copy against them.
* `elynx export-hats DIR OUT [--class NAME] [--survey S] [--jobs N] [--memory-per-job 3GB] [--overwrite]
  [--no-pictures]` writes the dataset as two HATS catalogs, `objects` and `sources`, for LSDB (needs the
  optional packages `lsdb` and `hats-import`).
* `elynx package-zenodo DIR OUT [--fits] [--version V] [--jobs N] [--dry-run]` builds the files for a Zenodo
  record (archives, README, `.zenodo.json`, checksums) without uploading anything.
* `elynx export-dozynki DIR OUT [--n 5] [--class NAME] [--seed 0] [--no-cutouts] [--overwrite]` writes some objects
  as `OUT/dozynki.sqlite` for the dozynki vetting tool.
* `elynx alerts DIR --out OUT [--class NAME] [--flux-unit fluxcal|nJy] [--history-days 365] [--tables-only]
  [--overwrite]` writes LSST alerts (ELAsTiCC's Avro schema, one file per night) and DIA tables for testing alert
  brokers. All five: {doc}`sharing`.

## `elynx subset`

```bash
# how TRAIN_03_dev was made from TRAIN_03 (TRAIN_03 has since been deleted)
elynx subset $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03 $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev --per-class 1000 --seed 0
```

Makes a smaller dataset of the **same objects**: up to `--per-class` objects of every class, chosen at random with
`--seed` (the same seed always picks the same objects; classes with fewer objects keep all of them).

- **Copied unchanged:** each object's HEAD, PHOT (every survey, real and made-up) and TRUEGRID rows, its host images
  (`HOSTIMG/`, renumbered to the kept hosts), the survey cards and made-up survey files, and the summary files.
- **Renumbered:** only the PHOT row pointers `PTROBS_MIN`/`PTROBS_MAX`, for the new row order.
- **Parquet only:** one file per table and class. FITS files and the FITS-only checks are not written.
- **Provenance:** `A_DATASET.json` (`subset_of`: source, seed, objects per class), `A_HISTORY.TXT`, each class README
  and the Parquet metadata (`SUBSET_OF`).
- Other options: `--class` (repeat; default all), `--genversion` (default: the folder name), `--no-host-images`,
  `--niceness` (default 10).
- **`--ids FILE`:** keep exactly the objects listed in the file (one SNID per line), for example a selection
  downloaded from the dashboard ({doc}`dashboard`). `--per-class` and `--seed` are then not used, classes with none
  of the listed objects are left out, and ids not in the dataset are reported. The list is saved in the new dataset
  (`A_SUBSET_IDS.txt`) and in its recipe, so `elynx rebuild` keeps the same objects.
- **Memory and time:** it streams the rows in blocks, so memory stays small (3.7 GB at most for TRAIN_03_dev). TRAIN_03_dev took 35 minutes on one core.
- `add-survey` writes new rows in the format a dataset already has, so it should work on a subset, but this has not
  been tried yet.

## `elynx split`

Named train, validation and test splits kept in a dataset's `SPLITS/` folder (needs elynx_data): `make` (draw the
top split), `child` (rules that narrow a parent: models, surveys, days), `check` and `list`. See
{ref}`named-splits`.

## `elynx recipe`

The record of every step that made a dataset ({doc}`datasets`, Recipes).

| Command | What it does |
|---|---|
| `show DATASET` | Prints the steps in plain words: kind, date, code version, objects requested and made, command. |
| `elynx rebuild DATASET -o NEW` | Makes the dataset again from its recipe, step by step, each step with its stored configs. Checks code, data and package versions first (`--strict`, `--allow-data-changes`, `--dry-run`); `--source` skips the steps that made a subset's source. |
| `reconstruct DATASET` | Writes a best-effort recipe for a dataset made before recipes existed, from `A_DATASET.json` and git. `--overwrite` replaces an existing recipe. |

## `elynx bench`

Tools for the benchmarks ({doc}`benchmarks`). They need `elynx_data` with its `bench` extras
(astropy, scikit-learn, matplotlib).

```bash
elynx bench convert-elasticc /path/to/FULL_ELASTICC_TRAIN.tar $ELYNX_DATA_DIR/elasticc_train_parquet
elynx bench show-config > my_run.yaml      # copy the shipped run file, then edit it
elynx bench features --config my_run.yaml
```

| Command | What it does |
|---|---|
| `convert-elasticc TAR OUT` | Reads ELAsTiCC's training set straight from the tarball and writes it in elynx's Parquet layout. Resumable: finished chunks are skipped. `--class NAME` (repeat) converts only some classes. |
| `show-config` | Prints the shipped run file. |
| `sequence` | T4: small neural networks (GRU, transformer) read the light-curve points, trained on elynx and tested on ELAsTiCC; exports both sides first; report in `<out>/<name>/T4/`. Uses the GPU if there is one. |
| `host-images` | T12: does a picture of the host help classify, beyond its catalogue values (inside elynx), and T12b: the same network scored with simulated and with real Legacy Surveys pictures of the same hosts; report in `<out>/<name>/T12/`. Uses the GPU. |
| `interpolate` | T6: predict hidden light-curve points with a linear baseline, a Gaussian process (fit per object, or with a time scale learned on one side) and a neural process trained on elynx or ELAsTiCC; report in `<out>/<name>/T6/`. Uses the GPU for the neural process. |
| `forecast` | T7: cut light curves 3–30 days after the first detection; forecast the next 30 days (last value, straight line, Gaussian processes, a GRU) and classify from the cut curve; report in `<out>/<name>/T7/`. Uses the GPU for the GRU. |
| `surveys` | T8: train on some surveys (LSST, other real surveys, randomized surveys) and test on a real survey never seen; report in `<out>/<name>/T8/`. |
| `regress` | T5: regressors for redshift, peak time, peak magnitude and SN Ia x1/c, trained on elynx and tested on ELAsTiCC; report in `<out>/<name>/T5/`. |
| `domain` | T2: a classifier that tries to tell elynx from ELAsTiCC objects of each class (AUC, top features); report in `<out>/<name>/T2/`. |
| `classify` | T3: classifiers trained on elynx features and tested on ELAsTiCC, with baselines; report in `<out>/<name>/T3/`. |
| `compare` | T1: compares elynx and ELAsTiCC distributions per class and writes the report to `<out>/<name>/T1/` (computes the features first if needed). |
| `features` | Picks each side's objects (up to `subsample.per_class` per class, with `subsample.seed`) and caches their features in `<out>/<name>/features_elynx.parquet` and `features_elasticc.parquet`. `--force` recomputes them; `--name` overrides the run name. |

