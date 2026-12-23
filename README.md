# elynx

**Simulated transient light curves, seen by many telescopes at once.**

[![Docs](https://github.com/Rodot-/elynx/actions/workflows/docs.yml/badge.svg)](http://jackobrien.info/elynx/)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)

elynx makes large, realistic training sets of supernovae, kilonovae, tidal disruption events and other objects that
brighten and fade in the night sky. It is modelled on the
[ELAsTiCC](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/) challenge and built on
[LightCurveLynx](https://lightcurvelynx.readthedocs.io/). Every simulated object is observed by **several surveys at
the same time**, each with its own filters, schedule and noise. Each object also keeps its full truth: class,
redshift, host galaxy and noiseless light curve. That makes elynx useful for training and testing classifiers,
redshift estimators and foundation models that have to work across surveys.

![What elynx makes: one Type Ia supernova seen by LSST and ZTF together, its host galaxy as LSST, Euclid and Roman would see it and as Legacy Surveys did, the filter curves of real and made-up surveys, and the redshifts of four classes](docs/_static/intro/overview.png)

**Full documentation: <http://jackobrien.info/elynx/>**

## What it does

- **50 classes of transients:** the 21 ELAsTiCC2 models, plus template and model variants and 11
  [redback](https://redback.readthedocs.io/) classes. Each class has a documented model, with a reason for every
  setting ([Models](http://jackobrien.info/elynx/models/index.html)).
- **Eleven real surveys:** Rubin (LSST), ZTF, Pan-STARRS1, DECam, ATLAS, SkyMapper, BlackGEM, Roman, Euclid, Swift
  and JWST (follow-up after the LSST trigger). Each has realistic cadence, depth, noise and saturation, and a
  **survey card** of public facts (filter curves, depth, image sharpness, pixel size) that a model can read.
- **Made-up surveys:** `elynx make-surveys` draws any number of physically possible surveys, with their own filters,
  schedules and telescopes, so a model can't learn one instrument's quirks.
- **Add without changing:** `elynx add-survey` adds new surveys to a finished dataset. It observes the same objects,
  and every stored value stays the same.
- **Realistic populations:** redshifts follow each class's volumetric rate, and class sizes follow the expected
  observed rates (or set both by hand). Objects are kept when LSST detects them, as in ELAsTiCC (KN-GW: when
  gravitational-wave detectors see the merger).
- **Host galaxies:** hosts from real catalogues, with pictures of each host (HST images or look-alikes, and real
  stamps from Legacy Surveys, Pan-STARRS1, SDSS and ZTF).
- **Truth stored:** the noiseless flux at every observation and on a half-day grid.
- **Standard outputs:** SNANA `HEAD`/`PHOT` FITS in the ELAsTiCC2 layout, and Parquet, with full provenance (run id,
  git commit, seeds). Datasets can also be exported to HATS/LSDB, packaged for Zenodo, or opened in other tools.
- **Training data for PyTorch:** the separate `elynx_data` package turns a dataset into splits, tensors and loaders,
  with leave-one-survey-out tests and self-supervised views.
- **A dashboard in the browser:** `elynx ui` shows every object of a dataset on the sky or on any two columns, and
  one object's light curves, spectra and host galaxy, the benchmark results, and every run live; it can make run
  files and start, cancel or resume runs, always after a confirmation. An assistant (for example Claude Code) can
  use it too, with only the permissions you tick on its Settings page (more steps planned in #144).

## Install

elynx runs on Linux and macOS, with or without a GPU. It uses one conda environment inside the project folder:

```bash
git clone git@github.com:Rodot-/elynx.git && cd elynx
conda env create -p ./env -f environment.yml && conda activate ./env
pip install -e . --no-deps                        # the `elynx` command
pip install -e packages/elynx_data --no-deps      # training data for PyTorch (optional)
# the dashboard (optional): conda install -c conda-forge fastapi-core uvicorn psutil
pip install -e packages/elynx_interactive --no-deps
```

Then download the input data (survey schedules, models, host galaxies); see
[Input data](http://jackobrien.info/elynx/data.html). Two folder settings keep the big files where you want them:

```bash
export ELYNX_DATA_DIR=/path/to/inputs       # downloaded inputs and caches (about 19 GB)
export ELYNX_OUTPUT_DIR=/path/to/big/disk   # your datasets (a full one is about 55 GB)
elynx paths                                 # shows the folders in use
```

## Quick start

```bash
elynx list-classes
elynx list-surveys

# 400 Type Ia supernovae seen by Rubin, 0.1 < z < 0.5
elynx generate -o output/MY_SNIA --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5

# 100 objects in every class, all surveys
elynx generate -c configs/runs/test_100.yaml -o output/ELYNX_TEST_100
elynx inspect output/ELYNX_TEST_100
elynx plot output/ELYNX_TEST_100/ELYNX_TEST_100_SNIa-SALT3 --snid 1
```

From a dataset to PyTorch batches:

```python
from elynx_data import Catalog, Prepare, Split, export, make_loader

cat = Catalog.open(["output/ELYNX_TEST_100"])
split = Split.make(cat, "template", seed=0)                     # 80 / 10 / 10
prep = Prepare(points=["flux", "flux_err", "band"], targets=["class", "redshift"])
export(cat, split, prep, "output/exports/my_export")
for batch in make_loader("output/exports/my_export", "train", batch_size=64):
    ...   # batch["flux"], batch["mask"], batch["class"]: plain tensors
```

There are more examples in [Quick start](http://jackobrien.info/elynx/quickstart.html), and notebooks with plots in
[Tutorials](http://jackobrien.info/elynx/tutorials/index.html).

## Datasets

Development datasets (not released; the released dataset will be ELYNX_FULL_01,
[#28](https://github.com/Rodot-/elynx/issues/28)):

| Dataset | Classes | Objects | Surveys |
|---|---|---|---|
| ELYNX_TRAIN_01 | 21 | 210,000 | Rubin, ZTF, Pan-STARRS1, Roman (frozen) |
| ELYNX_TRAIN_02 | 32 | 199,992 | + Euclid, JWST, DECam |
| ELYNX_TRAIN_03 | 40 | 200,002 | + 80 made-up surveys and host images (178 GB); deleted 2026-12-22, see TRAIN_03_dev |
| ELYNX_TRAIN_03_dev | 40 | 28,554 | a smaller copy of TRAIN_03 for development, + ATLAS, SkyMapper and BlackGEM |

See [Datasets](http://jackobrien.info/elynx/datasets.html) for sizes, settings and how each one was made.

## Documentation

| Page | What it covers |
|---|---|
| [Installation](http://jackobrien.info/elynx/installation.html) | both packages, GPUs, folder settings |
| [Configuration](http://jackobrien.info/elynx/configuration.html) and [Commands](http://jackobrien.info/elynx/cli.html) | run files, every setting and every command |
| [Surveys](http://jackobrien.info/elynx/surveys.html) and [Made-up surveys](http://jackobrien.info/elynx/madeup_surveys.html) | how each survey is simulated |
| [Classes](http://jackobrien.info/elynx/classes.html) and [Models](http://jackobrien.info/elynx/models/index.html) | the transient models and why each setting was chosen |
| [Output format](http://jackobrien.info/elynx/output_format.html) | every file and column |
| [Training data](http://jackobrien.info/elynx/training_data.html) | the `elynx_data` package |
| [Dashboard](http://jackobrien.info/elynx/dashboard.html) | `elynx ui`: explore a dataset in the browser |
| [Limitations](http://jackobrien.info/elynx/limitations.html) and [Known bugs](http://jackobrien.info/elynx/known_bugs.html) | what elynx doesn't do (yet) |

To build the docs locally: `sphinx-build -b html docs docs/_build/html`, then open `docs/_build/html/index.html`.

## Project layout

| Path | Contents |
|---|---|
| `src/elynx/` | the simulator: surveys, models, hosts, writers, command line |
| `packages/elynx_data/` | training data and PyTorch loaders (separate package; doesn't need elynx) |
| `packages/elynx_interactive/` | the dashboard (`elynx ui`; needs elynx_data, FastAPI, uvicorn) |
| `configs/` | settings: defaults, surveys, classes, run files |
| `scripts/` | download and figure scripts |
| `tests/` | tests (`pytest`; `pytest -m slow` for tests that need the input data) |
| `docs/` | the documentation (Sphinx) |

## Contributing

Bug reports, notes on limitations and feature requests are welcome as
[GitHub issues](https://github.com/Rodot-/elynx/issues); see [CONTRIBUTING.md](CONTRIBUTING.md). The code follows
PEP 8 with lines up to 99 characters, numpy-style docstrings and type hints; run `ruff format .`, `ruff check .`
and `mypy` before committing.

Version: `elynx --version`. Changes: [CHANGELOG.md](CHANGELOG.md).

## License

MIT; see [LICENSE](LICENSE).
