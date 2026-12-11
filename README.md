# elynx — ELAsTiCC-like multi-survey transient simulations with LightCurveLynx

elynx builds a dataset modelled on the
[ELAsTiCC](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/) challenge using
[LightCurveLynx](https://lightcurvelynx.readthedocs.io/), with these extensions:

* every object observed by **Rubin, ZTF, Pan-STARRS1, Roman, Euclid and DECam** (survey-specific cadence
  and noise) plus **JWST** follow-up after the LSST trigger;
* redshifts from each class's **volumetric rate** (default) or **uniform in 0–4**, truncated at the
  a-priori detectability limit; class sizes from **relative expected rates** (default) or fixed;
* **true model fluxes** at each observation and on a **0.5-day grid** over the light curve;
* objects kept when **LSST detects them** (ELAsTiCC-like; `--trigger-surveys any` for all surveys);
* optional **pre-first / post-last detection** observation windows;
* ELAsTiCC2-style outputs (SNANA HEAD/PHOT FITS + DUMP/LIST/README) **and Parquet**, with run
  provenance (`--overwrite`, `--append`, `--resume`).

## Quick start

```bash
conda env create -p ./env -f environment.yml && conda activate ./env && pip install -e . --no-deps
pip install -e packages/elynx_data --no-deps     # training-data package (optional)
elynx list-classes
elynx generate -o output/MY_SNIA --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5
elynx generate -c configs/runs/test_100.yaml -o output/ELYNX_TEST_100     # 100 per transient class
elynx yields -c configs/runs/train_02.yaml                                # rate-based class sizes
elynx inspect output/ELYNX_TEST_100
```

Bug reports, notes on limitations and feature requests are welcome as GitHub issues; see `CONTRIBUTING.md`.
elynx is released under the MIT license (`LICENSE`).

Input data must be downloaded first (see `data/README.md` and `docs/data.md`).
Tutorials with diagrams and plots are Jupyter notebooks in `docs/tutorials/` (start with `01_first_dataset.ipynb`).
It installs on Linux and Macs, with or without a GPU (see "Computers with and without a GPU" in `docs/installation.md`).

Datasets are big (a full one is about 55 GB). To keep them on another disk, set `ELYNX_OUTPUT_DIR`:
`export ELYNX_OUTPUT_DIR=/path/to/big/disk`. `elynx paths` shows the folders in use (see `docs/installation.md`).

## Code style

PEP 8, lines up to 99 characters, numpy-style docstrings and type hints on the user-facing API. Run
`ruff format .`, `ruff check .` and `mypy` before you commit; see "Code style" in
`docs/installation.md`.

## Layout

| Path | Contents |
|---|---|
| `src/elynx/` | package: surveys, models, simulation driver, writers, CLI |
| `packages/elynx_data/` | separate package: training data and PyTorch loaders from finished datasets |
| `configs/` | YAML: defaults, surveys, classes, run files |
| `scripts/` | data download / fetch scripts |
| `data/` | downloaded inputs and caches (not in git) |
| `output/` | test datasets (not in git) |
| `tests/` | pytest suite (`pytest`; `pytest -m slow` for real-data tests) |
| `docs/` | Sphinx documentation (`sphinx-build -b html docs docs/_build/html`) |
| `CHANGELOG.md` | what changed in each version |
| `.claude/` | planning notes |

40 transient classes (21 ELAsTiCC2 transient models, 11 model variants, 8 redback classes) are
available: `elynx list-classes`.  Datasets: ELYNX_TRAIN_01 (21 x 10,000, uniform z), ELYNX_TRAIN_02
(32 classes, rate-based) and ELYNX_TRAIN_03 (40 classes, rate-based); see `docs/datasets.md`.

Version: `elynx --version`.  Changes: `CHANGELOG.md`.  Known bugs: `docs/known_bugs.md`.

Full documentation: http://jackobrien.info/elynx/ (rebuilt on every push to `master`), or build it locally with
`sphinx-build -b html docs docs/_build/html` and open `docs/_build/html/index.html`.
