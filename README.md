# elynx — ELAsTiCC-like multi-survey transient simulations with LightCurveLynx

elynx builds a dataset modelled on the
[ELAsTiCC](https://portal.nersc.gov/cfs/lsst/DESC_TD_PUBLIC/ELASTICC/) challenge using
[LightCurveLynx](https://lightcurvelynx.readthedocs.io/), with these extensions:

* every object observed by **Rubin, ZTF, Pan-STARRS1 and Roman** (survey-specific cadence and noise);
* redshift **uniform in 0–4** (truncated at each class's a-priori detectability limit);
* **true model fluxes** at each observation and on a **0.5-day grid** over the light curve;
* objects kept when **LSST detects them** (ELAsTiCC-like; `--trigger-surveys any` for all surveys);
* optional **pre-first / post-last detection** observation windows;
* ELAsTiCC2-style outputs (SNANA HEAD/PHOT FITS + DUMP/LIST/README) **and Parquet**.

## Quick start

```bash
conda env create -p ./env -f environment.yml && conda activate ./env && pip install -e . --no-deps
elynx list-classes
elynx generate --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5
elynx generate --config configs/runs/test_100.yaml        # 100 per transient class
elynx inspect output/ELYNX_TEST_100
```

Input data must be downloaded first (see `data/README.md` and `docs/data.md`).

## Layout

| Path | Contents |
|---|---|
| `src/elynx/` | package: surveys, models, simulation driver, writers, CLI |
| `configs/` | YAML: defaults, surveys, classes, run files |
| `scripts/` | data download / fetch scripts |
| `data/` | downloaded inputs and caches (not in git) |
| `output/` | test datasets (not in git) |
| `tests/` | pytest suite (`pytest`; `pytest -m slow` for real-data tests) |
| `docs/` | Sphinx documentation (`sphinx-build -b html docs docs/_build/html`) |
| `.claude/` | planning notes |

21 transient classes (the ELAsTiCC2 transient models) are available: `elynx list-classes`.

Full documentation: `docs/_build/html/index.html` (build with `sphinx-build -b html docs docs/_build/html`).
