# Installation

elynx uses a single conda environment created inside the project directory:

```bash
conda env create -p ./env -f environment.yml      # conda-forge channel
conda activate ./env
pip install -e . --no-deps                         # installs the `elynx` command
```

Importing `elynx` redirects the caches of LightCurveLynx, sncosmo, astropy and dustmaps into
`data/cache`, so nothing is written outside the project.  The same variables are also stored in
the environment (`conda env config vars list -p ./env`).

## Your folders

elynx uses three folders. Each has a default inside the project, and each can be moved with an environment variable:

| Variable | What it holds | Default |
|---|---|---|
| `ELYNX_DATA_DIR` | downloaded input data and caches (about 13 GB) | `data/` |
| `ELYNX_CONFIG_DIR` | settings files for classes, surveys and runs | `configs/` |
| `ELYNX_OUTPUT_DIR` | your datasets (a full one is about 55 GB) | `output/` |

For example, to keep datasets on a large disk:

```bash
export ELYNX_OUTPUT_DIR=/path/to/big/disk
conda env config vars set -p ./env ELYNX_OUTPUT_DIR=/path/to/big/disk   # or keep it in the environment
```

`elynx paths` shows the folders in use. `elynx generate` still writes exactly where `-o` says; use
`-o $ELYNX_OUTPUT_DIR/NAME` to write into that folder. `elynx_data` can open datasets in that folder by name
(`Catalog.open(["ELYNX_TRAIN_03"])`), and its slow tests look for TRAIN_01-03 there.

## Moving to another machine

Only the code is in git. To work on a second machine:

1. Clone the repository and build the environment with the **same package versions**: export them on the first machine
   (`conda env export -p ./env > lock.yml`), remove the `pip:`, `variables:` and `prefix:` parts, then run
   `CONDA_OVERRIDE_CUDA=13.0 mamba env create -p ./env -f lock.yml`. Add the pip-only packages with
   `pip install --no-deps redback==1.21.0 afterglowpy==0.8.1`, then `pip install --no-deps -e . -e packages/elynx_data`.
2. Copy `data/` (about 13 GB; copying is faster than downloading again). Then fix the one file that stores a full path,
   `data/cache/dustmaps/dustmapsrc`, and delete `data/cache/matplotlib/fontlist-*.json` (it is rebuilt).
3. Set the folder variables in the environment (`conda env config vars set -p ./env ...`), as in
   [Your folders](#your-folders), plus `DUSTMAPS_CONFIG_FNAME`, `SNCOSMO_DATA_DIR`, `LIGHTCURVELYNX_DATA_DIR`,
   `XDG_CACHE_HOME` and `XDG_CONFIG_HOME` pointing into the new `data/cache`.
4. Check: run the tests, and repeat a seeded run made on the first machine; every table value should be the same
   (the same seed gives the same objects with any `--jobs`).

Datasets are not needed to develop; copy one only if you need it.

## Tests and docs

Run the tests with `pytest` (fast, no downloads) or `pytest -m slow` (uses the real data).

Build this documentation with `sphinx-build -b html docs docs/_build/html`.

## Code style

The code follows PEP 8 with lines of up to 99 characters. Three tools keep it that way:

- `ruff format .` lays out the code (it works like black);
- `ruff check .` checks style, unused names, import order and docstrings;
- `mypy` checks the type hints (its settings are in `pyproject.toml`).

Run all three from the top folder before you commit. The tools are in `environment.yml`.
`tests/test_code_style.py` runs them too, when they are installed. It also checks that every
function, class and method on the API page has a numpy-style docstring and type hints.

Docstrings use the numpy layout (Parameters, Returns, Raises, Examples). The wording stays plain.
To skip the formatting commit when you use `git blame`, run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` once.
