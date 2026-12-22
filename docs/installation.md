# Installation

elynx uses a single conda environment created inside the project directory:

```bash
conda env create -p ./env -f environment.yml      # conda-forge channel
conda activate ./env
pip install -e . --no-deps                         # installs the `elynx` command
```

The data module for PyTorch is a second package in the same environment:
`pip install -e packages/elynx_data --no-deps`.

Optional: the dashboard ({doc}`dashboard`) is a third package:
`conda install -c conda-forge fastapi-core uvicorn psutil`, then `pip install -e packages/elynx_interactive --no-deps`.

Optional: `conda install -c conda-forge lsdb hats-import` (or `pip install -e ".[hats]"`) adds the
HATS export for LSDB (`elynx export-hats`, see {doc}`sharing`). Nothing else needs it.

## Computers with and without a GPU

The same `environment.yml` works on Linux and on Macs (Apple silicon and Intel), with or without a GPU. conda-forge
picks the right PyTorch by itself:

| Computer | PyTorch build |
|---|---|
| Linux with an NVIDIA GPU (and its driver) | CUDA build: training and `in_memory="cuda"` use the GPU |
| Linux without a GPU | CPU build |
| Mac | CPU build (there is no CUDA build for macOS) |

Check which one you got with
`python -c "import torch; print(torch.__version__, torch.cuda.is_available())"`.
Everything works on the CPU build; only the options that put data on the GPU (`in_memory="cuda"`) need a GPU, and
they say so if none is found. The few tests that need a GPU are skipped without one.

Two ways to choose the build yourself:

- to get the GPU build on a machine where the GPU driver isn't visible while installing (for example a cluster's
  login node): `CONDA_OVERRIDE_CUDA=13.0 conda env create -p ./env -f environment.yml`;
- to get the CPU build on a machine that has a GPU: `CONDA_OVERRIDE_CUDA= conda env create -p ./env -f environment.yml`
  (an empty value means "no GPU").

Windows is not supported: some packages (for example `dustmaps`) have no Windows build on conda-forge.

Importing `elynx` redirects the caches of LightCurveLynx, sncosmo, astropy and dustmaps into
`data/cache`, so nothing is written outside the project.  The same variables are also stored in
the environment (`conda env config vars list -p ./env`).

## Your folders

elynx uses four folders. Each has a default inside the project, and each can be moved with an environment variable:

| Variable | What it holds | Default |
|---|---|---|
| `ELYNX_DATA_DIR` | downloaded input data and caches (about 19 GB) | `data/` |
| `ELYNX_CONFIG_DIR` | settings files for classes, surveys and runs | `configs/` |
| `ELYNX_OUTPUT_DIR` | your datasets (a full one is about 55 GB) | `output/` |
| `ELYNX_HOST_IMAGE_SOURCES` | downloaded survey tiles for real host images (about 20 GB, only for `elynx add-real-host-images`) | `data/host_image_sources/` |

For example, to keep datasets on a large disk:

```bash
export ELYNX_OUTPUT_DIR=/path/to/big/disk
conda env config vars set -p ./env ELYNX_OUTPUT_DIR=/path/to/big/disk   # or keep it in the environment
```

`elynx paths` shows the folders in use, and the library cache folders (LightCurveLynx, sncosmo, dust maps, ...). The
download scripts in `scripts/` save into `ELYNX_DATA_DIR` too. `elynx generate` still writes exactly where `-o` says; use
`-o $ELYNX_OUTPUT_DIR/NAME` to write into that folder. `elynx_data` can open datasets in that folder by name
(`Catalog.open(["ELYNX_TRAIN_03_dev"])`), and its slow tests look for TRAIN_01, TRAIN_02 and TRAIN_03_dev there.

### Moving the data folder to a big disk

1. Copy it, then check the copy:

   ```bash
   rsync -a data/ /path/to/big/disk/elynx_data/
   rsync -a -c -n -i data/ /path/to/big/disk/elynx_data/   # prints nothing when the copy is complete
   ```

2. Point elynx at it: `conda env config vars set -p ./env ELYNX_DATA_DIR=/path/to/big/disk/elynx_data`.
3. If the environment also sets the library cache folders (`LIGHTCURVELYNX_DATA_DIR`, `SNCOSMO_DATA_DIR`,
   `XDG_CACHE_HOME`, `XDG_CONFIG_HOME`, `DUSTMAPS_CONFIG_FNAME`; see `conda env config vars list -p ./env`), set them
   to the same places under the new folder's `cache/`, or unset them: elynx then puts them there itself, as long as
   it is imported before sncosmo. `elynx paths` warns about any that still point to the old folder.
4. Activate the environment again (`conda activate ./env`), check with `elynx paths` and a short seeded run, then
   delete the old `data/`.

## Moving to another machine

Only the code is in git. To work on a second machine:

1. Clone the repository and build the environment with the **same package versions**: export them on the first machine
   (`conda env export -p ./env > lock.yml`), remove the `pip:`, `variables:` and `prefix:` parts, then run
   `CONDA_OVERRIDE_CUDA=13.0 mamba env create -p ./env -f lock.yml` (leave out `CONDA_OVERRIDE_CUDA=13.0` if neither
   machine has a GPU). A lock file holds the exact builds, so one made on a GPU machine asks for the CUDA build of
   PyTorch: to move to a computer without a GPU or to a Mac, use `environment.yml` instead (versions may then
   differ slightly; check with step 4). Add the pip-only packages with
   `pip install --no-deps redback==1.21.0 afterglowpy==0.8.1`, then `pip install --no-deps -e . -e packages/elynx_data`.
2. Copy `data/` (about 19 GB; copying is faster than downloading again). Then fix the one file that stores a full path,
   `data/cache/dustmaps/dustmapsrc`, and delete `data/cache/matplotlib/fontlist-*.json` (it is rebuilt).
3. Set the folder variables in the environment (`conda env config vars set -p ./env ...`), as in
   [Your folders](#your-folders), plus `DUSTMAPS_CONFIG_FNAME`, `SNCOSMO_DATA_DIR`, `LIGHTCURVELYNX_DATA_DIR`,
   `XDG_CACHE_HOME` and `XDG_CONFIG_HOME` pointing into the new `data/cache`.
4. Check: run the tests, and repeat a seeded run made on the first machine; every table value should be the same
   (the same seed gives the same objects with any `--jobs`).

Datasets are not needed to develop; copy one only if you need it.

## Tests and docs

Run the tests with `pytest` (fast, no downloads) or `pytest -m slow` (uses the real data).

Build this documentation with `sphinx-build -b html docs docs/_build/html`. The tutorial notebooks are shown with
their stored outputs and are not run during the build; `pytest -m slow tests/test_tutorials.py` runs them. Their
diagrams are drawn in the browser by mermaid, loaded from a CDN, so they need an internet connection.

The published copy, [jackobrien.info/elynx](http://jackobrien.info/elynx/), is built by GitHub Actions
(`.github/workflows/docs.yml`): every push to `master` rebuilds and publishes it, and every pull request builds it as a
check (warnings fail the build). The docs tools are listed in `docs/requirements.txt` (and in `environment.yml`).

## Code style

The code follows PEP 8 with lines of up to 99 characters. Three tools keep it that way:

- `ruff format .` lays out the code (it works like black);
- `ruff check .` checks style, unused names, import order and docstrings;
- `mypy` checks the type hints (its settings are in `pyproject.toml`).

Run all three from the top folder before you commit. The tools are in `environment.yml`.
`tests/test_code_style.py` runs them too, when they are installed. It also checks that every
function, class and method on the API page has a numpy-style docstring and type hints. The command-line
module, `elynx add-survey`, plotting, rates and the survey builders must have type hints on every
function, private ones too (`disallow_untyped_defs` in `pyproject.toml`).

Docstrings use the numpy layout (Parameters, Returns, Raises, Examples). The wording stays plain.
To skip the formatting commit when you use `git blame`, run
`git config blame.ignoreRevsFile .git-blame-ignore-revs` once.
