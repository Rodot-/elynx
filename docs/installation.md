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

## Tests and docs

Run the tests with `pytest` (fast, no downloads) or `pytest -m slow` (uses the real data).

Build this documentation with `sphinx-build -b html docs docs/_build/html`.
