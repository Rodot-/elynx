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

Run the tests with `pytest` (fast, no downloads) or `pytest -m slow` (uses the real data).

Build this documentation with `sphinx-build -b html docs docs/_build/html`.
