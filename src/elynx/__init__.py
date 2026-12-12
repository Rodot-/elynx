"""elynx: ELAsTiCC-like multi-survey transient light-curve simulations built on LightCurveLynx.

Importing this package first redirects all library caches (LightCurveLynx, sncosmo,
astropy, dustmaps) into the project's ``data/cache`` directory so that nothing is
written outside the project folder.
"""

import os
from pathlib import Path

__version__ = "0.4.0"  # the only place the version is set; see CHANGELOG.md

# Folders. Each can be changed with an environment variable (`elynx paths` shows the ones in use):
#   ELYNX_DATA_DIR    downloaded input data and caches      (default: <project>/data)
#   ELYNX_CONFIG_DIR  settings files                        (default: <project>/configs)
#   ELYNX_OUTPUT_DIR  where your datasets are kept          (default: <project>/output)
#   ELYNX_HOST_IMAGE_SOURCES  downloaded survey tiles for real host images
#                             (default: <ELYNX_DATA_DIR>/host_image_sources)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.environ.get("ELYNX_DATA_DIR", PROJECT_ROOT / "data"))
CONFIG_DIR = Path(os.environ.get("ELYNX_CONFIG_DIR", PROJECT_ROOT / "configs"))
OUTPUT_DIR = Path(os.environ.get("ELYNX_OUTPUT_DIR", PROJECT_ROOT / "output"))
HOST_IMAGE_SOURCES_DIR = Path(
    os.environ.get("ELYNX_HOST_IMAGE_SOURCES", DATA_DIR / "host_image_sources")
)
PATH_SETTINGS = {
    "ELYNX_DATA_DIR": DATA_DIR,
    "ELYNX_CONFIG_DIR": CONFIG_DIR,
    "ELYNX_OUTPUT_DIR": OUTPUT_DIR,
    "ELYNX_HOST_IMAGE_SOURCES": HOST_IMAGE_SOURCES_DIR,
}
CACHE_DIR = DATA_DIR / "cache"

_ENV_DEFAULTS = {
    "LIGHTCURVELYNX_DATA_DIR": CACHE_DIR / "lightcurvelynx",
    "SNCOSMO_DATA_DIR": CACHE_DIR / "sncosmo",
    "XDG_CACHE_HOME": CACHE_DIR,
    "XDG_CONFIG_HOME": CACHE_DIR / "config",
    "DUSTMAPS_CONFIG_FNAME": CACHE_DIR / "dustmaps" / "dustmapsrc",
    "OMP_NUM_THREADS": 1,
    "MKL_NUM_THREADS": 1,
    "OPENBLAS_NUM_THREADS": 1,
    "XLA_PYTHON_CLIENT_MEM_FRACTION": 0.45,
}
# library cache folders; `elynx paths` warns when one points outside DATA_DIR / "cache"
CACHE_VARIABLES = (
    "LIGHTCURVELYNX_DATA_DIR",
    "SNCOSMO_DATA_DIR",
    "XDG_CACHE_HOME",
    "XDG_CONFIG_HOME",
    "DUSTMAPS_CONFIG_FNAME",
)
for _key, _val in _ENV_DEFAULTS.items():
    os.environ.setdefault(_key, str(_val))
for _key in ("LIGHTCURVELYNX_DATA_DIR", "SNCOSMO_DATA_DIR", "XDG_CONFIG_HOME"):
    Path(os.environ[_key]).mkdir(parents=True, exist_ok=True)
