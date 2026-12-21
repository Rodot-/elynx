"""Sphinx configuration for the elynx documentation."""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("../src"))
sys.path.insert(0, os.path.abspath("../packages/elynx_data/src"))
# local extension: the settings tables on the model pages (docs/_ext/class_settings.py)
sys.path.insert(0, os.path.abspath("_ext"))

project = "elynx"
author = "elynx contributors"
copyright = "2026"
# single source of the version: src/elynx/__init__.py
_init = (Path(__file__).parents[1] / "src" / "elynx" / "__init__.py").read_text()
release = version = re.search(r'__version__ = "([^"]+)"', _init).group(1)

extensions = [
    "myst_nb",  # Markdown pages and the tutorial notebooks (includes the MyST parser)
    "sphinxcontrib.mermaid",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
    "class_settings",
    "settings_table",
]
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
# ```mermaid blocks are diagrams, as in JupyterLab and on GitHub
myst_fence_as_directive = ["mermaid"]
# The tutorials are stored with their outputs and are not run while building the docs (they
# need the input data); tests/test_tutorials.py runs them.
nb_execution_mode = "off"
source_suffix = {".rst": "restructuredtext", ".md": "myst-nb", ".ipynb": "myst-nb"}
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = "elynx documentation"
autodoc_mock_imports = []
autodoc_member_order = "bysource"
exclude_patterns = ["_build", "README.md", "tutorials/README.md", "**/.ipynb_checkpoints"]
