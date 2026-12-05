"""Sphinx configuration for the elynx documentation."""

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath("../src"))
sys.path.insert(0, os.path.abspath("../packages/elynx_data/src"))

project = "elynx"
author = "elynx contributors"
copyright = "2026"
# single source of the version: src/elynx/__init__.py
_init = (Path(__file__).parents[1] / "src" / "elynx" / "__init__.py").read_text()
release = version = re.search(r'__version__ = "([^"]+)"', _init).group(1)

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
    "sphinx.ext.viewcode",
    "sphinx.ext.mathjax",
    "sphinx_autodoc_typehints",
]
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
html_theme = "sphinx_rtd_theme"
html_static_path = ["_static"]
html_title = "elynx documentation"
autodoc_mock_imports = []
autodoc_member_order = "bysource"
exclude_patterns = ["_build", "README.md"]
