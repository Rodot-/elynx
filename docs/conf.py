"""Sphinx configuration for the elynx documentation."""

import os
import sys

sys.path.insert(0, os.path.abspath("../src"))

project = "elynx"
author = "elynx contributors"
copyright = "2026"
release = "0.1.0"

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
