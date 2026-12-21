"""Puts the table of every run-file setting into the Configuration page.

The marker ``<!-- settings-table -->`` in a page is replaced, every time the docs are built, by
:func:`elynx.schema.markdown_table` (made from ``configs/schema.yaml``), so the table can't drift
from the settings the run builder and the checks use.
"""

from __future__ import annotations

from typing import Any

MARKER = "<!-- settings-table -->"


def _fill(app: Any, docname: str, source: list[str]) -> None:
    if MARKER in source[0]:
        from elynx import schema

        source[0] = source[0].replace(MARKER, schema.markdown_table())


def setup(app: Any) -> dict:
    """Register the hook."""
    app.connect("source-read", _fill)
    return {"parallel_read_safe": True}
