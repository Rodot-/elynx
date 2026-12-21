"""Explorer table exports (#154 part 3): chosen columns of the objects that pass a view's filters.

A table export is described by a *spec* (saved as ``view.json`` next to the files): ``dataset``
(path), ``view`` (dict), ``columns`` (list), ``include_faded`` and ``missing_empty`` (bools).

``view`` is the explorer's view (axes, filters with their states, new columns). The objects are
those the explorer shows: on the plot and passing its on and faded filters; with
``include_faded``, also those that only fail a faded filter (a ``FADED`` column says which). The
files go to a new folder, never into the dataset: one per format, plus ``view.json`` and
``README.md``. ``elynx export-table view.json -o DIR`` remakes them.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

#: Format -> (file name, rough bytes per cell, what it is).
FORMATS: dict[str, tuple[str, float, str]] = {
    "csv": ("table.csv", 12.0, "CSV text, one row per object"),
    "parquet": ("table.parquet", 6.0, "Parquet (pandas, pyarrow, polars, Spark)"),
    "fits": ("table.fits", 8.0, "FITS binary table (astropy, TOPCAT)"),
    "ecsv": ("table.ecsv", 13.0, "ECSV: CSV with column types (astropy)"),
}
#: Above this many cells (rows x columns) the page starts a recorded run instead of writing itself.
DIRECT_CELLS = 5_000_000
CHUNK = 100_000

Progress = Callable[[str, float], None]


def _view(ds: Any, view: dict) -> Any:
    from .viewdata import View

    return View(ds, view)


def masks(ds: Any, view: dict) -> tuple[np.ndarray, np.ndarray]:
    """``shown`` (on the plot, passing on and faded filters); ``faded`` (fails only faded ones)."""
    v = _view(ds, view)
    xs, ys = v.plotted(view.get("x", "SKY"), view.get("y"))
    base = v.mask("on") & np.isfinite(xs) & np.isfinite(ys)
    bright = v.mask("faded")
    return base & bright, base & ~bright


def frame(ds: Any, spec: dict) -> pd.DataFrame:
    """The table of a spec: one row per object, the chosen columns (``FADED`` if asked)."""
    from elynx_data.missing import is_missing

    view = spec.get("view") or {}
    v = _view(ds, view)
    shown, faded = masks(ds, view)
    rows = shown | faded if spec.get("include_faded") else shown
    known = {c["name"] for c in ds.columns()} | set(v.computed)
    cols = [c for c in spec.get("columns") or [] if c]
    unknown = [c for c in cols if c not in known]
    if unknown:
        raise ValueError(f"unknown columns: {', '.join(unknown)}")
    out = {}
    for c in cols:
        a = v.column(c)[rows]
        if a.dtype != object and spec.get("missing_empty") and c not in v.computed:
            a = np.where(is_missing(c, a.astype(float)), np.nan, a)
        out[c] = a
    t = pd.DataFrame(out)
    if spec.get("include_faded"):
        t["FADED"] = faded[rows]
    return t


def plan(ds: Any, spec: dict, out: Path, formats: list[str]) -> dict:
    """What an export would write: rows, size estimate, files it would replace, how it runs."""
    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        raise ValueError(f"choose formats from {', '.join(FORMATS)}")
    view = spec.get("view") or {}
    shown, faded = masks(ds, view)
    n_shown, n_faded = int(shown.sum()), int(faded.sum())
    rows = n_shown + (n_faded if spec.get("include_faded") else 0)
    ncol = len(spec.get("columns") or []) + (1 if spec.get("include_faded") else 0)
    total = len(ds.column("SNID"))
    warnings = []
    active = [
        f for f in view.get("filters") or [] if f.get("state", "on") != "off" and not f.get("auto")
    ]
    if not active:
        warnings.append(f"No filter of your own is on: this exports all {rows:,} objects shown.")
    if spec.get("include_faded") and n_faded:
        warnings.append(
            f"Including faded objects adds {n_faded:,} objects ({rows:,} instead of {n_shown:,})."
        )
    existing = [FORMATS[f][0] for f in formats if (out / FORMATS[f][0]).exists()]
    return {
        "rows": rows, "shown": n_shown, "faded": n_faded, "total": total, "columns": ncol,
        "cells": rows * ncol,
        "bytes": float(sum(rows * ncol * FORMATS[f][1] for f in formats)),
        "existing": existing, "warnings": warnings,
        "mode": "direct" if rows * ncol <= DIRECT_CELLS else "run",
    }  # fmt: skip


def describe_filter(f: dict) -> str:
    """A filter in words, as the explorer's chips show it."""
    if f.get("kind") == "missing":
        return f"missing({f.get('column')})"
    if f.get("kind") == "region":
        where = "sky" if f.get("x") == "SKY" else f"{f.get('x')}, {f.get('y') or '-'}"
        return f"{f.get('shape', 'box')}({where}, {f.get('id', '')})"
    if f.get("values"):
        return f"{f.get('column')} is " + " or ".join(str(v) for v in f["values"])
    parts = [f"≥ {f['min']}" for _ in [0] if f.get("min") is not None]
    parts += [f"≤ {f['max']}" for _ in [0] if f.get("max") is not None]
    return f"{f.get('column')} " + " and ".join(parts)


def readme(ds: Any, spec: dict, t: pd.DataFrame, formats: list[str]) -> str:
    """A plain-words description of the table: dataset, filters, new columns, files."""
    from .viewdata import describe

    view = spec.get("view") or {}
    lines = [
        "# Table exported from the elynx dashboard",
        "",
        f"- **Dataset:** `{spec.get('dataset')}`",
        f"- **Rows:** {len(t):,} objects; **columns:** {len(t.columns)}",
        "- **Files:** " + ", ".join(f"`{FORMATS[f][0]}`" for f in formats),
        "- **Missing values:** " + ("written as empty (NaN)" if spec.get("missing_empty")
                                   else "as stored (fillers such as -999 kept)"),
    ]  # fmt: skip
    filters = [f for f in view.get("filters") or [] if f.get("state", "on") != "off"]
    lines += ["", "## Filters", ""]
    lines += [f"- {describe_filter(f)} ({f.get('state', 'on')})" for f in filters] or ["- none"]
    if spec.get("include_faded"):
        lines.append("- objects that fail only faded filters are included, with `FADED` = true")
    if view.get("computed"):
        lines += ["", "## New columns", ""]
        lines += [f"- `{c['name']}` = {describe(c)}" for c in view["computed"]]
    lines += ["", "Remake it (add `-d OTHER_DATASET` for the same view of another dataset):", "",
              "```bash", "elynx export-table view.json -o NEW_FOLDER "
              + " ".join(f"-f {f}" for f in formats), "```", ""]  # fmt: skip
    return "\n".join(lines)


def write(
    ds: Any, spec: dict, out: Path, formats: list[str], overwrite: bool = False,
    progress: Progress | None = None,
) -> list[Path]:  # fmt: skip
    """Write the table in each format, plus ``view.json`` and ``README.md``.

    Parameters
    ----------
    ds : Dataset
    spec : dict
        See the module docstring.
    out : Path
        Folder (made if missing).
    formats : list of str
        Keys of :data:`FORMATS`.
    overwrite : bool
        Replace table files that are already there (otherwise FileExistsError).
    progress : callable, optional
        ``progress(step, fraction)`` with ``fraction`` of the whole export (0 to 1).

    Returns
    -------
    list of Path
        The files written.
    """
    out = Path(out)
    p = plan(ds, spec, out, formats)
    if p["existing"] and not overwrite:
        raise FileExistsError(f"{out} already has {', '.join(p['existing'])}")
    report = progress or (lambda step, f: None)
    report("reading columns", 0.0)
    t = frame(ds, spec)
    out.mkdir(parents=True, exist_ok=True)
    files = []
    n = len(formats)
    for i, f in enumerate(formats):
        path = out / FORMATS[f][0]
        tmp = path.with_name(path.name + ".part")

        def step(frac: float, i: int = i, f: str = f) -> None:
            report(f"writing {FORMATS[f][0]}", (i + frac) / n)

        step(0.0)
        if f == "csv":
            for k, start in enumerate(range(0, max(len(t), 1), CHUNK)):
                t.iloc[start : start + CHUNK].to_csv(tmp, index=False, mode="w" if k == 0 else "a",
                                                      header=k == 0)  # fmt: skip
                step(min(1.0, (start + CHUNK) / max(len(t), 1)))
        elif f == "parquet":
            import pyarrow as pa
            import pyarrow.parquet as pq

            schema = pa.Table.from_pandas(t.iloc[:0], preserve_index=False).schema
            with pq.ParquetWriter(tmp, schema) as w:
                for start in range(0, max(len(t), 1), CHUNK):
                    part = t.iloc[start : start + CHUNK]
                    w.write_table(pa.Table.from_pandas(part, schema=schema, preserve_index=False))
                    step(min(1.0, (start + CHUNK) / max(len(t), 1)))
        else:
            from astropy.table import Table

            tab = Table.from_pandas(t.astype({c: str for c in t.columns if t[c].dtype == object}))
            tab.write(tmp, format="fits" if f == "fits" else "ascii.ecsv", overwrite=True)
        tmp.replace(path)
        files.append(path)
    (out / "view.json").write_text(json.dumps({**spec, "formats": formats}, indent=1) + "\n")
    (out / "README.md").write_text(readme(ds, spec, t, formats))
    report("done", 1.0)
    return [*files, out / "view.json", out / "README.md"]
