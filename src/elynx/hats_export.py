"""Export a dataset as HATS catalogs, for LSDB (issue #39).

Two catalogs are written, split up by sky position:

- ``objects``: one row per object, from the HEAD tables, with a ``CLASS`` column;
- ``sources``: one row per observation, from the PHOT tables, with the object's ``RA``,
  ``DEC`` and ``CLASS`` added.

LSDB joins them by ``SNID`` so each object carries its light curve::

    import lsdb
    objects = lsdb.open_catalog("OUT/objects")
    sources = lsdb.open_catalog("OUT/sources")
    lc = objects.join_nested(sources, left_on="SNID", right_on="SNID", nested_column_name="lc")

Classes have different simulation-parameter columns; each object has empty values in the
columns of other classes. Needs the optional packages ``lsdb`` and ``hats-import``.
"""

from __future__ import annotations

import shutil
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

OBJECTS = "objects"
SOURCES = "sources"


def _class_dirs(root: Path, classes: Sequence[str] | None) -> dict[str, Path]:
    prefix = root.name + "_"
    found = {
        d.name[len(prefix) :]: d
        for d in sorted(root.iterdir())
        if d.is_dir() and d.name.startswith(prefix) and (d / "parquet").is_dir()
    }
    if classes:
        missing = sorted(set(classes) - set(found))
        if missing:
            raise ValueError(f"classes not in {root.name}: {', '.join(missing)}")
        found = {c: found[c] for c in classes}
    if not found:
        raise FileNotFoundError(f"no class folders with Parquet files in {root}")
    return found


def _unified_schema(files: list[Path], extra: dict[str, pa.DataType]) -> pa.Schema:
    schema = pa.unify_schemas(
        [pq.read_schema(f) for f in files], promote_options="permissive"
    ).remove_metadata()
    for name, typ in extra.items():
        if name not in schema.names:
            schema = schema.append(pa.field(name, typ))
    return schema


def _conform(table: pa.Table, schema: pa.Schema) -> pa.Table:
    cols = [
        table[f.name].cast(f.type)
        if f.name in table.column_names
        else pa.nulls(table.num_rows, f.type)
        for f in schema
    ]
    return pa.Table.from_arrays(cols, schema=schema)


def stage_tables(
    root: Path,
    staging: Path,
    *,
    classes: Sequence[str] | None = None,
    surveys: Sequence[str] | None = None,
    log: Callable[[str], None] | None = None,
) -> dict[str, list[Path]]:
    """Write object and observation tables with one shared layout, ready for HATS.

    Parameters
    ----------
    root : Path
        The dataset folder.
    staging : Path
        Folder for the staged Parquet files.
    classes : sequence of str, optional
        Classes to include (default: all).
    surveys : sequence of str, optional
        Surveys whose observations to include (default: all). Objects are kept either way.
    log : callable, optional
        Called with progress messages.

    Returns
    -------
    dict
        Staged file lists under ``"objects"`` and ``"sources"``.
    """
    dirs = _class_dirs(Path(root), classes)
    heads = {c: sorted((d / "parquet").glob("*_HEAD.parquet")) for c, d in dirs.items()}
    head_schema = _unified_schema([f for fs in heads.values() for f in fs], {"CLASS": pa.string()})
    phot_files = [
        Path(str(f).replace("_HEAD.parquet", "_PHOT.parquet")) for fs in heads.values() for f in fs
    ]
    phot_schema = _unified_schema(
        phot_files, {"RA": pa.float64(), "DEC": pa.float64(), "CLASS": pa.string()}
    )
    out: dict[str, list[Path]] = {OBJECTS: [], SOURCES: []}
    for kind in out:
        (staging / kind).mkdir(parents=True, exist_ok=True)
    keep = pa.array(list(surveys)) if surveys else None
    for cls, files in heads.items():
        n_obj = n_obs = 0
        for f in files:
            head = pq.read_table(f)
            head = head.append_column("CLASS", pa.array([cls] * head.num_rows, pa.string()))
            o = staging / OBJECTS / f.name
            pq.write_table(_conform(head, head_schema), o)
            out[OBJECTS].append(o)
            phot = pq.read_table(Path(str(f).replace("_HEAD.parquet", "_PHOT.parquet")))
            if keep is not None:
                phot = phot.filter(pc.is_in(phot["SURVEY"], value_set=keep))
            pos = head.select(["SNID", "RA", "DEC", "CLASS"])
            phot = phot.join(pos, "SNID", join_type="left outer")
            s = staging / SOURCES / f.name.replace("_HEAD", "_PHOT")
            pq.write_table(_conform(phot, phot_schema), s)
            out[SOURCES].append(s)
            n_obj += head.num_rows
            n_obs += phot.num_rows
        if log:
            log(f"  {cls}: {n_obj} objects, {n_obs} observations")
    for kind, schema in ((OBJECTS, head_schema), (SOURCES, phot_schema)):
        pq.write_table(schema.empty_table(), staging / f"{kind}_schema.parquet")
    return out


def export_hats(
    root: Path,
    out: Path,
    *,
    classes: Sequence[str] | None = None,
    surveys: Sequence[str] | None = None,
    jobs: int = 2,
    memory_per_job: str = "3GB",
    overwrite: bool = False,
    pictures: bool = True,
    log: Callable[[str], None] | None = None,
) -> dict[str, Path]:
    """Write a dataset as two HATS catalogs, ``objects`` and ``sources``.

    Parameters
    ----------
    root : Path
        The dataset folder.
    out : Path
        Output folder; the catalogs go in ``out/objects`` and ``out/sources``.
    classes : sequence of str, optional
        Classes to include (default: all).
    surveys : sequence of str, optional
        Surveys whose observations to include (default: all).
    jobs : int, optional
        Worker processes for the HATS import.
    memory_per_job : str, optional
        Memory limit of each worker, such as ``"3GB"``.
    overwrite : bool, optional
        Replace existing catalogs in ``out``.
    pictures : bool, optional
        Also write HATS's sky-coverage pictures and its summary pages (``README.md`` and
        ``index.html``, which contain the pictures). Very small catalogs can't be drawn.
    log : callable, optional
        Called with progress messages.

    Returns
    -------
    dict
        Paths of the ``objects`` and ``sources`` catalogs.
    """
    try:
        from dask.distributed import Client
        from hats_import.catalog.arguments import ImportArguments
        from hats_import.pipeline import pipeline_with_client
    except ImportError as err:  # pragma: no cover
        raise ImportError(
            "HATS export needs the optional packages lsdb and hats-import "
            "(conda install -c conda-forge lsdb hats-import, or pip install 'elynx[hats]')"
        ) from err

    root, out = Path(root), Path(out)
    for kind in (OBJECTS, SOURCES):
        if (out / kind).exists():
            if not overwrite:
                raise FileExistsError(f"{out / kind} exists; use overwrite=True to replace it")
            shutil.rmtree(out / kind)
    staging = out / "_staging"
    shutil.rmtree(staging, ignore_errors=True)
    if log:
        log(f"staging tables from {root.name}")
    files = stage_tables(root, staging, classes=classes, surveys=surveys, log=log)
    result: dict[str, Path] = {}
    extra: dict[str, Any] = {"hats_cols_default": "SNID,RA,DEC,CLASS"}
    with Client(
        n_workers=max(1, jobs),
        threads_per_worker=1,
        memory_limit=memory_per_job,
        local_directory=str(staging / "dask"),
        dashboard_address=":0",
    ) as client:
        for kind in (OBJECTS, SOURCES):
            if log:
                log(f"writing the {kind} catalog")
            args = ImportArguments(
                output_path=out,
                output_artifact_name=kind,
                input_file_list=[str(f) for f in files[kind]],
                file_reader="parquet",
                ra_column="RA",
                dec_column="DEC",
                catalog_type="object" if kind == OBJECTS else "source",
                sort_columns="SNID",
                use_schema_file=str(staging / f"{kind}_schema.parquet"),
                tmp_dir=staging / "tmp",
                resume=False,
                progress_bar=False,
                addl_hats_properties=extra,
                create_skymap_png=pictures,
                create_partition_info_png=pictures,
                create_summary_html=pictures,
                create_summary_md=pictures,
            )
            pipeline_with_client(args, client)
            result[kind] = out / kind
    shutil.rmtree(staging, ignore_errors=True)
    if log:
        log(f"done: {result[OBJECTS]} and {result[SOURCES]}")
    return result
