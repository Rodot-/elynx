#!/usr/bin/env python
"""Convert elynx datasets into one Parquet file that SELDON can read.

SELDON (https://github.com/skai-institute/seldon) reads light curves with
``FlexibleLightCurveDataLoader(mode="parquet")`` (``TAE/datasets/lightcurve_dataloader2.py``).
It wants one row per object, with the points as lists:

- ``SNID``: object ID (int64).
- ``ELASTICC_class``: the simulated model, e.g. ``SNIa-SALT3``. SELDON maps it to its own class
  names (ELAsTiCC names) and keeps other names as they are.
- ``REDSHIFT_FINAL`` and ``REDSHIFT_FINAL_ERR``: the redshift given to the classifier (host
  spec-z if there is one, else photo-z) and its error.
- ``MJD``: list of observation times [days].
- ``FLUXCAL`` and ``FLUXCALERR``: lists of fluxes and errors (zero point 27.5).
- ``BAND``: list of band names.
- ``PHOTFLAG``: list of flags: 4096 detection, 2048 first detection, 1024 saturated (the bits
  SELDON reads).

Extra columns that SELDON ignores: ``class`` (an ``elynx_data`` class map label), ``MODEL``,
``DATASET`` and ``SURVEY`` (list, one survey per point).

Bands. SELDON turns band names into numbers with a band index map. It lower-cases the names
first: only one-letter names up to commit ``4d4b907``, every name from ``575c4d6`` on. Its
default ("legacy") map knows ``ugrizy``, Roman (``F062`` ... ``F213``) and JWST NIRCam names in
upper case, so with SELDON ``575c4d6`` plain Roman and JWST names only work with a map in lower
case, such as the ``sncosmo`` map of ``ModularSELDON.yaml``. Two choices:

- ``--band-names plain`` (default): the names as they are (``g``, ``F062``, ...). Works with
  SELDON's default map, but two surveys with the same band letter would share one number, so
  this is refused unless ``--allow-shared-bands``; names outside the default map are refused.
- ``--band-names survey``: ``SURVEY_band`` (``LSST_g``, ``ZTF_g``, ``MUA001_b1``, ...). A band
  index map is written next to the file (``<output>.bands.json``); give it to SELDON as
  ``band_index_map``. The numbers follow sorted name order, as SELDON's
  ``BandIndexMap(mode="strings", strings=[...])`` does; the map also holds every name in lower
  case, with the same number, for SELDON versions that lower-case all names. For a full
  training config with a filter curve per band, use ``scripts/make_seldon_config.py``.

Examples::

    # LSST only, SELDON's default band map (like ELAsTiCC)
    python scripts/to_seldon_parquet.py ELYNX_TRAIN_03_dev -o t03dev_lsst.parquet

    # every survey, one number per survey and band
    python scripts/to_seldon_parquet.py ELYNX_TRAIN_03_dev -o t03dev_all.parquet --surveys all \\
        --band-names survey

The file is written one dataset chunk at a time, so memory stays at about one chunk.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

# SELDON's default band index map (``legacy_band_index_map`` in TAE/datasets/bandpasses.py and
# BAND_IDX_MAP in TAE/datasets/utils.py, skai-institute/seldon 4d4b907, BSD-3-Clause).
SELDON_BANDS = {
    "g": 0, "r": 1, "i": 2, "z": 3, "y": 4, "u": 5,
    "F062": 6, "F087": 7, "F106": 8, "F129": 9, "F146": 10, "F158": 11, "F184": 12, "F213": 13,
    "F070W": 14, "F090W": 15, "F115W": 16, "F140M": 17, "F150W": 18, "F150W2": 19, "F162M": 20,
    "F164N": 21, "F182M": 22, "F187N": 23, "F200W": 24, "F210M": 25, "F212N": 26, "F250M": 27,
    "F277W": 28, "F300M": 29, "F322W2": 30, "F323N": 31, "F335M": 32, "F356W": 33, "F360M": 34,
    "F405N": 35, "F410M": 36, "F430M": 37, "F444W": 38, "F460M": 39, "F466N": 40, "F470N": 41,
    "F480M": 42,
}  # fmt: skip

POINT_COLUMNS = ["SNID", "MJD", "BAND", "SURVEY", "FLUXCAL", "FLUXCALERR", "PHOTFLAG"]
HEAD_COLUMNS = ["SNID", "SIM_CLASSID", "REDSHIFT_FINAL", "REDSHIFT_FINAL_ERR"]


def seldon_key(name: str) -> str:
    """The name SELDON looks up in its band map (one-letter names are lower-cased)."""
    return name.lower() if len(name) == 1 else name


def band_name(survey: str, band: str, mode: str) -> str:
    """Band name written to the file."""
    return band if mode == "plain" else f"{survey}_{band}"


def check_plain_bands(pairs: set[tuple[str, str]], allow_shared: bool) -> None:
    """Refuse plain band names that SELDON's default map can't tell apart or doesn't know."""
    unknown = sorted(f"{s}:{b}" for s, b in pairs if seldon_key(b) not in SELDON_BANDS)
    if unknown:
        raise SystemExit(
            f"these bands are not in SELDON's default band map: {', '.join(unknown)}.\n"
            "Use --band-names survey (writes a band map to give SELDON), or leave those "
            "surveys out."
        )
    if not allow_shared:
        by_key: dict[str, set[str]] = {}
        for s, b in pairs:
            by_key.setdefault(seldon_key(b), set()).add(s)
        shared = {k: sorted(v) for k, v in by_key.items() if len(v) > 1}
        if shared:
            text = "; ".join(f"{k}: {', '.join(v)}" for k, v in sorted(shared.items()))
            raise SystemExit(
                f"with plain band names these surveys would share band numbers ({text}).\n"
                "Use --band-names survey, choose one survey per band with --surveys, or pass "
                "--allow-shared-bands."
            )


def list_array(offsets: np.ndarray, values: np.ndarray, typ: pa.DataType) -> pa.Array:
    return pa.ListArray.from_arrays(pa.array(offsets, pa.int32()), pa.array(values, typ))


def convert_chunk(
    head_file: Path,
    phot_file: Path,
    model: str,
    dataset: str,
    surveys: list[str] | None,
    mode: str,
    label,
    limit: int | None,
) -> tuple[pa.Table | None, set[tuple[str, str]]]:
    """One chunk (HEAD + PHOT files) -> one table with a row per object."""
    have = set(pq.read_schema(head_file).names)
    head = pq.read_table(head_file, columns=[c for c in HEAD_COLUMNS if c in have]).to_pandas()
    head["SNID"] = head["SNID"].astype(np.int64)
    if limit is not None:
        head = head.iloc[:limit]
    # PHOT files may store SNID as text: filter with values of the file's own type
    snid_type = pq.read_schema(phot_file).field("SNID").type
    flt = pc.field("SNID").isin(pa.array(head["SNID"].to_numpy()).cast(snid_type))
    if surveys is not None:
        flt = flt & pc.field("SURVEY").isin(pa.array(surveys))
    ph = pq.read_table(phot_file, columns=POINT_COLUMNS, filters=flt).to_pandas()
    if ph.empty:
        return None, set()
    ph["SNID"] = ph["SNID"].astype(np.int64)
    ph = ph.sort_values(["SNID", "MJD"], kind="stable")
    pairs = set(zip(ph["SURVEY"], ph["BAND"], strict=True))
    snid = ph["SNID"].to_numpy()
    ids, start = np.unique(snid, return_index=True)
    offsets = np.append(start, len(snid))
    h = head.set_index("SNID").loc[ids]
    names = [band_name(s, b, mode) for s, b in zip(ph["SURVEY"], ph["BAND"], strict=True)]
    cid = h["SIM_CLASSID"].to_numpy() if "SIM_CLASSID" in h else np.zeros(len(ids), int)
    cls = [label(model, int(c)) for c in cid]
    nan = np.full(len(ids), np.nan)
    table = pa.table(
        {
            "SNID": pa.array(ids, pa.int64()),
            "ELASTICC_class": pa.array([model] * len(ids), pa.string()),
            "class": pa.array(cls, pa.string()),
            "MODEL": pa.array([model] * len(ids), pa.string()),
            "DATASET": pa.array([dataset] * len(ids), pa.string()),
            "REDSHIFT_FINAL": pa.array(h.get("REDSHIFT_FINAL", nan), pa.float64()),
            "REDSHIFT_FINAL_ERR": pa.array(h.get("REDSHIFT_FINAL_ERR", nan), pa.float64()),
            "MJD": list_array(offsets, ph["MJD"].to_numpy(np.float64), pa.float64()),
            "FLUXCAL": list_array(offsets, ph["FLUXCAL"].to_numpy(np.float64), pa.float64()),
            "FLUXCALERR": list_array(offsets, ph["FLUXCALERR"].to_numpy(np.float64), pa.float64()),
            "BAND": list_array(offsets, np.array(names, dtype=object), pa.string()),
            "PHOTFLAG": list_array(offsets, ph["PHOTFLAG"].to_numpy(np.int64), pa.int64()),
            "SURVEY": list_array(offsets, ph["SURVEY"].to_numpy(object), pa.string()),
        }
    )
    return table, pairs


class Labeler:
    """Class map label of a (model, class ID); None if the map drops it or without elynx_data."""

    def __init__(self, class_map: str):
        try:
            from elynx_data.classmap import ClassMap

            self.cm = ClassMap.load(class_map)
        except ImportError:
            self.cm = None
        self.cache: dict[tuple[str, int], str | None] = {}

    def __call__(self, model: str, classid: int) -> str | None:
        key = (model, classid)
        if key not in self.cache:
            if self.cm is None:
                self.cache[key] = None
            else:
                import pandas as pd

                i = int(
                    self.cm.assign(pd.DataFrame({"MODEL": [model], "SIM_CLASSID": [classid]}))[0]
                )
                labels = self.cm.labels or []
                self.cache[key] = labels[i] if 0 <= i < len(labels) else None
        return self.cache[key]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Convert elynx datasets into a Parquet file for SELDON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split("Examples::")[1] if __doc__ else None,
    )
    ap.add_argument("datasets", nargs="+", help="dataset folders (or names in $ELYNX_OUTPUT_DIR)")
    ap.add_argument("-o", "--output", required=True, help="Parquet file to write")
    ap.add_argument(
        "--surveys",
        default="LSST",
        help="comma-separated survey labels, or 'all' (default: LSST)",
    )
    ap.add_argument("--band-names", choices=["plain", "survey"], default="plain")
    ap.add_argument(
        "--allow-shared-bands",
        action="store_true",
        help="with plain names, let surveys share band numbers (e.g. LSST g and ZTF g)",
    )
    ap.add_argument("--models", help="comma-separated model names (wildcards * ?); default: all")
    ap.add_argument(
        "--class-map", default="broad", help="elynx_data class map for the 'class' column"
    )
    ap.add_argument(
        "--max-per-chunk", type=int, help="at most this many objects per chunk (tests)"
    )
    ap.add_argument("--overwrite", action="store_true")
    a = ap.parse_args(argv)

    from elynx_data.catalog import _dataset_name, _model_folders, find_dataset

    out = Path(a.output)
    if out.exists() and not a.overwrite:
        raise SystemExit(f"{out} exists (use --overwrite)")
    surveys = (
        None if a.surveys.lower() == "all" else [s.strip().upper() for s in a.surveys.split(",")]
    )
    patterns = [p.strip() for p in a.models.split(",")] if a.models else None

    jobs = []
    for d in a.datasets:
        ddir = find_dataset(d)
        name = _dataset_name(ddir)
        for model, folder in _model_folders(ddir, name).items():
            if patterns and not any(fnmatch.fnmatchcase(model, p) for p in patterns):
                continue
            for hf in sorted((folder / "parquet").glob("*_HEAD.parquet")):
                pf = hf.with_name(hf.name.replace("_HEAD.parquet", "_PHOT.parquet"))
                jobs.append((name, model, hf, pf))
    if not jobs:
        raise SystemExit("no model folders found")
    label = Labeler(a.class_map)

    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.name + ".part")
    writer = None
    all_pairs: set[tuple[str, str]] = set()
    n_obj = n_pts = 0
    try:
        for i, (name, model, hf, pf) in enumerate(jobs):
            table, pairs = convert_chunk(
                hf, pf, model, name, surveys, a.band_names, label, a.max_per_chunk
            )
            if table is None:
                continue
            if a.band_names == "plain":
                check_plain_bands(all_pairs | pairs, a.allow_shared_bands)
            all_pairs |= pairs
            if writer is None:
                meta = {
                    b"elynx.seldon": json.dumps(
                        {
                            "datasets": a.datasets,
                            "surveys": surveys or "all",
                            "band_names": a.band_names,
                            "class_map": a.class_map,
                        }
                    ).encode()
                }
                writer = pq.ParquetWriter(
                    tmp, table.schema.with_metadata(meta), compression="zstd"
                )
            writer.write_table(table)
            n_obj += table.num_rows
            n_pts += int(pc.sum(pc.list_value_length(table["MJD"])).as_py())
            print(f"  [{i + 1}/{len(jobs)}] {name} {model} {hf.name[: -len('_HEAD.parquet')]}: "
                  f"{table.num_rows} objects", file=sys.stderr, flush=True)  # fmt: skip
    finally:
        if writer is not None:
            writer.close()
    if writer is None:
        raise SystemExit("no points found for these surveys")
    tmp.replace(out)
    if a.band_names == "survey":
        names = sorted({band_name(s, b, "survey") for s, b in all_pairs})
        bmap = out.with_name(out.name + ".bands.json")
        index = {n: k for k, n in enumerate(names)}
        # newer SELDON (575c4d6) looks every band name up lower-cased: add lower-case names
        index.update({n.lower(): k for n, k in list(index.items()) if n.lower() not in index})
        bmap.write_text(json.dumps({"band_index_map": index, "strings": names}, indent=1) + "\n")
        print(f"band index map: {bmap} ({len(names)} bands)", file=sys.stderr)
    print(f"wrote {out}: {n_obj} objects, {n_pts} points", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
