"""LSST alerts and DIA tables in ELAsTiCC's format, so alert brokers can be tested on elynx data.

:func:`write_alerts` reads a finished dataset's Parquet files (it changes nothing in the dataset)
and writes, for the LSST points only::

    manifest.json                 settings, counts, schema version
    DiaObject/<file>.parquet      one row per object with at least one LSST detection
    DiaSource/<file>.parquet      every LSST detection (PHOTFLAG bit 4096)
    DiaForcedSource/<file>.parquet  every LSST observation of those objects, detected or not
    Truth/<file>.parquet          true class, redshift and peak time (kept apart, as in ELAsTiCC)
    alerts/<night>.avro           one alert per LSST detection, in time order, one file per night

An alert follows ELAsTiCC's ``elasticc.v0_9_1`` schema (LSSTDESC/elasticc, ``alert_schema/``,
commit ``ec76c93``): the new detection (``diaSource``), the object's detections and forced
photometry in the ``history_days`` before it (``prvDiaSources``, ``prvDiaForcedSources``) and the
object (``diaObject``). The schema is written out in :func:`alert_schema` (ELAsTiCC's files have no
license, so they are not copied).

- **IDs:** ``diaObjectId`` is the SNID; a point's ``diaSourceId`` / ``diaForcedSourceId`` is
  ``SNID * 100000 + k``, where k counts the object's LSST observations in time order; ``alertId``
  is the detection's ``diaSourceId``.
- **Flux:** ``psFlux`` and ``psFluxErr`` are FLUXCAL (zero point 27.5, as in the dataset) or, with
  ``flux_unit="nJy"``, nanojanskys (1 FLUXCAL = 10**(0.4 * (31.4 - 27.5)) = 36.3 nJy).
- **Night:** an alert's night is ``floor(MJD - 0.5)``, the MJD at the noon (UTC) before it, so
  one Chilean night stays in one file.
- **Missing values:** the dataset's placeholders (-9 for no spec-z, -999 for no host magnitude,
  NaN) become nulls. Fields elynx doesn't simulate (host shape and size, photo-z quantiles, a
  second host) are null.
- **Positions:** a detection's ``ra``/``decl`` are the object's position (no astrometric scatter).
"""

from __future__ import annotations

import json
import math
import shutil
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from elynx_data.catalog import _dataset_name, _model_folders, find_dataset

SCHEMA_VERSION = "elasticc.v0_9_1"
SCHEMA_SOURCE = "LSSTDESC/elasticc alert_schema/elasticc.v0_9_1.*.avsc, commit ec76c93"
SURVEY = "LSST"
DETECTED = 4096  # PHOTFLAG bit: detection
ID_STRIDE = 100_000  # point IDs are SNID * ID_STRIDE + k
FLUXCAL_TO_NJY = 10 ** (0.4 * (31.4 - 27.5))
TABLES = ("DiaObject", "DiaSource", "DiaForcedSource", "Truth")
HOST_BANDS = ("u", "g", "r", "i", "z", "Y")
_Q = ("000", "010", "020", "030", "040", "050", "060", "070", "080", "090", "100")

_HEAD_COLUMNS = [
    "SNID", "RA", "DEC", "MWEBV", "MWEBV_ERR", "REDSHIFT_FINAL", "REDSHIFT_FINAL_ERR",
    "REDSHIFT_HELIO", "HOSTGAL_RA", "HOSTGAL_DEC", "HOSTGAL_SNSEP", "HOSTGAL_PHOTOZ",
    "HOSTGAL_PHOTOZ_ERR", "HOSTGAL_SPECZ", "HOSTGAL_SPECZ_ERR",
    *[f"HOSTGAL_MAG_{b}" for b in HOST_BANDS], *[f"HOSTGAL_MAGERR_{b}" for b in HOST_BANDS],
    "SIM_CLASSID", "SIM_TYPE_INDEX", "SIM_TYPE_NAME", "SIM_REDSHIFT_CMB", "SIM_PEAKMJD",
]  # fmt: skip
_PHOT_COLUMNS = ["SNID", "MJD", "BAND", "SURVEY", "PHOTFLAG", "FLUXCAL", "FLUXCALERR"]


def _diaobject_fields() -> list[tuple[str, str]]:
    """(name, type) of every diaObject field after the ID, in the schema's order."""
    out = [("simVersion", "string"), ("ra", "double"), ("decl", "double")]
    out += [(n, "float") for n in ("mwebv", "mwebv_err", "z_final", "z_final_err")]
    for host in ("hostgal", "hostgal2"):
        names = ["ellipticity", "sqradius", "zspec", "zspec_err", "zphot", "zphot_err"]
        names += [f"zphot_q{q}" for q in _Q] + [f"mag_{b}" for b in HOST_BANDS]
        out += [(f"{host}_{n}", "float") for n in names]
        out += [(f"{host}_ra", "float"), (f"{host}_dec", "float"), (f"{host}_snsep", "float")]
        out += [(f"{host}_magerr_{b}", "float") for b in HOST_BANDS]
    return out


def alert_schema() -> dict[str, Any]:
    """ELAsTiCC's ``elasticc.v0_9_1.alert`` Avro schema, with the records it uses written inline.

    Returns
    -------
    dict
        The schema, ready for ``fastavro.parse_schema``.
    """
    ns = SCHEMA_VERSION
    source = {
        "namespace": ns,
        "name": "diaSource",
        "type": "record",
        "fields": [
            {"name": "diaSourceId", "type": "long"},
            {"name": "diaObjectId", "type": ["null", "long"], "default": None},
            {"name": "midPointTai", "type": "double"},
            {"name": "filterName", "type": "string"},
            {"name": "ra", "type": "double"},
            {"name": "decl", "type": "double"},
            {"name": "psFlux", "type": "float"},
            {"name": "psFluxErr", "type": "float"},
            {"name": "snr", "type": "float"},
        ],
    }
    forced = {
        "namespace": ns,
        "name": "diaForcedSource",
        "type": "record",
        "fields": [
            {"name": "diaForcedSourceId", "type": "long"},
            {"name": "diaObjectId", "type": "long"},
            {"name": "midPointTai", "type": "double"},
            {"name": "filterName", "type": "string"},
            {"name": "psFlux", "type": "float"},
            {"name": "psFluxErr", "type": "float"},
        ],
    }
    obj_fields: list[dict[str, Any]] = [{"name": "diaObjectId", "type": "long"}]
    for name, typ in _diaobject_fields():
        if name in ("ra", "decl"):
            obj_fields.append({"name": name, "type": typ})
        else:
            obj_fields.append({"name": name, "type": ["null", typ], "default": None})
    obj = {"namespace": ns, "name": "diaObject", "type": "record", "fields": obj_fields}
    return {
        "namespace": ns,
        "type": "record",
        "name": "alert",
        "doc": "sample avro alert schema v4.1",
        "fields": [
            {"name": "alertId", "type": "long", "doc": "unique alert identifer"},
            {"name": "diaSource", "type": source},
            {
                "name": "prvDiaSources",
                "type": ["null", {"type": "array", "items": f"{ns}.diaSource"}],
                "default": None,
            },
            {
                "name": "prvDiaForcedSources",
                "type": ["null", {"type": "array", "items": forced}],
                "default": None,
            },
            {"name": "diaObject", "type": ["null", obj], "default": None},
        ],
    }


def _value(x: Any) -> float | None:
    """A float, or None for NaN and the dataset's placeholders (-9, -99, -999)."""
    if x is None:
        return None
    v = float(x)
    if math.isnan(v) or v <= -9.0:
        return None
    return v


def _object_records(head: pd.DataFrame, sim_version: str) -> list[dict[str, Any]]:
    """One diaObject record per HEAD row."""
    names = [n for n, _ in _diaobject_fields()]
    src = {
        "mwebv": "MWEBV", "mwebv_err": "MWEBV_ERR", "z_final": "REDSHIFT_FINAL",
        "z_final_err": "REDSHIFT_FINAL_ERR", "hostgal_zspec": "HOSTGAL_SPECZ",
        "hostgal_zspec_err": "HOSTGAL_SPECZ_ERR", "hostgal_zphot": "HOSTGAL_PHOTOZ",
        "hostgal_zphot_err": "HOSTGAL_PHOTOZ_ERR", "hostgal_ra": "HOSTGAL_RA",
        "hostgal_dec": "HOSTGAL_DEC", "hostgal_snsep": "HOSTGAL_SNSEP",
        **{f"hostgal_mag_{b}": f"HOSTGAL_MAG_{b}" for b in HOST_BANDS},
        **{f"hostgal_magerr_{b}": f"HOSTGAL_MAGERR_{b}" for b in HOST_BANDS},
    }  # fmt: skip
    cols = {n: head[c].to_numpy() for n, c in src.items() if c in head.columns}
    out = []
    for i in range(len(head)):
        rec: dict[str, Any] = dict.fromkeys(names)
        rec["diaObjectId"] = int(head["SNID"].iat[i])
        rec["simVersion"] = sim_version
        rec["ra"] = float(head["RA"].iat[i])
        rec["decl"] = float(head["DEC"].iat[i])
        for n, v in cols.items():
            rec[n] = _value(v[i])
        out.append(rec)
    return out


def _lsst_points(phot_file: Path, flux_scale: float) -> pd.DataFrame:
    """The LSST rows of one PHOT file, in (SNID, MJD) order, with point IDs and scaled flux."""
    t = pq.read_table(phot_file, columns=_PHOT_COLUMNS)
    t = t.filter(pc.equal(t["SURVEY"], SURVEY)).drop(["SURVEY"])
    p = t.to_pandas()
    p["SNID"] = p["SNID"].astype("int64")
    p = p.sort_values(["SNID", "MJD"], kind="stable").reset_index(drop=True)
    k = p.groupby("SNID", sort=False).cumcount().to_numpy()
    if len(k) and k.max() >= ID_STRIDE:
        raise ValueError(f"{phot_file.name}: an object has more than {ID_STRIDE} LSST points")
    p["pointId"] = p["SNID"].to_numpy() * ID_STRIDE + k
    p["psFlux"] = (p["FLUXCAL"].to_numpy() * flux_scale).astype("float32")
    p["psFluxErr"] = (p["FLUXCALERR"].to_numpy() * flux_scale).astype("float32")
    p["detected"] = (p["PHOTFLAG"].to_numpy() & DETECTED) > 0
    return p


def _write_table(folder: Path, name: str, df: pd.DataFrame) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    pq.write_table(pa.Table.from_pandas(df, preserve_index=False), folder / f"{name}.parquet")


def _append_alerts(alert_dir: Path, by_night: dict[int, list[dict]], parsed: Any) -> None:
    """Append each night's alerts to ``alerts/<night>.avro`` (created when missing)."""
    import fastavro

    alert_dir.mkdir(parents=True, exist_ok=True)
    for night, recs in by_night.items():
        path = alert_dir / f"{night}.avro"
        if path.exists():
            with open(path, "a+b") as fh:
                fastavro.writer(fh, parsed, recs, codec="deflate")
        else:
            with open(path, "wb") as fh:
                fastavro.writer(fh, parsed, recs, codec="deflate")


def _sort_night(path: Path, parsed: Any) -> None:
    """Rewrite one night file with its alerts in time order (then alertId)."""
    import fastavro

    with open(path, "rb") as fh:
        recs: list[dict[str, Any]] = list(fastavro.reader(fh))  # type: ignore[arg-type]
    recs.sort(key=lambda r: (r["diaSource"]["midPointTai"], r["alertId"]))
    tmp = path.with_suffix(".avro.tmp")
    with open(tmp, "wb") as fh:
        fastavro.writer(fh, parsed, recs, codec="deflate")
    tmp.replace(path)


def write_alerts(
    dataset: str | Path,
    out: str | Path,
    *,
    classes: Iterable[str] | None = None,
    flux_unit: str = "fluxcal",
    history_days: float = 365.0,
    alerts: bool = True,
    overwrite: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """Write LSST alerts and DIA tables for one dataset (see the module docstring).

    Parameters
    ----------
    dataset : str or Path
        A dataset folder (or a path :func:`~elynx_data.catalog.find_dataset` accepts).
    out : str or Path
        Output folder; must be empty or missing unless ``overwrite``.
    classes : iterable of str, optional
        Classes (model folder names) to include; default all.
    flux_unit : {"fluxcal", "nJy"}
        Unit of ``psFlux`` and ``psFluxErr``.
    history_days : float
        Days of earlier detections and forced photometry in each alert.
    alerts : bool
        Write the Avro alerts; ``False`` writes only the tables.
    overwrite : bool
        Replace the output folders this function writes (``alerts/``, the table folders and
        ``manifest.json``); other files in ``out`` are left alone.
    progress : callable, optional
        Called with a short message after each file.

    Returns
    -------
    dict
        The manifest (also written to ``out/manifest.json``).
    """
    import fastavro

    if flux_unit not in ("fluxcal", "nJy"):
        raise ValueError(f"flux_unit must be 'fluxcal' or 'nJy', not {flux_unit!r}")
    if history_days < 0:
        raise ValueError("history_days must be >= 0")
    ddir = find_dataset(dataset)
    name = _dataset_name(ddir)
    folders = _model_folders(ddir, name)
    if classes is not None:
        want = list(classes)
        missing = sorted(set(want) - set(folders))
        if missing:
            raise ValueError(f"classes not in {name}: {', '.join(missing)}")
        folders = {m: folders[m] for m in want}
    out = Path(out)
    ours = [out / "alerts", *(out / t for t in TABLES), out / "manifest.json"]
    if any(p.exists() for p in ours):
        if not overwrite:
            raise FileExistsError(f"{out} already has alert output; use overwrite=True")
        for p in ours:
            if p.is_dir():
                shutil.rmtree(p)
            elif p.exists():
                p.unlink()
    out.mkdir(parents=True, exist_ok=True)

    scale = FLUXCAL_TO_NJY if flux_unit == "nJy" else 1.0
    parsed = fastavro.parse_schema(alert_schema())
    sim_version = name
    counts: dict[str, int] = defaultdict(int)
    nights: set[int] = set()

    for model, folder in folders.items():
        for head_file in sorted((folder / "parquet").glob("*_HEAD.parquet")):
            phot_file = head_file.with_name(head_file.name.replace("_HEAD", "_PHOT"))
            have = set(pq.read_schema(head_file).names)
            head = pq.read_table(head_file, columns=[c for c in _HEAD_COLUMNS if c in have])
            head_df = head.to_pandas()
            head_df["SNID"] = head_df["SNID"].astype("int64")
            pts = _lsst_points(phot_file, scale)
            detected_ids = np.unique(pts.loc[pts["detected"], "SNID"].to_numpy())
            head_df = head_df[head_df["SNID"].isin(detected_ids)].reset_index(drop=True)
            pts = pts[pts["SNID"].isin(detected_ids)].reset_index(drop=True)
            stem = head_file.name.replace("_HEAD.parquet", "")
            if head_df.empty:
                continue

            objs = _object_records(head_df, sim_version)
            obj_df = pd.DataFrame(objs)
            _write_table(out / "DiaObject", stem, obj_df)
            truth = pd.DataFrame({"diaObjectId": head_df["SNID"], "dataset": name, "model": model})
            for c, n in [
                ("SIM_CLASSID", "classId"), ("SIM_TYPE_INDEX", "gentype"),
                ("SIM_TYPE_NAME", "typeName"), ("SIM_REDSHIFT_CMB", "zCMB"),
                ("REDSHIFT_HELIO", "zHelio"), ("SIM_PEAKMJD", "peakMjd"),
            ]:  # fmt: skip
                if c in head_df.columns:
                    truth[n] = head_df[c].to_numpy()
            _write_table(out / "Truth", stem, truth)

            ra = dict(zip(head_df["SNID"], head_df["RA"].astype(float), strict=True))
            dec = dict(zip(head_df["SNID"], head_df["DEC"].astype(float), strict=True))
            forced = pd.DataFrame({
                "diaForcedSourceId": pts["pointId"], "diaObjectId": pts["SNID"],
                "midPointTai": pts["MJD"], "filterName": pts["BAND"],
                "psFlux": pts["psFlux"], "psFluxErr": pts["psFluxErr"],
            })  # fmt: skip
            _write_table(out / "DiaForcedSource", stem, forced)
            det = pts[pts["detected"]]
            err = det["psFluxErr"].to_numpy()
            sources = pd.DataFrame({
                "diaSourceId": det["pointId"], "diaObjectId": det["SNID"],
                "midPointTai": det["MJD"], "filterName": det["BAND"],
                "ra": det["SNID"].map(ra).to_numpy(), "decl": det["SNID"].map(dec).to_numpy(),
                "psFlux": det["psFlux"], "psFluxErr": det["psFluxErr"],
                "snr": (det["psFlux"].to_numpy() / np.where(err > 0, err, np.nan)).astype(
                    "float32"
                ),
            })  # fmt: skip
            _write_table(out / "DiaSource", stem, sources)
            counts["objects"] += len(obj_df)
            counts["sources"] += len(sources)
            counts["forced_sources"] += len(forced)

            if alerts:
                by_night = _shard_alerts(pts, sources, objs, history_days, counts)
                nights.update(by_night)
                _append_alerts(out / "alerts", by_night, parsed)
            if progress is not None:
                progress(f"{model}: {stem}")

    if alerts:
        for night in sorted(nights):
            _sort_night(out / "alerts" / f"{night}.avro", parsed)
    manifest = {
        "dataset": name,
        "dataset_path": str(ddir),
        "schema": SCHEMA_VERSION,
        "schema_source": SCHEMA_SOURCE,
        "survey": SURVEY,
        "flux_unit": flux_unit,
        "history_days": history_days,
        "classes": list(folders),
        "alerts": alerts,
        "nights": len(nights),
        "counts": dict(counts),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def _shard_alerts(
    pts: pd.DataFrame,
    sources: pd.DataFrame,
    objs: list[dict[str, Any]],
    history_days: float,
    counts: dict[str, int],
) -> dict[int, list[dict[str, Any]]]:
    """Alerts of one shard, grouped by night. Each point's record is built once and shared."""
    obj_by_id = {o["diaObjectId"]: o for o in objs}
    src_recs = sources.to_dict("records")
    for r in src_recs:
        r["diaSourceId"] = int(r["diaSourceId"])
        r["diaObjectId"] = int(r["diaObjectId"])
    forced_recs = [
        {
            "diaForcedSourceId": int(i),
            "diaObjectId": int(o),
            "midPointTai": float(t),
            "filterName": str(b),
            "psFlux": float(f),
            "psFluxErr": float(e),
        }  # fmt: skip
        for i, o, t, b, f, e in zip(
            pts["pointId"],
            pts["SNID"],
            pts["MJD"],
            pts["BAND"],
            pts["psFlux"],
            pts["psFluxErr"],
            strict=True,
        )  # fmt: skip
    ]
    by_night: dict[int, list[dict[str, Any]]] = defaultdict(list)
    snid = pts["SNID"].to_numpy()
    starts = np.flatnonzero(np.r_[True, snid[1:] != snid[:-1]])
    ends = np.r_[starts[1:], len(snid)]
    s_snid = sources["diaObjectId"].to_numpy()
    s_start = np.searchsorted(s_snid, snid[starts], side="left")
    s_end = np.searchsorted(s_snid, snid[starts], side="right")
    for a, b, sa, sb in zip(starts, ends, s_start, s_end, strict=True):
        mjd = pts["MJD"].to_numpy()[a:b]
        f_obj = forced_recs[a:b]
        s_obj = src_recs[sa:sb]
        s_mjd = np.array([r["midPointTai"] for r in s_obj])
        obj = obj_by_id[int(snid[a])]
        lo_f = np.searchsorted(mjd, s_mjd - history_days, side="left")
        hi_f = np.searchsorted(mjd, s_mjd, side="left")
        lo_s = np.searchsorted(s_mjd, s_mjd - history_days, side="left")
        hi_s = np.searchsorted(s_mjd, s_mjd, side="left")
        for j, rec in enumerate(s_obj):
            alert = {
                "alertId": rec["diaSourceId"],
                "diaSource": rec,
                "prvDiaSources": s_obj[lo_s[j] : hi_s[j]],
                "prvDiaForcedSources": f_obj[lo_f[j] : hi_f[j]],
                "diaObject": obj,
            }
            by_night[math.floor(rec["midPointTai"] - 0.5)].append(alert)
            counts["alerts"] += 1
            counts["history_sources"] += int(hi_s[j] - lo_s[j])
            counts["history_forced_sources"] += int(hi_f[j] - lo_f[j])
    return by_night
