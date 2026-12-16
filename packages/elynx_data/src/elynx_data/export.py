"""Export: write prepared objects to a folder of files, ready for training.

Folder layout::

    manifest.json            settings, band table, class map, counts, scaling numbers,
                             file checksums
    train-00000.safetensors  one or more shards per split
    val-00000.safetensors
    test-00000.safetensors

Each shard stores the points of many objects end to end, with an ``offsets`` array: the
points of object i are rows offsets[i]:offsets[i+1]. Arrays (names in the file)::

    points.<column>          one value per point (time, flux, flux_err, band, ...);
                             <column>_mask where values can be missing
    offsets                  int64, n_objects + 1
    object.features          float32 [n_objects, n_features];
                             object.features_mask (bool, True = present)
    target.class, target.redshift, target.host (+ target.host_mask)
    entry_offsets            int64, n_objects + 1 (only with the "noiseless" target):
                             entries of object i are rows entry_offsets[i]:entry_offsets[i+1]
    entries.band, entries.flux, entries.mask
                             one entry per band: noiseless flux [n_entries, n_times] at the
                             manifest's true_curve["times"] (days from the anchor);
                             mask False outside the simulated span
    meta.dataset, meta.snid, meta.model, meta.anchor_mjd, meta.rate_weight
                             (meta.snid: the object ID as a number; for IDs written
                             "<model>:<number>", as in ELAsTiCC, the number)
                             bookkeeping, never model inputs
                             (meta.rate_weight: SIM_RATE_WEIGHT, 1 if absent)

With ``file_format="parquet"`` the shards are ``train-00000.parquet`` etc.: one row per
object, the point columns as list columns, ``object.features`` as fixed-size lists, and no
``offsets`` column (the lists hold the lengths).

``bands.safetensors`` (only with band features): ``band_features`` [n_bands, n_features] and
``band_features_mask``. Row k describes band k of the manifest's band table (``points.band``
holds k). Feature names are in the manifest.

The export is written to a temporary folder, checked, then renamed; an existing export is
replaced only with ``overwrite=True``. Scaling numbers (mean, std, percentiles) come from
training objects only.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from elynx_data import __version__
from elynx_data.classmap import DROPPED, ClassMap
from elynx_data.prepare import (
    CONVERTED,
    MASKED_POINT_COLUMNS,
    Prepare,
    object_values,
)
from elynx_data.surveycard import band_feature_table, load_cards

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

    from elynx_data.catalog import Catalog
    from elynx_data.splits import Split

FORMAT_VERSION = 1
SPLITS = ("train", "val", "test")
_PHOT_READ = ["MJD", "BAND", "SURVEY", "PHOTFLAG", "FLUXCAL", "FLUXCALERR", "SNID"]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def _dataset_meta(path: str) -> dict:
    f = Path(path) / "A_DATASET.json"
    if not f.exists():
        return {}
    m = json.loads(f.read_text())
    return {
        "elynx_version": m.get("elynx_version"),
        "created_git": m.get("created_git"),
        "created": m.get("created"),
        "fingerprint": m.get("fingerprint"),
    }


def _specz_realistic(meta: dict) -> bool:
    tr = (meta.get("fingerprint") or {}).get("training") or {}
    return bool(tr.get("specz_scatter"))


def _phot_files(dataset_path: str, dataset: str, model: str) -> list[Path]:
    return sorted((Path(dataset_path) / f"{dataset}_{model}" / "parquet").glob("*_PHOT.parquet"))


def band_table(catalog: Catalog, surveys: Iterable[str] | None = None) -> pd.DataFrame:
    """Every (survey, band) pair in the catalog's datasets and models.

    Parameters
    ----------
    catalog : Catalog
    surveys : list of str, optional
        Keep only these surveys.

    Returns
    -------
    pandas.DataFrame
        Columns survey and band, in a fixed order (survey, then band). A point's ``band`` value is
        its row number here.
    """
    pairs = set()
    for key, _ in catalog.table.groupby(["DATASET", "MODEL"]):
        ds, model = cast(tuple[str, str], key)
        for f in _phot_files(catalog.paths[ds], ds, model):
            t = pq.read_table(f, columns=["SURVEY", "BAND"]).to_pandas().drop_duplicates()
            pairs |= set(zip(t["SURVEY"], t["BAND"], strict=True))
    bt = pd.DataFrame(sorted(pairs), columns=["survey", "band"])
    if surveys is not None:
        bt = bt[bt["survey"].isin(surveys)]
    return bt.reset_index(drop=True)


def _band_indices(survey, band, band_index: dict) -> np.ndarray:
    """Band-table index of every row (-1 if the pair is not in the table).

    Each distinct pair is looked up once.
    """
    pair = pd.MultiIndex.from_arrays([survey.astype(str), band.astype(str)])
    codes, uniq = pair.factorize()
    lut = np.array([band_index.get(u, -1) for u in uniq], np.int16)
    return lut[codes]


class _Stats:
    """Count, mean, std and percentiles of a stream of numbers.

    Percentiles come from a seeded sample of ``keep`` values. Every value seen has the same chance
    of being in the sample ("reservoir sampling"), whatever order the values arrive in. The work
    per call is proportional to the number of new values, so the total time grows only in step with
    the data.
    """

    def __init__(self, seed: int, keep: int = 200_000):
        self.n, self.s, self.ss = 0, 0.0, 0.0
        self.shift: float | None = None
        self.keep, self.rng = keep, np.random.default_rng(seed)
        self.sample = np.empty(keep, np.float64)

    def add(self, x):
        x = np.asarray(x, np.float64).ravel()
        x = x[np.isfinite(x)]
        if not len(x):
            return
        if self.shift is None:
            # sums of (x - shift) keep the std accurate for large values such as MJDs
            self.shift = float(x[0])
        d = x - self.shift
        self.s += d.sum()
        self.ss += (d * d).sum()
        n0, m = self.n, len(x)
        self.n += m
        fill = max(0, min(self.keep - n0, m))  # the sample is not full yet: keep these values
        self.sample[n0 : n0 + fill] = x[:fill]
        if fill < m:
            # value number i (counting from 0) replaces a random slot with probability keep / (i +
            # 1)
            pos = np.arange(n0 + fill, n0 + m)
            slot = self.rng.integers(0, pos + 1)
            hit = slot < self.keep
            # with repeated slots the later value wins, as one at a time
            self.sample[slot[hit]] = x[fill:][hit]

    def result(self) -> dict:
        if not self.n:
            return {"count": 0}
        mean = self.s / self.n
        allx = self.sample[: min(self.n, self.keep)]
        q = np.percentile(allx, [1, 5, 25, 50, 75, 95, 99])
        return {
            "count": int(self.n),
            "mean": float(mean + cast(float, self.shift)),
            "std": float(np.sqrt(max(self.ss / self.n - mean**2, 0.0))),
            "percentiles": dict(
                zip(["1", "5", "25", "50", "75", "95", "99"], map(float, q), strict=True)
            ),
        }


class _ShardWriter:
    def __init__(
        self, folder: Path, split: str, max_points: int, file_format: str = "safetensors"
    ):
        self.folder, self.split, self.max_points, self.file_format = (
            folder,
            split,
            max_points,
            file_format,
        )
        self.objs: list[dict] = []
        self.shards: list[dict] = []
        self.n_points = 0

    def add(self, obj: dict):
        self.objs.append(obj)
        self.n_points += len(obj["points"]["time"])
        if self.n_points >= self.max_points:
            self.flush()

    def flush(self):
        from safetensors.numpy import save_file

        if not self.objs:
            return
        objs = self.objs
        lengths = np.array([len(o["points"]["time"]) for o in objs], np.int64)
        arrays = {"offsets": np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)}
        for col in objs[0]["points"]:
            arrays[f"points.{col}"] = np.concatenate([o["points"][col] for o in objs])
        if objs[0].get("entries"):
            n_e = np.array([len(next(iter(o["entries"].values()))) for o in objs], np.int64)
            arrays["entry_offsets"] = np.concatenate([[0], np.cumsum(n_e)]).astype(np.int64)
            for col in objs[0]["entries"]:
                arrays[f"entries.{col}"] = np.concatenate([o["entries"][col] for o in objs])
        for name in objs[0]["arrays"]:
            arrays[name] = np.stack([o["arrays"][name] for o in objs])
        name = f"{self.split}-{len(self.shards):05d}.{self.file_format}"
        # one key: safetensors writes several in random order
        meta = {"format_version": str(FORMAT_VERSION)}
        if self.file_format == "parquet":
            from elynx_data.store import write_parquet

            write_parquet(arrays, self.folder / name, meta)
        else:
            save_file(arrays, str(self.folder / name), metadata=meta)
        self.shards.append(
            {
                "file": name,
                "split": self.split,
                "n_objects": len(objs),
                "n_points": int(lengths.sum()),
            }
        )
        self.objs, self.n_points = [], 0


def _read_truegrid(phot_file: Path, snids, band_index: dict) -> dict | None:
    """Read the TRUEGRID file next to a PHOT file.

    Returns {SNID: (band numbers, start MJDs, steps, list of flux arrays)}, or None if there is
    no TRUEGRID file. Bands not in the band table are left out.
    """
    f = phot_file.with_name(phot_file.name.replace("_PHOT.parquet", "_TRUEGRID.parquet"))
    if not f.exists():
        return None
    t = pq.read_table(f).to_pandas()
    t = t[t["SNID"].astype(str).isin(snids)]
    t["band_index"] = _band_indices(t["SURVEY"], t["BAND"], band_index)
    t = t[t["band_index"] >= 0]
    out = {}
    for snid, g in t.groupby("SNID", sort=False):
        out[str(snid)] = (
            g["band_index"].to_numpy(),
            g["MJD_START"].to_numpy(float),
            g["MJD_STEP"].to_numpy(float),
            list(g["SIM_FLUXCAL_TRUE"]),
        )
    return out


def _true_curve(rows, anchor: float, times: np.ndarray, want_bands) -> dict:
    """Noiseless flux of one object at ``times`` (days from the anchor), one entry per band.

    Times outside the TRUEGRID span are masked; ``want_bands`` (None = all) chooses the bands.
    """
    n = len(times)
    if rows is None:
        return {
            "band": np.zeros(0, np.int16),
            "flux": np.zeros((0, n), np.float32),
            "mask": np.zeros((0, n), bool),
        }
    bands, start, step, fluxes = rows
    keep = [
        k for k in np.argsort(bands, kind="stable") if want_bands is None or bands[k] in want_bands
    ]
    flux = np.zeros((len(keep), n), np.float32)
    mask = np.zeros((len(keep), n), bool)
    for r, k in enumerate(keep):
        v = np.asarray(fluxes[k], np.float64)
        gt = start[k] - anchor + step[k] * np.arange(len(v))
        ok = (times >= gt[0] - 1e-6) & (times <= gt[-1] + 1e-6)
        flux[r, ok] = np.interp(times[ok], gt, v)
        mask[r] = ok
    return {"band": bands[keep].astype(np.int16), "flux": flux, "mask": mask}


def _snid_number(snid: Any, model: str) -> int:
    """An object ID as a number: elynx IDs are numbers; ELAsTiCC's are "<model>:<number>"."""
    text = str(snid)
    if text.lstrip("-").isdigit():
        return int(text)
    head, _, tail = text.rpartition(":")
    if head == model and tail.isdigit():
        return int(tail)
    raise ValueError(f"object ID {text!r} is neither a number nor '{model}:<number>'")


def export(
    catalog: Catalog,
    split: Split,
    prepare: Prepare,
    out_dir: str | Path,
    overwrite: bool = False,
    shard_points: int = 20_000_000,
    file_format: str = "safetensors",
    log: Callable[[str], object] = print,
) -> dict:
    """Write the prepared objects of a catalog to a folder, split into train, val and test.

    Parameters
    ----------
    catalog : Catalog
        The objects.
    split : Split
        Which objects go to which split.
    prepare : Prepare
        What the model sees, and the targets.
    out_dir : str or Path
        Folder to write; must not exist unless ``overwrite``.
    overwrite : bool, default False
        Replace an existing folder.
    shard_points : int, default 20000000
        Points per file (shard).
    file_format : {"safetensors", "parquet"}, default "safetensors"
        ``safetensors`` is fastest to load (memory-mapped). ``parquet`` stores one row per object,
        with list columns, readable by pandas, polars, Spark and others.
    log : callable, default print
        Where progress messages go.

    Returns
    -------
    dict
        The manifest (also written as ``manifest.json``): settings, band table, scaling numbers
        from the training split, object counts and checksums.

    Raises
    ------
    FileExistsError
        If ``out_dir`` exists and ``overwrite`` is False.
    ValueError
        For an unknown ``file_format``, or a class target without a class map.
    KeyError
        If a needed column (e.g. a host target) is not in the catalog.
    OSError
        If the files written do not match their checksums.

    Examples
    --------
    >>> export(cat, split, Prepare(targets=["class"]), "output/exports/my_export")
    """
    if file_format not in ("safetensors", "parquet"):
        raise ValueError("file_format must be 'safetensors' or 'parquet'")
    out_dir = Path(out_dir)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} exists; use overwrite=True to replace it")
    tmp = out_dir.with_name(out_dir.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)

    # ---- settings that apply to every object
    ds_meta = {name: _dataset_meta(p) for name, p in catalog.paths.items()}
    specz_ok = all(_specz_realistic(m) for m in ds_meta.values())
    obj_cols = prepare.object_columns(specz_ok)
    missing_cols = [c for c in obj_cols if c not in catalog.table]
    if missing_cols:
        raise KeyError(
            f"object columns {missing_cols} are not in the catalog (open it with these columns)"
        )
    cmap = ClassMap.load(prepare.classes) if prepare.classes is not None else None
    labels = cmap.assign(catalog) if cmap is not None else np.zeros(len(catalog), np.int64)
    if "class" in prepare.targets and cmap is None:
        raise ValueError("target 'class' needs a class map (prepare.classes)")
    split_of = split.of(catalog)
    bands = band_table(catalog, prepare.surveys)
    band_index = {
        (s, b): i for i, (s, b) in enumerate(zip(bands["survey"], bands["band"], strict=True))
    }
    datasets = list(catalog.paths)
    models = catalog.models
    need_true = prepare.drop_negative_true_flux or "true_flux" in prepare.points
    need_extra = {
        "psf_sig": ["PSF_SIG1"],
        "sky_sig": ["SKY_SIG"],
        "zeropt": ["ZEROPT"],
        "exptime": ["EXPTIME"],
        **CONVERTED,
    }
    need_phot = sorted(
        {src for p, srcs in need_extra.items() if p in prepare.points for src in srcs}
    )

    # ---- survey cards: per-band pixel scale and typical exposure time, and the band features.
    # Cards stored in the datasets (made-up surveys) are always used and copied into the export;
    # cards given in Prepare(cards=...) replace them.
    ds_cards = {
        k: v for k, v in catalog.cards().items() if k in {str(s).upper() for s in bands["survey"]}
    }
    extra = {**ds_cards, **(prepare.cards or {})}
    cards = (
        load_cards(bands["survey"].unique(), extra)
        if prepare.needs_cards()
        else load_cards([k for k in ds_cards if k not in (prepare.cards or {})], extra)
    )

    def _card_value(survey, band, field):
        c = cards.get(str(survey).upper())
        v = c.band_value(band, field) if c is not None and band in c.info["bands"] else None
        return np.nan if v is None else v

    pix_of_band = np.array(
        [
            _card_value(s, b, "pixel_scale_arcsec")
            for s, b in zip(bands["survey"], bands["band"], strict=True)
        ]
        + [np.nan]
    )
    exp_of_band = np.array(
        [
            _card_value(s, b, "exposure_s")
            for s, b in zip(bands["survey"], bands["band"], strict=True)
        ]
        + [np.nan]
    )
    copied = []
    for label, src in ds_cards.items():
        if label in (prepare.cards or {}):
            continue
        (tmp / "cards").mkdir(parents=True, exist_ok=True)
        info_src = Path(src)
        shutil.copy2(info_src, tmp / "cards" / f"{label}.yaml")
        curves = info_src.with_name(f"{info_src.stem}.curves.csv")
        if curves.exists():
            shutil.copy2(curves, tmp / "cards" / curves.name)
        copied.append(label)

    band_info: dict | None = None
    if prepare.band_features:
        bf, bfm, bf_names = band_feature_table(
            bands, prepare.band_features, cards, prepare.curve_grid
        )
        from safetensors.numpy import save_file

        save_file(
            {"band_features": bf, "band_features_mask": bfm},
            str(tmp / "bands.safetensors"),
            metadata={"format_version": str(FORMAT_VERSION)},
        )
        band_info = {
            "file": "bands.safetensors",
            "names": bf_names,
            "features": prepare.band_features,
            "bands_without_card": [
                f"{s}:{b}"
                for (s, b), m in zip(
                    zip(bands["survey"], bands["band"], strict=True), bfm, strict=True
                )
                if not m.any()
            ],
        }

    host_cols = list(prepare.host_targets) if "host" in prepare.targets else []
    missing_host = [c for c in host_cols if c not in catalog.table]
    if missing_host:
        raise KeyError(f"host targets {missing_host} are not in the catalog")
    noiseless = "noiseless" in prepare.targets
    true_t = prepare.true_curve_times() if noiseless else np.empty(0)
    true_info = {"objects_without": 0, "files_missing": 0}

    writers = {s: _ShardWriter(tmp, s, shard_points, file_format) for s in SPLITS}
    stats = {
        c: _Stats(seed=k)
        for k, c in enumerate(prepare.points)
        if c not in ("band", "detected", "saturated")
    }
    fstats = [_Stats(seed=100 + k) for k in range(len(obj_cols))]
    dropped = {"class map": 0, "no split": 0}
    counts: dict[str, dict[int, int]] = {s: {} for s in SPLITS}

    t = catalog.table.assign(_label=labels, _split=split_of)
    for key, grp in t.groupby(["DATASET", "MODEL"], sort=True):
        ds, model = cast(tuple[str, str], key)
        grp = grp[(grp["_label"] != DROPPED) | ("class" not in prepare.targets)]
        dropped["class map"] += int((t["DATASET"].eq(ds) & t["MODEL"].eq(model)).sum() - len(grp))
        nos = grp["_split"] == ""
        dropped["no split"] += int(nos.sum())
        grp = grp[~nos]
        if grp.empty:
            continue
        heads = grp.set_index("SNID")
        for f in _phot_files(catalog.paths[ds], ds, model):
            have = set(pq.read_schema(f).names)
            cols = _PHOT_READ + [c for c in ["SIM_FLUXCAL_TRUE"] if need_true and c in have]
            cols += [c for c in need_phot if c in have]
            ph = pq.read_table(f, columns=cols).to_pandas()
            ph = ph[ph["SNID"].isin(heads.index)]
            if ph.empty:
                continue
            ph = ph.sort_values(["SNID", "MJD"], kind="stable")
            ph["band_index"] = _band_indices(ph["SURVEY"], ph["BAND"], band_index)
            arr = {c: ph[c].to_numpy() for c in ph.columns}
            if cards:  # index -1 (band not in the table) picks the NaN at the end
                arr["_pixel_scale"] = pix_of_band[arr["band_index"]]
                arr["_card_exptime"] = exp_of_band[arr["band_index"]]
            grid = _read_truegrid(f, heads.index, band_index) if noiseless else {}
            if grid is None:  # only when noiseless
                true_info["files_missing"] += 1
                grid = {}
            snids, starts = np.unique(arr["SNID"], return_index=True)
            ends = np.append(starts[1:], len(ph))
            for snid, a, b in zip(snids, starts, ends, strict=True):
                one = {c: v[a:b] for c, v in arr.items()}
                if prepare.surveys is None:
                    keep = one["band_index"] >= 0
                    one = {c: v[keep] for c, v in one.items()}
                row = heads.loc[snid]
                head = row.to_dict()
                pts, anchor = prepare.object_points(one, head, (ds, snid))
                if pts is None:
                    reason = cast(str, anchor)
                    dropped[reason] = dropped.get(reason, 0) + 1
                    continue
                for c in MASKED_POINT_COLUMNS:  # missing values: 0 with mask False
                    if c in pts:
                        ok = np.isfinite(pts[c])
                        pts[c + "_mask"] = ok & pts[c + "_mask"] if c + "_mask" in pts else ok
                        pts[c] = np.nan_to_num(pts[c], nan=0.0)
                fv, fm = object_values(head, obj_cols)
                arrays = {
                    "object.features": fv,
                    "object.features_mask": fm,
                    "meta.dataset": np.int16(datasets.index(ds)),
                    "meta.snid": np.int64(_snid_number(snid, model)),
                    "meta.model": np.int16(models.index(model)),
                    "meta.anchor_mjd": np.float64(anchor),
                    "meta.rate_weight": np.float32(
                        head.get("SIM_RATE_WEIGHT", 1.0)
                        if np.isfinite(head.get("SIM_RATE_WEIGHT", 1.0))
                        else 1.0
                    ),
                }
                if "class" in prepare.targets:
                    arrays["target.class"] = np.int64(head["_label"])
                if "redshift" in prepare.targets:
                    arrays["target.redshift"] = np.float32(head["SIM_REDSHIFT_CMB"])
                if host_cols:
                    hv, hm = object_values(head, host_cols)
                    arrays["target.host"], arrays["target.host_mask"] = hv, hm
                entries = None
                if noiseless:
                    want = (
                        np.unique(pts["band"])
                        if prepare.true_curve_bands == "observed" and "band" in pts
                        else (
                            np.unique(one["band_index"])
                            if prepare.true_curve_bands == "observed"
                            else None
                        )
                    )
                    entries = _true_curve(grid.get(snid), cast(float, anchor), true_t, want)
                    if not len(entries["band"]):
                        true_info["objects_without"] += 1
                s = head["_split"]
                writers[s].add({"points": pts, "arrays": arrays, "entries": entries})
                lab = int(head["_label"])
                counts[s][lab] = counts[s].get(lab, 0) + 1
                if s == "train":
                    for c, st in stats.items():
                        st.add(pts[c][pts[c + "_mask"]] if c + "_mask" in pts else pts[c])
                    for k, st in enumerate(fstats):
                        if fm[k]:
                            st.add([fv[k]])
        log(f"  {ds} {model}: done")
    for w in writers.values():
        w.flush()

    shards = [sh for s in SPLITS for sh in writers[s].shards]
    if band_info:
        band_info["sha256"] = _sha256(tmp / band_info["file"])
    for sh in shards:
        sh["sha256"] = _sha256(tmp / sh["file"])
    manifest: dict = {
        "format_version": FORMAT_VERSION,
        "file_format": file_format,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "elynx_data_version": __version__,
        "datasets": [{"name": n, "path": catalog.paths[n], **ds_meta[n]} for n in datasets],
        "models": models,
        "split": split.info,
        "prepare": prepare.to_dict(),
        "class_map": cmap.to_dict() if cmap is not None else None,
        "bands": bands.to_dict(orient="records"),
        "point_columns": prepare.points,
        "band_features": band_info,
        "card_files": {k: f"cards/{k}.yaml" for k in sorted(copied)},
        "cards": {
            k: {
                "made_by": c.info.get("made_by"),
                "card_format": c.info.get("card_format"),
                "source": (prepare.cards or {}).get(k, "dataset" if k in ds_cards else "built-in"),
                "approximate_curves": sorted(c.approximate),
            }
            for k, c in cards.items()
        },
        "object_columns": obj_cols,
        "specz_realistic": specz_ok,
        "targets": prepare.targets,
        "host_targets": host_cols,
        "true_curve": (
            {"times": true_t.tolist(), "bands": prepare.true_curve_bands, **true_info}
            if noiseless
            else None
        ),
        "counts": {
            s: {
                "objects": sum(counts[s].values()),
                "points": sum(sh["n_points"] for sh in writers[s].shards),
                "per_label": {str(k): v for k, v in sorted(counts[s].items())},
            }
            for s in SPLITS
        },
        "dropped": dropped,
        "scaling": {
            "points": {c: st.result() for c, st in stats.items()},
            "objects": {c: fstats[k].result() for k, c in enumerate(obj_cols)},
        },
        "shards": shards,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    _verify(tmp, manifest)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    log(
        f"export written to {out_dir}: "
        + ", ".join(f"{s} {manifest['counts'][s]['objects']}" for s in SPLITS)
    )
    return manifest


def _verify(folder: Path, manifest: dict):
    """Re-open every shard: checksums, object counts and offsets must agree with the manifest."""
    from safetensors import safe_open

    from elynx_data.store import open_shard

    bi = manifest.get("band_features")
    if bi:
        if _sha256(folder / bi["file"]) != bi["sha256"]:
            raise OSError(f"checksum differs for {folder / bi['file']}")
        with safe_open(str(folder / bi["file"]), framework="np") as f:
            if f.get_slice("band_features").get_shape() != [
                len(manifest["bands"]),
                len(bi["names"]),
            ]:
                raise OSError("band features do not match the band table")

    for sh in manifest["shards"]:
        path = folder / sh["file"]
        if _sha256(path) != sh["sha256"]:
            raise OSError(f"checksum differs for {path}")
        a = open_shard(path, ["offsets", "points.time"])
        off = a["offsets"]
        if len(off) != sh["n_objects"] + 1 or off[-1] != sh["n_points"]:
            raise OSError(f"{path}: offsets do not match the manifest")
        if len(a["points.time"]) != sh["n_points"]:
            raise OSError(f"{path}: wrong number of points")
