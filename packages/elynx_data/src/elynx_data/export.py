"""Export: write prepared objects to a folder of safetensors files, ready for training.

Folder layout::

    manifest.json              settings, band table, class map, counts, scaling numbers, file checksums
    train-00000.safetensors    one or more shards per split
    val-00000.safetensors
    test-00000.safetensors

Each shard stores the points of many objects end to end, with an ``offsets`` array: the points of object i are
rows offsets[i]:offsets[i+1]. Arrays (names in the file):

    points.<column>            one value per point (time, flux, flux_err, band, ...); <column>_mask where values can be missing
    offsets                    int64, n_objects + 1
    object.features            float32 [n_objects, n_features]; object.features_mask (bool, True = present)
    target.class, target.redshift
    meta.dataset, meta.snid, meta.model, meta.anchor_mjd, meta.rate_weight
                               bookkeeping, never model inputs (meta.rate_weight: SIM_RATE_WEIGHT, 1 if absent)

The export is written to a temporary folder, checked, then renamed; an existing export is replaced only with
``overwrite=True``. Scaling numbers (mean, std, percentiles) come from training objects only.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from elynx_data import __version__
from elynx_data.classmap import DROPPED, ClassMap
from elynx_data.prepare import SPECZ_COLUMNS, Prepare, object_values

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
    return {"elynx_version": m.get("elynx_version"), "created_git": m.get("created_git"),
            "created": m.get("created"), "fingerprint": m.get("fingerprint")}


def _specz_realistic(meta: dict) -> bool:
    tr = ((meta.get("fingerprint") or {}).get("training") or {})
    return bool(tr.get("specz_scatter"))


def _phot_files(dataset_path: str, dataset: str, model: str) -> list[Path]:
    return sorted((Path(dataset_path) / f"{dataset}_{model}" / "parquet").glob("*_PHOT.parquet"))


def band_table(catalog, surveys=None) -> pd.DataFrame:
    """Every (survey, band) pair in the catalog's datasets and models, in a fixed order (survey, then band)."""
    pairs = set()
    for (ds, model), _ in catalog.table.groupby(["DATASET", "MODEL"]):
        for f in _phot_files(catalog.paths[ds], ds, model):
            t = pq.read_table(f, columns=["SURVEY", "BAND"]).to_pandas().drop_duplicates()
            pairs |= set(zip(t["SURVEY"], t["BAND"], strict=True))
    bt = pd.DataFrame(sorted(pairs), columns=["survey", "band"])
    if surveys is not None:
        bt = bt[bt["survey"].isin(surveys)]
    return bt.reset_index(drop=True)


class _Stats:
    """Count, mean, std and percentiles of a stream of numbers (percentiles from a seeded sample)."""

    def __init__(self, seed: int, keep: int = 200_000):
        self.n, self.s, self.ss = 0, 0.0, 0.0
        self.sample, self.keep, self.rng = [], keep, np.random.default_rng(seed)

    def add(self, x):
        x = np.asarray(x, np.float64)
        x = x[np.isfinite(x)]
        if not len(x):
            return
        self.n += len(x)
        self.s += x.sum()
        self.ss += (x * x).sum()
        take = x if len(x) <= 1000 else self.rng.choice(x, 1000, replace=False)
        self.sample.append(take)
        if sum(len(a) for a in self.sample) > 4 * self.keep:
            allx = np.concatenate(self.sample)
            self.sample = [self.rng.choice(allx, self.keep, replace=False)]

    def result(self) -> dict:
        if not self.n:
            return {"count": 0}
        mean = self.s / self.n
        allx = np.concatenate(self.sample)
        q = np.percentile(allx, [1, 5, 25, 50, 75, 95, 99])
        return {"count": int(self.n), "mean": float(mean), "std": float(np.sqrt(max(self.ss / self.n - mean**2, 0.0))),
                "percentiles": dict(zip(["1", "5", "25", "50", "75", "95", "99"], map(float, q), strict=True))}


class _ShardWriter:
    def __init__(self, folder: Path, split: str, max_points: int):
        self.folder, self.split, self.max_points = folder, split, max_points
        self.objs, self.n_points, self.shards = [], 0, []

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
        for name in objs[0]["arrays"]:
            arrays[name] = np.stack([o["arrays"][name] for o in objs])
        name = f"{self.split}-{len(self.shards):05d}.safetensors"
        save_file(arrays, str(self.folder / name), metadata={"format_version": str(FORMAT_VERSION)})  # one key: safetensors writes several in random order
        self.shards.append({"file": name, "split": self.split, "n_objects": len(objs), "n_points": int(lengths.sum())})
        self.objs, self.n_points = [], 0


def export(catalog, split, prepare: Prepare, out_dir, overwrite: bool = False, shard_points: int = 20_000_000,
           log=print) -> dict:
    """Write the prepared objects of ``catalog`` (split by ``split``) to ``out_dir``. Returns the manifest."""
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
        raise KeyError(f"object columns {missing_cols} are not in the catalog (open it with these columns)")
    cmap = ClassMap.load(prepare.classes) if prepare.classes is not None else None
    labels = cmap.assign(catalog) if cmap is not None else np.zeros(len(catalog), np.int64)
    if "class" in prepare.targets and cmap is None:
        raise ValueError("target 'class' needs a class map (prepare.classes)")
    split_of = split.of(catalog)
    bands = band_table(catalog, prepare.surveys)
    band_index = {(s, b): i for i, (s, b) in enumerate(zip(bands["survey"], bands["band"], strict=True))}
    datasets = list(catalog.paths)
    models = catalog.models
    need_true = prepare.drop_negative_true_flux or "true_flux" in prepare.points
    need_extra = {"psf_sig": "PSF_SIG1", "sky_sig": "SKY_SIG", "zeropt": "ZEROPT", "exptime": "EXPTIME"}

    writers = {s: _ShardWriter(tmp, s, shard_points) for s in SPLITS}
    stats = {c: _Stats(seed=k) for k, c in enumerate(prepare.points) if c not in ("band", "detected", "saturated")}
    fstats = [_Stats(seed=100 + k) for k in range(len(obj_cols))]
    dropped = {"class map": 0, "no split": 0}
    counts = {s: {} for s in SPLITS}

    t = catalog.table.assign(_label=labels, _split=split_of)
    for (ds, model), grp in t.groupby(["DATASET", "MODEL"], sort=True):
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
            cols += [src for p, src in need_extra.items() if p in prepare.points and src in have]
            ph = pq.read_table(f, columns=cols).to_pandas()
            ph = ph[ph["SNID"].isin(heads.index)]
            if ph.empty:
                continue
            ph = ph.sort_values(["SNID", "MJD"], kind="stable")
            bi = pd.Series(list(zip(ph["SURVEY"], ph["BAND"], strict=True))).map(band_index)
            ph["band_index"] = bi.fillna(-1).astype(np.int16).to_numpy()
            arr = {c: ph[c].to_numpy() for c in ph.columns}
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
                    dropped[anchor] = dropped.get(anchor, 0) + 1
                    continue
                for c in ("exptime",):
                    if c in pts:
                        pts[c + "_mask"] = np.isfinite(pts[c])
                        pts[c] = np.nan_to_num(pts[c], nan=0.0)
                fv, fm = object_values(head, obj_cols)
                arrays = {"object.features": fv, "object.features_mask": fm,
                          "meta.dataset": np.int16(datasets.index(ds)), "meta.snid": np.int64(int(snid)),
                          "meta.model": np.int16(models.index(model)), "meta.anchor_mjd": np.float64(anchor),
                          "meta.rate_weight": np.float32(head.get("SIM_RATE_WEIGHT", 1.0)
                                                         if np.isfinite(head.get("SIM_RATE_WEIGHT", 1.0)) else 1.0)}
                if "class" in prepare.targets:
                    arrays["target.class"] = np.int64(head["_label"])
                if "redshift" in prepare.targets:
                    arrays["target.redshift"] = np.float32(head["SIM_REDSHIFT_CMB"])
                s = head["_split"]
                writers[s].add({"points": pts, "arrays": arrays})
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
    for sh in shards:
        sh["sha256"] = _sha256(tmp / sh["file"])
    manifest = {
        "format_version": FORMAT_VERSION,
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "elynx_data_version": __version__,
        "datasets": [{"name": n, "path": catalog.paths[n], **ds_meta[n]} for n in datasets],
        "models": models,
        "split": split.info,
        "prepare": prepare.to_dict(),
        "class_map": cmap.to_dict() if cmap is not None else None,
        "bands": bands.to_dict(orient="records"),
        "point_columns": prepare.points,
        "object_columns": obj_cols,
        "specz_realistic": specz_ok,
        "targets": prepare.targets,
        "counts": {s: {"objects": sum(counts[s].values()),
                       "points": sum(sh["n_points"] for sh in writers[s].shards),
                       "per_label": {str(k): v for k, v in sorted(counts[s].items())}} for s in SPLITS},
        "dropped": dropped,
        "scaling": {"points": {c: st.result() for c, st in stats.items()},
                    "objects": {c: fstats[k].result() for k, c in enumerate(obj_cols)}},
        "shards": shards,
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=1, default=str))
    _verify(tmp, manifest)
    if out_dir.exists():
        shutil.rmtree(out_dir)
    tmp.rename(out_dir)
    log(f"export written to {out_dir}: " + ", ".join(f"{s} {manifest['counts'][s]['objects']}" for s in SPLITS))
    return manifest


def _verify(folder: Path, manifest: dict):
    """Re-open every shard: checksums, object counts and offsets must agree with the manifest."""
    from safetensors import safe_open

    for sh in manifest["shards"]:
        path = folder / sh["file"]
        if _sha256(path) != sh["sha256"]:
            raise OSError(f"checksum differs for {path}")
        with safe_open(str(path), framework="np") as f:
            off = f.get_tensor("offsets")
            if len(off) != sh["n_objects"] + 1 or off[-1] != sh["n_points"]:
                raise OSError(f"{path}: offsets do not match the manifest")
            if f.get_slice("points.time").get_shape()[0] != sh["n_points"]:
                raise OSError(f"{path}: wrong number of points")
