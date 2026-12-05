"""PointStore: fast, batched access to one split of an export (numpy; no PyTorch needed).

The shards are opened as memory maps: nothing is read until it is used, and worker processes share the same pages.
With ``in_memory=True`` every point column is read into memory once (and the shards are joined into one).

``gather(objects)`` returns the points of many objects at once, end to end, with their lengths. Points can be
filtered by band (``keep_bands``) for leave-one-survey-out tests, and per object (``drop``) for survey dropout.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_DTYPES = {"F64": np.float64, "F32": np.float32, "F16": np.float16, "I64": np.int64, "I32": np.int32,
           "I16": np.int16, "I8": np.int8, "U8": np.uint8, "U16": np.uint16, "U32": np.uint32, "U64": np.uint64,
           "BOOL": np.bool_}


def open_safetensors(path) -> dict[str, np.ndarray]:
    """Every array of a safetensors file as a read-only memory map (no data is read yet)."""
    path = Path(path)
    with open(path, "rb") as fh:
        n = int.from_bytes(fh.read(8), "little")
        header = json.loads(fh.read(n))
    out = {}
    for name, d in header.items():
        if name == "__metadata__":
            continue
        start, end = d["data_offsets"]
        dt = np.dtype(_DTYPES[d["dtype"]])
        shape = tuple(d["shape"])
        if end == start:
            out[name] = np.zeros(shape, dt)
        else:
            out[name] = np.memmap(path, dtype=dt, mode="r", offset=8 + n + start, shape=shape)
    return out


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Concatenation of arange(lo[i], hi[i]) for every i, without a Python loop."""
    n = hi - lo
    total = int(n.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    first = np.repeat(lo - np.concatenate([[0], np.cumsum(n)[:-1]]), n)
    return first + np.arange(total, dtype=np.int64)


class PointStore:
    """One split of an export. Object arrays (features, targets, meta) are always held in memory."""

    def __init__(self, folder, split: str, in_memory: bool = False):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        self.split = split
        self.in_memory = bool(in_memory)
        maps = self._maps()
        self.point_columns = sorted({k[7:] for m in maps for k in m if k.startswith("points.")})
        object_names = sorted({k for m in maps for k in m if k.split(".")[0] in ("object", "target", "meta")})
        self.objects = {k: np.concatenate([np.asarray(m[k]) for m in maps]) if maps else np.zeros(0)
                        for k in object_names}
        offsets = [np.asarray(m["offsets"], np.int64) for m in maps]
        self.n_objects = sum(len(o) - 1 for o in offsets)
        sizes = [len(o) - 1 for o in offsets]
        # object i lives in shard shard_of[i]; its points are rows lo[i]:hi[i] of that shard
        self.shard_of = np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)
        self.lo = np.concatenate([o[:-1] for o in offsets]) if offsets else np.zeros(0, np.int64)
        self.hi = np.concatenate([o[1:] for o in offsets]) if offsets else np.zeros(0, np.int64)
        self.lengths = (self.hi - self.lo).astype(np.int64)
        self._points = self._point_arrays(maps)
        if self.in_memory and len(maps) > 1:  # one joined shard: shift the point rows of later shards
            base = np.concatenate([[0], np.cumsum([o[-1] for o in offsets])[:-1]])
            self.lo, self.hi = self.lo + base[self.shard_of], self.hi + base[self.shard_of]
            self.shard_of = np.zeros(len(self.lo), np.int64)

        bands = self.manifest["bands"]
        self.surveys = sorted({b["survey"] for b in bands})
        self.band_names = [f"{b['survey']}:{b['band']}" for b in bands]
        self.survey_of_band = np.array([self.surveys.index(b["survey"]) for b in bands], np.int64)

    def _maps(self):
        shards = [s for s in self.manifest["shards"] if s["split"] == self.split]
        return [open_safetensors(self.folder / s["file"]) for s in shards]

    def _point_arrays(self, maps):
        cols = self.point_columns
        if self.in_memory:
            return [{c: np.concatenate([np.asarray(m[f"points.{c}"]) for m in maps]) for c in cols}] if maps else []
        return [{c: m[f"points.{c}"] for c in cols} for m in maps]

    def __getstate__(self):
        # memory maps are reopened in a worker process instead of being copied into it
        d = dict(self.__dict__)
        if not self.in_memory:
            d["_points"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self._points is None:
            self._points = self._point_arrays(self._maps())


    def __len__(self) -> int:
        return self.n_objects

    # ------------------------------------------------------------------ points
    def column(self, name: str, objects=None) -> np.ndarray:
        """One point column for all objects (or the given ones), end to end."""
        return self.gather(np.arange(len(self)) if objects is None else objects, [name])[0][name]

    def points_in_bands(self, keep_bands: np.ndarray) -> np.ndarray:
        """Number of points of every object that are in the bands where ``keep_bands`` (bool per band) is True."""
        out = np.zeros(len(self), np.int64)
        for k, pts in enumerate(self._points):
            ok = keep_bands[np.asarray(pts["band"], np.int64)].astype(np.int64)
            c = np.concatenate([[0], np.cumsum(ok)])
            sel = self.shard_of == k
            out[sel] = c[self.hi[sel]] - c[self.lo[sel]]
        return out

    def gather(self, objects, columns, keep_bands=None, drop=None):
        """Points of ``objects`` (in that order), end to end, as ({column: array}, lengths).

        ``keep_bands``: bool per band; points in other bands are left out.
        ``drop``: bool [len(objects), n_bands]; True leaves out that band for that object (dropout)."""
        objects = np.asarray(objects, np.int64)
        lo, hi = self.lo[objects], self.hi[objects]
        lengths = hi - lo
        shard = self.shard_of[objects]
        src = _ranges(lo, hi)  # point index within its shard
        src_shard = np.repeat(shard, lengths)
        filt = keep_bands is not None or drop is not None
        if filt:
            band = self._take("band", src, src_shard).astype(np.int64)
            keep = np.ones(len(src), bool)
            if keep_bands is not None:
                keep &= keep_bands[band]
            if drop is not None:
                keep &= ~drop[np.repeat(np.arange(len(objects)), lengths), band]
            owner = np.repeat(np.arange(len(objects)), lengths)
            lengths = np.bincount(owner[keep], minlength=len(objects)).astype(np.int64)
            src, src_shard = src[keep], src_shard[keep]
        return {c: self._take(c, src, src_shard) for c in columns}, lengths

    def _take(self, col, src, src_shard) -> np.ndarray:
        parts = self._points
        if len(parts) == 1:
            return np.asarray(parts[0][col][src])
        first = parts[0][col]
        out = np.empty(len(src), first.dtype)
        for k in np.unique(src_shard):
            sel = src_shard == k
            out[sel] = parts[k][col][src[sel]]
        return out
