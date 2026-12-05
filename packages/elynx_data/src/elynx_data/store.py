"""PointStore: fast, batched access to one split of an export (numpy; no PyTorch needed).

Safetensors shards are opened as memory maps: nothing is read until it is used, and worker
processes share the same pages. Parquet shards are read into memory when opened. With
``in_memory=True`` every point column is read into memory once (and the shards are joined into
one).

``gather(objects)`` returns the points of many objects at once, end to end, with their lengths.
Points can be filtered by band (``keep_bands``) for leave-one-survey-out tests, and per object
(``drop``) for survey dropout.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "U16": np.uint16,
    "U32": np.uint32,
    "U64": np.uint64,
    "BOOL": np.bool_,
}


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


def open_parquet(path, names=None) -> dict[str, np.ndarray]:
    """A Parquet shard (one row per object) as the same arrays a safetensors shard holds.

    List columns (the points) become flat arrays plus ``offsets``; fixed-size lists become 2-D
    arrays. ``names``: read only these arrays (``offsets`` comes from the first point column read).
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = pq.read_schema(path)
    cols = list(schema.names)
    if names is not None:
        want = set(names)
        cols = [c for c in cols if c in want]
        if "offsets" in want and not any(c.startswith("points.") for c in cols):
            cols.append(next(c for c in schema.names if c.startswith("points.")))
        if "entry_offsets" in want and not any(c.startswith("entries.") for c in cols):
            cols += [c for c in schema.names if c.startswith("entries.")][:1]
    t = pq.read_table(path, columns=cols, memory_map=True)
    out = {}
    for name in cols:
        a = t.column(name).combine_chunks()
        if (pa.types.is_large_list(a.type) or pa.types.is_list(a.type)) and not name.startswith(
            ("points.", "entries.")
        ):
            # an object array with no columns
            out[name] = np.zeros((len(a), 0), a.type.value_type.to_pandas_dtype())
        elif pa.types.is_large_list(a.type) or pa.types.is_list(a.type):
            off = a.offsets.to_numpy().astype(np.int64)
            key = "entry_offsets" if name.startswith("entries.") else "offsets"
            if key not in out:
                out[key] = off - off[0]
            if names is None or name in names:
                v = a.flatten()
                if pa.types.is_fixed_size_list(v.type):  # one row of values per entry
                    size = v.type.list_size
                    out[name] = v.flatten().to_numpy(zero_copy_only=False).reshape(len(v), size)
                else:
                    out[name] = v.to_numpy(zero_copy_only=False)
        elif pa.types.is_fixed_size_list(a.type):
            size = a.type.list_size
            v = a.flatten().to_numpy(zero_copy_only=False)
            out[name] = v.reshape(len(a), size) if size else np.zeros((len(a), 0), v.dtype)
        else:
            out[name] = a.to_numpy(zero_copy_only=False)
    return out


def write_parquet(arrays: dict, path, metadata: dict) -> None:
    """Write shard arrays as Parquet, one row per object.

    The arrays are as for safetensors: ``offsets``, ``points.*`` and per-object arrays.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    off = pa.array(arrays["offsets"], pa.int64())
    eoff = pa.array(arrays["entry_offsets"], pa.int64()) if "entry_offsets" in arrays else None
    cols = {}
    for name, v in arrays.items():
        if name in ("offsets", "entry_offsets"):
            continue
        if name.startswith("points."):
            cols[name] = pa.LargeListArray.from_arrays(off, pa.array(v))
        elif name.startswith("entries."):
            inner = (
                pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v.shape[1])
                if v.ndim == 2
                else pa.array(v)
            )
            cols[name] = pa.LargeListArray.from_arrays(eoff, inner)
        # Parquet has no fixed-size list of size 0: empty lists
        elif v.ndim == 2 and v.shape[1] == 0:
            cols[name] = pa.LargeListArray.from_arrays(
                pa.array(np.zeros(len(v) + 1, np.int64)), pa.array(v.reshape(-1))
            )
        elif v.ndim == 2:
            cols[name] = pa.FixedSizeListArray.from_arrays(pa.array(v.reshape(-1)), v.shape[1])
        else:
            cols[name] = pa.array(v)
    table = pa.table(cols).replace_schema_metadata({k: str(v) for k, v in metadata.items()})
    pq.write_table(table, str(path), compression="zstd", row_group_size=max(len(off) - 1, 1))


def open_shard(path: str | Path, names: Iterable[str] | None = None) -> dict[str, np.ndarray]:
    """Open a shard file of either format.

    Parameters
    ----------
    path : str or Path
        A ``.safetensors`` or ``.parquet`` shard.
    names : list of str, optional
        Arrays to read (default: all).

    Returns
    -------
    dict of str to numpy.ndarray
        Memory maps for safetensors; arrays read into memory for Parquet.
    """
    if str(path).endswith(".parquet"):
        return open_parquet(path, names)
    m = open_safetensors(path)
    return m if names is None else {k: v for k, v in m.items() if k in names}


def _ranges(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """Concatenation of arange(lo[i], hi[i]) for every i, without a Python loop."""
    n = hi - lo
    total = int(n.sum())
    if total == 0:
        return np.zeros(0, np.int64)
    first = np.repeat(lo - np.concatenate([[0], np.cumsum(n)[:-1]]), n)
    return first + np.arange(total, dtype=np.int64)


class PointStore:
    """One split of an export, for fast batch building.

    Object arrays (features, targets, meta) are always held in memory.

    Parameters
    ----------
    folder : str or Path
        The export folder.
    split : {"train", "val", "test"}
    in_memory : bool, default False
        Read the points into memory instead of memory-mapping them.
    """

    def __init__(self, folder: str | Path, split: str, in_memory: bool = False):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        self.split = split
        self.in_memory = bool(in_memory)
        maps = self._maps()
        self.point_columns = sorted({k[7:] for m in maps for k in m if k.startswith("points.")})
        object_names = sorted(
            {k for m in maps for k in m if k.split(".")[0] in ("object", "target", "meta")}
        )
        self.objects = {
            k: np.concatenate([np.asarray(m[k]) for m in maps]) if maps else np.zeros(0)
            for k in object_names
        }
        offsets = [np.asarray(m["offsets"], np.int64) for m in maps]
        self.n_objects = sum(len(o) - 1 for o in offsets)
        sizes = [len(o) - 1 for o in offsets]
        # object i lives in shard shard_of[i]; its points are rows lo[i]:hi[i] of that shard
        self.shard_of = np.repeat(np.arange(len(sizes)), sizes).astype(np.int64)
        self.lo = np.concatenate([o[:-1] for o in offsets]) if offsets else np.zeros(0, np.int64)
        self.hi = np.concatenate([o[1:] for o in offsets]) if offsets else np.zeros(0, np.int64)
        self.lengths = (self.hi - self.lo).astype(np.int64)
        self._points = self._point_arrays(maps)
        # entries (one per band of the noiseless-curve target), stored like the points with their
        # own offsets
        self.entry_columns = sorted({k[8:] for m in maps for k in m if k.startswith("entries.")})
        eoff = (
            [np.asarray(m["entry_offsets"], np.int64) for m in maps] if self.entry_columns else []
        )
        self.elo = (
            np.concatenate([o[:-1] for o in eoff]) if eoff else np.zeros(len(self.lo), np.int64)
        )
        self.ehi = (
            np.concatenate([o[1:] for o in eoff]) if eoff else np.zeros(len(self.lo), np.int64)
        )
        self._entries = self._entry_arrays(maps)
        # one joined shard: shift the point rows of later shards
        if self.in_memory and len(maps) > 1:
            base = np.concatenate([[0], np.cumsum([o[-1] for o in offsets])[:-1]])
            self.lo, self.hi = self.lo + base[self.shard_of], self.hi + base[self.shard_of]
            if eoff:
                ebase = np.concatenate([[0], np.cumsum([o[-1] for o in eoff])[:-1]])
                self.elo, self.ehi = (
                    self.elo + ebase[self.shard_of],
                    self.ehi + ebase[self.shard_of],
                )
            self.shard_of = np.zeros(len(self.lo), np.int64)

        bands = self.manifest["bands"]
        self.surveys = sorted({b["survey"] for b in bands})
        self.band_names = [f"{b['survey']}:{b['band']}" for b in bands]
        self.survey_of_band = np.array([self.surveys.index(b["survey"]) for b in bands], np.int64)

    def _maps(self):
        shards = [s for s in self.manifest["shards"] if s["split"] == self.split]
        return [open_shard(self.folder / s["file"]) for s in shards]

    def _point_arrays(self, maps):
        cols = self.point_columns
        if self.in_memory:
            return (
                [{c: np.concatenate([np.asarray(m[f"points.{c}"]) for m in maps]) for c in cols}]
                if maps
                else []
            )
        return [{c: m[f"points.{c}"] for c in cols} for m in maps]

    def _entry_arrays(self, maps):
        cols = self.entry_columns
        if not cols:
            return []
        if self.in_memory:
            return [
                {c: np.concatenate([np.asarray(m[f"entries.{c}"]) for m in maps]) for c in cols}
            ]
        return [{c: m[f"entries.{c}"] for c in cols} for m in maps]

    def __getstate__(self):
        # memory maps are reopened in a worker process instead of being copied into it
        d = dict(self.__dict__)
        if not self.in_memory:
            d["_points"] = d["_entries"] = None
        return d

    def __setstate__(self, d):
        self.__dict__.update(d)
        if self._points is None:
            maps = self._maps()
            self._points = self._point_arrays(maps)
            self._entries = self._entry_arrays(maps)

    def gather_entries(
        self, objects: np.ndarray, columns: Iterable[str] | None = None
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Noiseless-curve entries of some objects, end to end.

        Parameters
        ----------
        objects : array of int
            Object numbers.
        columns : list of str, optional
            Entry columns (default: all).

        Returns
        -------
        values : dict of str to numpy.ndarray
        counts : numpy.ndarray
            Number of entries per object.
        """
        objects = np.asarray(objects, np.int64)
        lo, hi = self.elo[objects], self.ehi[objects]
        counts = hi - lo
        src = _ranges(lo, hi)
        src_shard = np.repeat(self.shard_of[objects], counts)
        out = {}
        for c in columns or self.entry_columns:
            parts = self._entries
            if len(parts) == 1:
                out[c] = np.asarray(parts[0][c][src])
            else:
                first = parts[0][c]
                v = np.empty((len(src),) + first.shape[1:], first.dtype)
                for k in np.unique(src_shard):
                    sel = src_shard == k
                    v[sel] = parts[k][c][src[sel]]
                out[c] = v
        return out, counts

    def __len__(self) -> int:
        return self.n_objects

    # ------------------------------------------------------------------ points
    def column(self, name: str, objects: np.ndarray | None = None) -> np.ndarray:
        """One point column, end to end.

        Parameters
        ----------
        name : str
            Point column.
        objects : array of int, optional
            Object numbers (default: all objects).

        Returns
        -------
        numpy.ndarray
        """
        return self.gather(np.arange(len(self)) if objects is None else objects, [name])[0][name]

    def points_in_bands(self, keep_bands: np.ndarray) -> np.ndarray:
        """Number of points of every object in the chosen bands.

        Parameters
        ----------
        keep_bands : numpy.ndarray
            bool per band.

        Returns
        -------
        numpy.ndarray
        """
        out = np.zeros(len(self), np.int64)
        for k, pts in enumerate(self._points):
            ok = keep_bands[np.asarray(pts["band"], np.int64)].astype(np.int64)
            c = np.concatenate([[0], np.cumsum(ok)])
            sel = self.shard_of == k
            out[sel] = c[self.hi[sel]] - c[self.lo[sel]]
        return out

    def gather(
        self,
        objects: np.ndarray,
        columns: Iterable[str],
        keep_bands: np.ndarray | None = None,
        drop: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Points of some objects (in that order), end to end.

        Parameters
        ----------
        objects : array of int
            Object numbers.
        columns : list of str
            Point columns.
        keep_bands : numpy.ndarray, optional
            bool per band; points in other bands are left out.
        drop : numpy.ndarray, optional
            bool [len(objects), n_bands]; True leaves out that band for that object (dropout).

        Returns
        -------
        values : dict of str to numpy.ndarray
        lengths : numpy.ndarray
            Points per object.
        """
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
