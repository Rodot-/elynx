"""Read an export back, one object at a time (numpy; the PyTorch Dataset builds on this)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np


class ExportReader:
    """Objects of one split of an export, without PyTorch.

    ``reader[i]`` is a dict of numpy arrays: ``points`` (column -> array), ``entries``
    (noiseless-curve rows, if exported), ``features``, ``features_mask``, ``targets``
    (name -> value) and ``meta`` (dataset name, SNID, model name, anchor_mjd, rate_weight).

    Parameters
    ----------
    folder : str or Path
        The export folder.
    split : {"train", "val", "test"}
    cache_shards : int, default 2
        Shards are loaded whole when first needed; this many are kept in memory.
    """

    def __init__(self, folder: str | Path, split: str, cache_shards: int = 2):
        self.folder = Path(folder)
        self.manifest = json.loads((self.folder / "manifest.json").read_text())
        self.split = split
        self.shards = [s for s in self.manifest["shards"] if s["split"] == split]
        self.starts = np.concatenate(
            [[0], np.cumsum([s["n_objects"] for s in self.shards])]
        ).astype(np.int64)
        self.cache_shards = cache_shards
        self._cache: dict[int, dict] = {}
        self.datasets = [d["name"] for d in self.manifest["datasets"]]
        self.models = self.manifest["models"]

    def __len__(self) -> int:
        return int(self.starts[-1])

    def _shard(self, k: int) -> dict:
        if k not in self._cache:
            from elynx_data.store import open_shard

            if len(self._cache) >= self.cache_shards:
                self._cache.pop(next(iter(self._cache)))
            self._cache[k] = {
                n: np.asarray(v)
                for n, v in open_shard(self.folder / self.shards[k]["file"]).items()
            }
        return self._cache[k]

    def __getitem__(self, i: int) -> dict:
        if not 0 <= i < len(self):
            raise IndexError(i)
        k = int(np.searchsorted(self.starts, i, side="right") - 1)
        a = self._shard(k)
        j = i - int(self.starts[k])
        lo, hi = int(a["offsets"][j]), int(a["offsets"][j + 1])
        pts = {name[7:]: v[lo:hi] for name, v in a.items() if name.startswith("points.")}
        ent = {}
        if "entry_offsets" in a:
            elo, ehi = int(a["entry_offsets"][j]), int(a["entry_offsets"][j + 1])
            ent = {name[8:]: v[elo:ehi] for name, v in a.items() if name.startswith("entries.")}
        return {
            "points": pts,
            "entries": ent,
            "features": a["object.features"][j],
            "features_mask": a["object.features_mask"][j],
            "targets": {name[7:]: v[j] for name, v in a.items() if name.startswith("target.")},
            "meta": {
                "dataset": self.datasets[int(a["meta.dataset"][j])],
                "snid": int(a["meta.snid"][j]),
                "model": self.models[int(a["meta.model"][j])],
                "anchor_mjd": float(a["meta.anchor_mjd"][j]),
                "rate_weight": float(a["meta.rate_weight"][j]),
            },
        }

    def band_features(self) -> tuple[np.ndarray, np.ndarray, list[str]] | None:
        """Facts about each band from the survey cards.

        Returns
        -------
        tuple or None
            (values [n_bands, n_features], present, names); None if the export has none. Use
            ``values[points["band"]]`` to get the features of every point.
        """
        bi = self.manifest.get("band_features")
        if not bi:
            return None
        from safetensors.numpy import load_file

        a = load_file(str(self.folder / bi["file"]))
        return a["band_features"], a["band_features_mask"], list(bi["names"])

    def column(self, name: str) -> np.ndarray:
        """One per-object array for the whole split, without the points.

        Parameters
        ----------
        name : str
            For example ``target.class`` or ``meta.model``.

        Returns
        -------
        numpy.ndarray
        """
        from elynx_data.store import open_shard

        parts = [
            np.asarray(open_shard(self.folder / s["file"], [name])[name]) for s in self.shards
        ]
        return np.concatenate(parts) if parts else np.array([])

    def lengths(self) -> np.ndarray:
        """Number of points of every object.

        Returns
        -------
        numpy.ndarray
        """
        if not self.shards:
            return np.zeros(0, np.int64)
        return np.concatenate([np.diff(self._offsets(s)) for s in self.shards]).astype(np.int64)

    def _offsets(self, shard: dict) -> np.ndarray:
        from elynx_data.store import open_shard

        return np.asarray(open_shard(self.folder / shard["file"], ["offsets"])["offsets"])
