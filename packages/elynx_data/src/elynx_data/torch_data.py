"""PyTorch loading: ``make_loader(export, split, ...)`` gives batches as plain dicts of tensors.

Batches are built many objects at a time (``LightCurveDataset.__getitems__``), straight from
memory-mapped shards, so loading is fast even without worker processes.

Padded batch (``padded=True``, the default)::

    time, flux, ...   [B, L]  every exported point column; L = longest light curve
                              in the batch
    <column>_mask     [B, L]  where a column can be missing (exptime, psf_fwhm,
                              sky_noise)
    band              [B, L]  int64 index into the band table
                              (see ``elynx_data.encodings.band_table``)
    survey            [B, L]  int64 index into ``dataset.surveys``
    mask              [B, L]  True for real points, False for padding
    length            [B]     number of points
    features, features_mask
                      [B, F]  object columns (host magnitudes, photo-z, ...)
    class, redshift, ...
                      [B]     targets
    index             [B]     object number in the split; ``dataset.keys(index)``
                              gives (dataset, SNID)

Packed batch (``padded=False``): point columns are flat [N] (all objects end to end), with
``offsets`` [B + 1] and ``batch`` [N] (which object each point belongs to). No memory is
spent on padding.

Same seed and epoch give the same batches, with any number of workers. With several GPUs,
every rank gets its own equal share of the batches (``rank``, ``world_size``; read from
``torch.distributed`` when it is running).
"""

from __future__ import annotations

import warnings
import zlib
from typing import TYPE_CHECKING, cast

import numpy as np
import torch

from elynx_data.balance import Balance, survey_sets
from elynx_data.store import PointStore
from elynx_data.targets import make_targets
from elynx_data.transforms import FlatBatch

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence
    from pathlib import Path
    from typing import Any

    from elynx_data.targets import Target
    from elynx_data.transforms import Transform
    from elynx_data.views import View

INT_COLUMNS = ("band",)


def _rng(*parts) -> np.random.Generator:
    return np.random.default_rng(
        [
            int(p) if isinstance(p, (int, np.integer)) else zlib.crc32(str(p).encode())
            for p in parts
        ]
    )


def _band_mask(
    store, surveys=None, drop_surveys=None, bands=None, drop_bands=None
) -> np.ndarray | None:
    """Which bands of the export's band table to keep (bool per band).

    Bands are named "SURVEY:band".
    """
    if not any((surveys, drop_surveys, bands, drop_bands)):
        return None
    names = store.band_names
    sv = [n.split(":")[0] for n in names]
    known_s, known_b = set(sv), set(names)
    for given, known, what in (
        (surveys, known_s, "survey"),
        (drop_surveys, known_s, "survey"),
        (bands, known_b, "band"),
        (drop_bands, known_b, "band"),
    ):
        bad = [x for x in (given or []) if x not in known]
        if bad:
            raise ValueError(f"unknown {what} {bad}; the export has {sorted(known)}")
    keep = np.ones(len(names), bool)
    if surveys:
        keep &= np.isin(sv, surveys)
    if drop_surveys:
        keep &= ~np.isin(sv, drop_surveys)
    if bands:
        keep &= np.isin(names, bands)
    if drop_bands:
        keep &= ~np.isin(names, drop_bands)
    return keep


class LightCurveDataset(torch.utils.data.Dataset):
    """One split of an export, for PyTorch.

    Usually made by :func:`make_loader`. It builds whole batches at once (``__getitems__``).

    Parameters
    ----------
    export_dir : str or Path
        The export folder.
    split : {"train", "val", "test"}
    columns : list of str, optional
        Point columns to load (default: all in the export).
    targets : list of str or Target, optional
        Names ("class", "redshift", ...) or ``Target`` objects (default: all targets in the
        export).
    surveys, drop_surveys : list of str, optional
        Use only these surveys, or all but these.
    bands, drop_bands : list of str, optional
        Use only these bands, or all but these (bands written as "LSST:g").
    min_points : int, default 1
        Skip objects left with fewer points after the survey and band choices.
    survey_dropout, band_dropout : float, default 0.0
        Chance that each survey (band) of an object is left out of a sample. At least one survey
        (band) with points is always kept. Seeded by (seed, epoch, position in the epoch).
    standardize : list of str, optional
        Point columns to rescale with the training split's mean and spread (from the manifest).
    in_memory : bool or str, default False
        False (memory-mapped), True or "cpu" (read into memory), or "cuda" (on the GPU; then use
        ``num_workers=0``). Batches are built on that device.
    padded : bool, default True
        Padded [B, L] batches with a ``mask``, or packed [N] batches with ``offsets``.
    seed : int, default 0
        Seed for dropout and transforms.
    transforms : list of Transform, optional
        Changes to the points while a batch is built (see :mod:`elynx_data.transforms`).
    allow_broken_targets : bool, default False
        Allow transforms that make a target untrue (e.g. ``FluxScale`` with a redshift target).
    views : list of View, optional
        Several views of every object (see :mod:`elynx_data.views`); ``batch["views"]`` is a
        list with one dict per view.
    keep_base : bool, default True
        With views: also return the points before the views were made.

    Raises
    ------
    ValueError
        For unknown columns, surveys or bands, clashing settings, a target that a transform
        breaks, or ``in_memory="cuda"`` without a GPU.
    """

    def __init__(
        self,
        export_dir: str | Path,
        split: str,
        columns: Iterable[str] | None = None,
        targets: Iterable[str | Target] | None = None,
        surveys: Iterable[str] | None = None,
        drop_surveys: Iterable[str] | None = None,
        bands: Iterable[str] | None = None,
        drop_bands: Iterable[str] | None = None,
        min_points: int = 1,
        survey_dropout: float = 0.0,
        band_dropout: float = 0.0,
        standardize: Iterable[str] | None = None,
        in_memory: bool | str = False,
        padded: bool = True,
        seed: int = 0,
        transforms: Iterable[Transform] | None = None,
        allow_broken_targets: bool = False,
        views: Iterable[View] | None = None,
        keep_base: bool = True,
    ):
        self.store = PointStore(export_dir, split, in_memory=bool(in_memory))
        st = self.store
        self.split = split
        self.columns = list(st.point_columns) if columns is None else list(columns)
        if "time" not in self.columns:
            self.columns.insert(0, "time")
        bad = [c for c in self.columns if c not in st.point_columns]
        if bad:
            raise ValueError(f"columns {bad} are not in the export; it has {st.point_columns}")
        for c in list(self.columns):  # masks travel with their column
            if c + "_mask" in st.point_columns and c + "_mask" not in self.columns:
                self.columns.append(c + "_mask")
        self._read = list(self.columns) + (
            ["band"] if "band" not in self.columns and "band" in st.point_columns else []
        )
        self.targets = make_targets(targets, st)
        self.transforms = list(transforms or [])
        self.views, self.keep_base = list(views or []), bool(keep_base)
        self._batch_info: dict | None = None
        self._spans: dict[int, torch.Tensor] = {}
        for v in self.views:
            if v.relative_to is not None and v.relative_to >= self.views.index(v):
                raise ValueError("a view can only be placed relative to an earlier view")
        if sum(getattr(t, "hides", False) for t in self.transforms) > 1:
            raise ValueError("only one transform can hide points (Interpolate or Forecast)")
        names = {t.name for t in self.targets}
        for tf in self.transforms:
            broken = names & set(getattr(tf, "breaks", ()))
            if broken and not allow_broken_targets:
                raise ValueError(
                    f"{tf!r} makes the {sorted(broken)} target(s) untrue; leave them out, or set "
                    "allow_broken_targets=True"
                )
        self.keep_bands = _band_mask(st, surveys, drop_surveys, bands, drop_bands)
        if (
            survey_dropout or band_dropout or self.keep_bands is not None
        ) and "band" not in st.point_columns:
            raise ValueError("band filters and dropout need the 'band' point column in the export")
        n_kept = st.points_in_bands(self.keep_bands) if self.keep_bands is not None else st.lengths
        # the split's object numbers that this dataset uses
        self.objects = np.flatnonzero(n_kept >= min_points)
        self.lengths = n_kept[self.objects]
        self.survey_dropout, self.band_dropout = float(survey_dropout), float(band_dropout)
        self.seed = int(seed)
        self.padded = padded
        if in_memory == "cuda" and not torch.cuda.is_available():
            raise ValueError(
                "in_memory='cuda' needs a GPU that PyTorch can use, and none was found (or this "
                "PyTorch is the CPU build): use in_memory=True to read the data into ordinary "
                "memory instead"
            )
        self.device = torch.device("cuda" if in_memory == "cuda" else "cpu")
        self.scale = {}
        sc = st.manifest.get("scaling", {}).get("points", {})
        for c in standardize or []:
            if c not in sc or "std" not in sc[c]:
                raise ValueError(f"no scaling numbers for column {c!r}")
            self.scale[c] = (sc[c]["mean"], sc[c]["std"] or 1.0)
        self._gpu = None
        if in_memory == "cuda" and st._points:
            self._gpu = {
                c: torch.from_numpy(np.ascontiguousarray(st._points[0][c])).to(self.device)
                for c in self._read
            }
            # the CPU copy keeps only the band column (needed to choose points)
            st._points[0] = {c: v for c, v in st._points[0].items() if c == "band"}

    # ------------------------------------------------------------------ info
    def __len__(self) -> int:
        return len(self.objects)

    @property
    def surveys(self) -> list[str]:
        """Survey labels of the export, in the order used by ``survey`` values."""
        return self.store.surveys

    @property
    def band_names(self) -> list[str]:
        """Band names ("SURVEY:band"), in the order used by ``band`` values."""
        return self.store.band_names

    @property
    def manifest(self) -> dict:
        """The export's manifest (settings, band table, scaling numbers)."""
        return self.store.manifest

    def keys(self, index: Sequence[int] | np.ndarray | torch.Tensor) -> list[tuple[str, int]]:
        """Find which objects are in a batch.

        Parameters
        ----------
        index : array-like of int
            ``batch["index"]``.

        Returns
        -------
        list of tuple
            (dataset name, SNID) of each object.
        """
        o = self.store.objects
        names = [d["name"] for d in self.manifest["datasets"]]
        idx = self.objects[np.asarray(index, np.int64)]
        return [
            (names[int(d)], int(s))
            for d, s in zip(o["meta.dataset"][idx], o["meta.snid"][idx], strict=True)
        ]

    def survey_sets(self) -> np.ndarray:
        """Which surveys each object has points in, after the survey and band choices.

        Returns
        -------
        numpy.ndarray
            bool [objects, surveys]: True where the object has points in ``surveys[k]``.
        """
        return survey_sets(self.store, self.keep_bands)[self.objects]

    # ------------------------------------------------------------------ samples
    def __getitem__(self, key):
        """One object, unbatched: point columns [L], object values as 0-d tensors."""
        b = self._batch([key], padded=False)
        flat = set(self._read) | {"survey"}
        flat |= {"query_" + c for c in flat} | {"query_block"}
        return {
            k: (v if k in flat else v[0])
            for k, v in b.items()
            if k not in ("offsets", "batch", "query_offsets", "query_batch")
        }

    def _place_points(self, out, fb, padded):
        # scaling comes after the transforms (they work in flux units)
        for part in (
            fb.points,
            fb.query,
        ):
            for c, (m, sd) in self.scale.items():
                if part is not None and c in part:
                    part[c] = (part[c] - m) / sd
        lengths_t = fb.counts().cpu()
        _place(out, fb.points, fb.owner, lengths_t, fb.n, padded, "")
        out["length"] = lengths_t
        if fb.query is not None:
            q_len = torch.bincount(fb.query_owner, minlength=fb.n).cpu()
            _place(out, fb.query, fb.query_owner, q_len, fb.n, padded, "query_")
            out["query_length"] = q_len

    def _view(self, view, k, base, keys) -> dict:
        """One view of the batch: a copy of the points, changed by the view's transforms."""
        fb = base.clone()
        # a view starts from the visible points; the base's hidden ones stay in the base
        fb.query = fb.query_owner = None
        if view.relative_to is not None:
            ref = self._spans[view.relative_to]
            t = fb.points["time"]
            inside = (t >= ref[:, 0][fb.owner]) & (t <= ref[:, 1][fb.owner])
            fb = fb.keep(inside if view.overlap == "within" else ~inside)
        rng = _rng(*self._transform_rng(keys).integers(0, 2**31, 2), "view", k)
        for tf in view.transforms:
            fb = tf(fb, rng)
        out: dict = {}
        self._place_points(out, fb, self.padded)
        t = fb.points["time"]
        big = torch.full((fb.n,), float("inf"), device=fb.device)
        lo = big.scatter_reduce(0, fb.owner, t, "amin")
        hi = (-big).scatter_reduce(0, fb.owner, t, "amax")
        span = torch.stack([lo, hi], 1)
        if k == 0:
            self._spans = {}
        self._spans[k] = span
        valid = fb.counts() >= view.min_points
        if view.min_detections:
            if "detected" not in fb.points:
                raise ValueError("min_detections needs the 'detected' point column")
            nd = torch.bincount(fb.owner[fb.points["detected"]], minlength=fb.n)
            valid &= nd >= view.min_detections
        if fb.query is not None:
            valid &= torch.bincount(fb.query_owner, minlength=fb.n) > 0
        out["valid"] = valid
        out["span"] = torch.where(torch.isfinite(span), span, torch.zeros_like(span))
        if "band" in fb.points:
            out["bands"] = fb.present(fb.points["band"], len(self.band_names))
        out["time_shift"], out["time_stretch"], out["flux_scale"] = (
            fb.time_shift,
            fb.time_stretch,
            fb.flux_scale,
        )
        return out

    @property
    def batch_info(self) -> dict:
        """Band and survey tables handed to transforms.

        A dict with ``bands`` (rows with survey, band and pivot_A from the cards), ``surveys`` and
        ``cards``.
        """
        if getattr(self, "_batch_info", None) is None:
            from elynx_data.surveycard import export_cards

            cards = export_cards(self.store.folder, self.store.manifest, self.surveys)
            rows = []
            for b in self.manifest["bands"]:
                c = cards.get(b["survey"].upper())
                piv = (
                    c.curve_summary(b["band"])["pivot_A"]
                    if c is not None and b["band"] in c.curves
                    else None
                )
                rows.append({"survey": b["survey"], "band": b["band"], "pivot_A": piv})
            self._batch_info = {"bands": rows, "surveys": list(self.surveys), "cards": cards}
        return cast(dict, self._batch_info)

    def _transform_rng(self, keys):
        """One random generator per batch, from the seed, the epoch and the batch's slots."""
        if all(isinstance(k, tuple) for k in keys) and keys:
            slots = np.array([k[2] for k in keys], np.int64)
            return _rng(self.seed, keys[0][1], zlib.crc32(slots.tobytes()), "transforms")
        pos = np.array([k[0] if isinstance(k, tuple) else k for k in keys], np.int64)
        return _rng(self.seed, "direct", zlib.crc32(pos.tobytes()), "transforms")

    def __getitems__(self, keys):
        """Build a whole batch at once.

        Keys are positions in this dataset, or (position, epoch, slot) from the sampler.
        """
        return self._batch(keys, self.padded)

    def _dropout(self, objects, keys) -> np.ndarray | None:
        if not (self.survey_dropout or self.band_dropout) or not all(
            isinstance(k, tuple) for k in keys
        ):
            return None
        st = self.store
        n_b = len(st.band_names)
        # bands with kept points, per object
        bands, lengths = st.gather(objects, ["band"], keep_bands=self.keep_bands)
        owner = np.repeat(np.arange(len(objects)), lengths)
        has = np.zeros((len(objects), n_b), bool)
        has[owner, bands["band"].astype(np.int64)] = True
        drop = np.zeros_like(has)
        sob = st.survey_of_band
        for r, (pos, epoch, slot) in enumerate(keys):
            rng = _rng(self.seed, epoch, slot, pos, "dropout")
            present_b = np.flatnonzero(has[r])
            d = np.zeros(n_b, bool)
            if self.survey_dropout:
                ps = np.unique(sob[present_b])
                gone = ps[rng.random(len(ps)) < self.survey_dropout]
                if len(gone) == len(ps):
                    gone = np.delete(gone, rng.integers(len(gone)))
                d |= np.isin(sob, gone)
            if self.band_dropout:
                left = present_b[~d[present_b]]
                gone = left[rng.random(len(left)) < self.band_dropout]
                if len(gone) == len(left):
                    gone = np.delete(gone, rng.integers(len(gone)))
                d[gone] = True
            drop[r] = d
        return drop

    def _batch(self, keys, padded: bool) -> dict:
        pos = np.array([k[0] if isinstance(k, tuple) else k for k in keys], np.int64)
        if len(pos) and (np.min(pos) < 0 or np.max(pos) >= len(self)):
            raise IndexError(f"index out of range (dataset has {len(self)} objects)")
        objects = self.objects[pos]
        st = self.store
        drop = self._dropout(objects, keys)
        if self._gpu is None:
            cols, lengths = st.gather(objects, self._read, keep_bands=self.keep_bands, drop=drop)
            pts = {c: torch.from_numpy(np.ascontiguousarray(v)) for c, v in cols.items()}
        else:  # point numbers on the CPU, the values themselves on the GPU
            lo, hi = st.lo[objects], st.hi[objects]
            from elynx_data.store import _ranges

            src = _ranges(lo, hi)
            lengths = hi - lo
            if self.keep_bands is not None or drop is not None:
                band = np.asarray(st._points[0]["band"][src], np.int64)
                keep = (
                    np.ones(len(src), bool) if self.keep_bands is None else self.keep_bands[band]
                )
                owner = np.repeat(np.arange(len(objects)), lengths)
                if drop is not None:
                    keep &= ~drop[owner, band]
                src = src[keep]
                lengths = np.bincount(owner[keep], minlength=len(objects)).astype(np.int64)
            idx = torch.from_numpy(src).to(self.device)
            pts = {c: self._gpu[c][idx] for c in self._read}
        for c in INT_COLUMNS:
            if c in pts:
                pts[c] = pts[c].long()
        if "band" in pts:
            pts["survey"] = torch.from_numpy(st.survey_of_band).to(pts["band"].device)[pts["band"]]
        dev = next(iter(pts.values())).device if pts else torch.device("cpu")
        n_obj = len(objects)
        fb = FlatBatch(
            pts,
            torch.repeat_interleave(torch.arange(n_obj), torch.from_numpy(lengths)).to(dev),
            n_obj,
            torch.zeros(n_obj, device=dev),
            torch.ones(n_obj, device=dev),
            info=self.batch_info,
        )
        if "target.redshift" in st.objects:
            fb.extra["redshift"] = torch.from_numpy(
                st.objects["target.redshift"][objects].astype(np.float32)
            ).to(dev)
        rng = self._transform_rng(keys)
        for tf in self.transforms:
            fb = tf(fb, rng)
        views = (
            [self._view(v, k, fb, keys) for k, v in enumerate(self.views)] if self.views else None
        )
        out: dict = {}
        if not views or self.keep_base:
            self._place_points(out, fb, padded)
        if views:
            out["views"] = views
        o = st.objects
        if "object.features" in o:
            out["features"] = torch.from_numpy(np.ascontiguousarray(o["object.features"][objects]))
            out["features_mask"] = torch.from_numpy(
                np.ascontiguousarray(o["object.features_mask"][objects])
            )
        for t in self.targets:
            for name, v in _call_target(t, objects, st, fb).items():
                out[name] = (
                    v if isinstance(v, torch.Tensor) else torch.from_numpy(np.ascontiguousarray(v))
                )
        out["index"] = torch.from_numpy(pos)
        if self.device.type == "cuda":
            out = to_device(out, self.device)
        return out


def _place(out, pts, owner, lengths, n_obj, padded, prefix):
    """Padded [n_obj, longest] columns with a mask, or flat columns with offsets, into ``out``."""
    if padded:
        dev = owner.device
        width = int(lengths.max()) if len(lengths) else 0
        start = (torch.cumsum(lengths, 0) - lengths).to(dev)
        col = torch.arange(len(owner), device=dev) - start[owner]
        for c, v in pts.items():
            p = torch.zeros((n_obj, width), dtype=v.dtype, device=dev)
            p[owner, col] = v
            out[prefix + c] = p
        mask = torch.zeros((n_obj, width), dtype=torch.bool, device=dev)
        mask[owner, col] = True
        out[prefix + "mask"] = mask
    else:
        for c, v in pts.items():
            out[prefix + c] = v
        out[prefix + "offsets"] = torch.cat(
            [torch.zeros(1, dtype=torch.int64), torch.cumsum(lengths, 0)]
        )
        out[prefix + "batch"] = owner


def _call_target(t, objects, store, fb):
    import inspect

    try:
        n = len(inspect.signature(t.__call__).parameters)
    except (TypeError, ValueError):
        n = 2
    return t(objects, store, fb) if n >= 3 else t(objects, store)


def _identity(x):
    return x


def to_device(batch: Any, device: str | torch.device, non_blocking: bool = True) -> Any:
    """Move a batch to a device.

    Parameters
    ----------
    batch : dict, list or torch.Tensor
        A batch: a dict of tensors, with ``views`` as a list of dicts.
    device : str or torch.device
    non_blocking : bool, default True

    Returns
    -------
    dict, list or torch.Tensor
        The same structure, with every tensor on ``device``.
    """
    if isinstance(batch, torch.Tensor):
        return batch.to(device, non_blocking=non_blocking)
    if isinstance(batch, dict):
        return {k: to_device(v, device, non_blocking) for k, v in batch.items()}
    if isinstance(batch, (list, tuple)):
        return type(batch)(to_device(v, device, non_blocking) for v in batch)
    return batch


def multi_view_loader(loader: Loader, views: Iterable[View], keep_base: bool = True) -> Loader:
    """The same loader (same data, settings and order), giving several views of every object.

    Parameters
    ----------
    loader : Loader
    views : list of View
    keep_base : bool, default True
        Also return the points before the views were made.

    Returns
    -------
    Loader
        A new loader; ``loader`` is not changed.
    """
    import copy

    ds = copy.copy(loader.dataset)
    ds.views, ds.keep_base = list(views), bool(keep_base)
    sampler = copy.copy(loader.sampler)
    kw = {k: getattr(loader.loader, k) for k in ("num_workers", "pin_memory")}
    if loader.loader.num_workers:
        kw["multiprocessing_context"] = loader.loader.multiprocessing_context
    return Loader(ds, sampler, **kw)


MultiViewLoader = multi_view_loader


class BatchSampler(torch.utils.data.Sampler):
    """Decide which objects go in which batch.

    Gives batches of (position, epoch, slot) keys for a :class:`LightCurveDataset`. The same
    (seed, epoch) always gives the same batches.

    Parameters
    ----------
    dataset : LightCurveDataset
    batch_size : int or None, default 256
        Objects per batch.
    max_points : int, optional
        Or: as many objects as fit in this many padded points (batch size x longest light
        curve). Both may be given.
    shuffle : bool, default True
        Shuffle the objects (when not balanced).
    balance : Balance, optional
        Draw objects with balanced counts instead.
    bucket : bool, default False
        Put objects of similar length together (less padding): objects are sorted by length
        within chunks of ``bucket_chunk`` batches, and the batches are then shuffled.
    bucket_chunk : int, default 64
    drop_last : bool, default False
        With several ranks, drop the last batches instead of repeating some so every rank has
        the same number.
    seed : int, default 0
    rank, world_size : int, optional
        For several GPUs: rank r takes batches r, r + world_size, .... Read from
        ``torch.distributed`` if not given.

    Raises
    ------
    ValueError
        If neither ``batch_size`` nor ``max_points`` is given, or ``rank`` is out of range.

    Notes
    -----
    ``state_dict()`` and ``load_state_dict()`` on the :class:`Loader` resume part way through an
    epoch.
    """

    def __init__(
        self,
        dataset: LightCurveDataset,
        batch_size: int | None = 256,
        max_points: int | None = None,
        shuffle: bool = True,
        balance: Balance | None = None,
        bucket: bool = False,
        bucket_chunk: int = 64,
        drop_last: bool = False,
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
    ):
        if batch_size is None and max_points is None:
            raise ValueError("give batch_size, max_points or both")
        if rank is None or world_size is None:
            dist = torch.distributed
            on = dist.is_available() and dist.is_initialized()
            rank = (dist.get_rank() if on else 0) if rank is None else rank
            world_size = (dist.get_world_size() if on else 1) if world_size is None else world_size
        if not 0 <= rank < world_size:
            raise ValueError("rank must be between 0 and world_size - 1")
        self.lengths = dataset.lengths
        self.batch_size, self.max_points = batch_size, max_points
        self.shuffle, self.balance, self.bucket, self.bucket_chunk = (
            shuffle,
            balance,
            bucket,
            bucket_chunk,
        )
        self.drop_last, self.seed, self.rank, self.world_size = (
            drop_last,
            int(seed),
            rank,
            world_size,
        )
        self.epoch, self.skip = 0, 0
        self._expected = None
        self._groups = None
        if balance is not None:
            sm = dataset.survey_sets() if "survey" in balance.by else None
            self._expected = balance.expected_counts(
                dataset.store, dataset.objects, None if sm is None else _full(sm, dataset)
            )
            self._groups = balance.groups(
                dataset.store, dataset.objects, None if sm is None else _full(sm, dataset)
            )
        self._cache: tuple[int | None, list | None] = (None, None)

    def set_epoch(self, epoch: int) -> None:
        """Choose the epoch; each epoch has a different order.

        Parameters
        ----------
        epoch : int
        """
        self.epoch = int(epoch)

    def _order(self, rng) -> np.ndarray:
        n = len(self.lengths)
        if self._expected is not None:
            return Balance.draw(self._expected, rng, self._groups)
        return rng.permutation(n) if self.shuffle else np.arange(n)

    def _split(self, lengths) -> list[np.ndarray]:
        """Cut a run of objects with these lengths into batches; returns positions in the run."""
        order = np.arange(len(lengths))
        if self.max_points is None:  # then batch_size is set
            size = cast(int, self.batch_size)
            return [order[i : i + size] for i in range(0, len(order), size)]
        out, start, longest = [], 0, 0
        cap = self.batch_size or len(order)
        lens = np.maximum(lengths, 1)
        for i, n in enumerate(lens):
            longest_new = max(longest, n)
            if i > start and (longest_new * (i - start + 1) > self.max_points or i - start >= cap):
                out.append(order[start:i])
                start, longest_new = i, n
            longest = longest_new
        if start < len(order):
            out.append(order[start:])
        return out

    def batches(self, epoch: int | None = None) -> list[list[tuple]]:
        """Batches of this rank for an epoch.

        Parameters
        ----------
        epoch : int, optional
            Default: the current epoch.

        Returns
        -------
        list of list of tuple
            Each batch is a list of (position, epoch, slot) keys.
        """
        epoch = self.epoch if epoch is None else epoch
        if self._cache[0] == epoch:
            return cast(list, self._cache[1])
        rng = _rng(self.seed, epoch, "order")
        order = self._order(rng)
        # place in the epoch: repeats of one object get different augmentations
        slot_of = np.arange(len(order))
        if self.bucket:
            step = self.bucket_chunk * (self.batch_size or 64)
            parts = []
            for a in range(0, len(order), step):
                ch = slice(a, a + step)
                srt = np.argsort(self.lengths[order[ch]], kind="stable")
                parts.append(np.arange(a, min(a + step, len(order)))[srt])
            perm = np.concatenate(parts) if parts else np.zeros(0, np.int64)
            order, slot_of = order[perm], slot_of[perm]
        cuts = self._split(self.lengths[order])
        if self.bucket or self.max_points is not None:
            cuts = [cuts[i] for i in rng.permutation(len(cuts))]  # mix short and long batches
        if (
            self.drop_last
            and self.batch_size
            and self.max_points is None
            and cuts
            and len(cuts[-1]) < self.batch_size
        ):
            cuts = cuts[:-1]
        w = self.world_size
        if w > 1 and cuts:
            if self.drop_last:
                cuts = cuts[: len(cuts) // w * w]
            else:
                cuts = cuts + cuts[: (-len(cuts)) % w]
        mine = cuts[self.rank :: w]
        out = [[(int(order[i]), epoch, int(slot_of[i])) for i in c] for c in mine]
        self._cache = (epoch, out)
        return out

    def __iter__(self):
        b = self.batches()
        skip, self.skip = self.skip, 0
        yield from b[skip:]

    def __len__(self) -> int:
        return len(self.batches()) - self.skip


def _full(sm, dataset):
    """Survey masks indexed by the store's object number (as Balance expects)."""
    full = np.zeros(len(dataset.store), np.int64)
    full[dataset.objects] = sm
    return full


class Loader:
    """A DataLoader that knows its epoch and position, so training can stop and resume.

    Iterating runs one epoch; the next iteration runs the next epoch (or call
    :meth:`set_epoch`). Usually made by :func:`make_loader`.

    Parameters
    ----------
    dataset : LightCurveDataset
    sampler : BatchSampler
    **dl_kwargs
        Passed to ``torch.utils.data.DataLoader`` (``num_workers``, ``pin_memory``, ...).
    """

    def __init__(self, dataset: LightCurveDataset, sampler: BatchSampler, **dl_kwargs: Any):
        self.dataset, self.sampler = dataset, sampler
        self.loader = torch.utils.data.DataLoader(
            dataset, batch_sampler=sampler, collate_fn=_identity, **dl_kwargs
        )
        self._done = 0

    def set_epoch(self, epoch: int) -> None:
        """Start the given epoch from its first batch.

        Parameters
        ----------
        epoch : int
        """
        self.sampler.set_epoch(epoch)
        self._done = 0

    @property
    def epoch(self) -> int:
        """The current epoch."""
        return self.sampler.epoch

    def __len__(self) -> int:
        return len(self.sampler.batches())

    def __iter__(self):
        self._done = self.sampler.skip
        for b in self.loader:
            self._done += 1
            yield b
        self.sampler.set_epoch(self.sampler.epoch + 1)
        self._done = 0

    def state_dict(self) -> dict:
        """Where training is, to resume later.

        Returns
        -------
        dict
            ``epoch``, ``batches_done`` and ``seed``.
        """
        return {"epoch": self.sampler.epoch, "batches_done": self._done, "seed": self.sampler.seed}

    def load_state_dict(self, state: dict) -> None:
        """Resume where :meth:`state_dict` was saved: the next iteration skips the batches done.

        Parameters
        ----------
        state : dict
            From :meth:`state_dict`.

        Raises
        ------
        ValueError
            If the state was saved with a different seed.
        """
        if state.get("seed", self.sampler.seed) != self.sampler.seed:
            raise ValueError("this state was saved with a different seed")
        self.sampler.set_epoch(state["epoch"])
        self.sampler.skip = int(state["batches_done"])
        self._done = self.sampler.skip


def make_loader(
    export_dir: str | Path,
    split: str = "train",
    batch_size: int | None = 256,
    max_points: int | None = None,
    targets: Iterable[str | Target] | None = None,
    columns: Iterable[str] | None = None,
    balance: Balance | Sequence[str] | str | None = None,
    shuffle: bool | None = None,
    bucket: bool = False,
    padded: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    in_memory: bool | str = False,
    survey_dropout: float = 0.0,
    band_dropout: float = 0.0,
    surveys: Iterable[str] | None = None,
    drop_surveys: Iterable[str] | None = None,
    bands: Iterable[str] | None = None,
    drop_bands: Iterable[str] | None = None,
    min_points: int = 1,
    standardize: Iterable[str] | None = None,
    seed: int = 0,
    rank: int | None = None,
    world_size: int | None = None,
    drop_last: bool = False,
    transforms: Iterable[Transform] | None = None,
    allow_broken_targets: bool = False,
    views: Iterable[View] | None = None,
    keep_base: bool = True,
    **dataloader_kwargs: Any,
) -> Loader:
    """Make a :class:`Loader` for one split of an export.

    Parameters
    ----------
    export_dir : str or Path
        The export folder.
    split : {"train", "val", "test"}, default "train"
    batch_size, max_points, bucket, drop_last, seed, rank, world_size
        Batch settings; see :class:`BatchSampler`.
    targets, columns, surveys, drop_surveys, bands, drop_bands, min_points
        Which data; see :class:`LightCurveDataset`.
    standardize, padded, in_memory, transforms, allow_broken_targets, views, keep_base
        How batches are built; see :class:`LightCurveDataset`.
    balance : Balance or list of str, optional
        A :class:`~elynx_data.balance.Balance`, or a list of keys (``["class", "redshift"]``)
        for ``Balance(by=keys)``.
    shuffle : bool, optional
        Default: True for "train", False otherwise.
    survey_dropout, band_dropout : float, default 0.0
        For training only.
    num_workers : int, default 0
        Worker processes (started with ``spawn``).
    pin_memory : bool, default False
    **dataloader_kwargs
        Passed to ``torch.utils.data.DataLoader``.

    Returns
    -------
    Loader

    Raises
    ------
    ValueError
        For ``in_memory="cuda"`` with workers, and the errors of the dataset and sampler.

    Examples
    --------
    >>> train = make_loader("output/exports/my_export", "train", batch_size=None,
    ...                     max_points=65536, bucket=True)
    >>> for batch in train:
    ...     loss = model(batch["flux"], batch["mask"], batch["class"])
    """
    bal = (
        Balance(by=[balance] if isinstance(balance, str) else list(balance))
        if isinstance(balance, (list, tuple, str))
        else cast("Balance | None", balance)
    )
    if shuffle is None:
        shuffle = split == "train"
    if in_memory == "cuda" and num_workers:
        raise ValueError("in_memory='cuda' builds batches on the GPU: use num_workers=0")
    ds = LightCurveDataset(
        export_dir,
        split,
        columns=columns,
        targets=targets,
        surveys=surveys,
        drop_surveys=drop_surveys,
        bands=bands,
        drop_bands=drop_bands,
        min_points=min_points,
        survey_dropout=survey_dropout,
        band_dropout=band_dropout,
        standardize=standardize,
        in_memory=in_memory,
        padded=padded,
        seed=seed,
        transforms=transforms,
        allow_broken_targets=allow_broken_targets,
        views=views,
        keep_base=keep_base,
    )
    sampler = BatchSampler(
        ds,
        batch_size=batch_size,
        max_points=max_points,
        shuffle=shuffle,
        balance=bal,
        bucket=bucket,
        drop_last=drop_last,
        seed=seed,
        rank=rank,
        world_size=world_size,
    )
    if num_workers:
        dataloader_kwargs.setdefault("persistent_workers", False)
    return Loader(ds, sampler, num_workers=num_workers, pin_memory=pin_memory, **dataloader_kwargs)


def leave_out(
    export_dir: str | Path, survey: str | None = None, band: str | None = None, **kwargs: Any
) -> dict:
    """Loaders for a "new survey" test.

    Train and validate without one survey (or one band, e.g. "LSST:y"), then test on the same
    test objects twice: with only the surveys used in training, and with only the left-out
    survey or band. Objects with no points left in a loader are skipped. The band table still
    describes the left-out bands, so a model that reads band descriptions can be run on them.

    Parameters
    ----------
    export_dir : str or Path
    survey : str, optional
        Survey to leave out.
    band : str, optional
        Or a band to leave out.
    **kwargs
        Passed to :func:`make_loader` for every loader.

    Returns
    -------
    dict of str to Loader
        ``train``, ``val``, ``test_seen`` and ``test_unseen``.

    Raises
    ------
    ValueError
        Unless exactly one of ``survey`` and ``band`` is given.
    """
    if (survey is None) == (band is None):
        raise ValueError("give either survey or band")
    out_kw = {"drop_surveys": [survey]} if survey else {"drop_bands": [band]}
    in_kw = {"surveys": [survey]} if survey else {"bands": [band]}
    train_kw = {k: v for k, v in kwargs.items()}
    eval_kw = {
        k: v
        for k, v in kwargs.items()
        if k not in ("balance", "survey_dropout", "band_dropout", "transforms")
    }
    hide = [t for t in kwargs.get("transforms") or [] if getattr(t, "hides", False)]
    # the task (interpolation or forecasting) applies to every loader; augmentations only to
    # training
    if hide:
        eval_kw["transforms"] = hide
    return {
        "train": make_loader(export_dir, "train", **out_kw, **train_kw),
        "val": make_loader(export_dir, "val", **out_kw, **eval_kw),
        "test_seen": make_loader(export_dir, "test", **out_kw, **eval_kw),
        "test_unseen": make_loader(export_dir, "test", **in_kw, **eval_kw),
    }


def cross_survey(
    export_dir: str | Path,
    train_surveys: Iterable[str],
    test_surveys: Iterable[str],
    val_surveys: Iterable[str] | None = None,
    **kwargs: Any,
) -> dict:
    """Loaders for a test on surveys never seen in training.

    Train on some surveys, then test the test objects twice: with the training surveys, and with
    the unseen test surveys. Like :func:`leave_out`, for many surveys at once (e.g. made-up
    surveys split with :func:`elynx_data.splits.split_surveys`). Objects with no points left in a
    loader are skipped. The band table still describes every band, so a model that reads band
    descriptions (survey cards) can be run on the unseen surveys.

    Parameters
    ----------
    export_dir : str or Path
    train_surveys : list of str
        Surveys for training (and for ``test_seen``).
    test_surveys : list of str
        Unseen surveys for ``test_unseen``.
    val_surveys : list of str, optional
        Surveys for validation (default: the training surveys). Give unseen surveys here to
        choose a model by how well it does on new surveys.
    **kwargs
        Passed to :func:`make_loader` for every loader (balancing, dropout and augmentations only
        for training).

    Returns
    -------
    dict of str to Loader
        ``train``, ``val``, ``test_seen`` and ``test_unseen``.

    Raises
    ------
    ValueError
        If a test survey is also a training survey.

    Warns
    -----
    UserWarning
        If the survey cards of a test or validation survey have band features outside the
        range seen in training (see :func:`elynx_data.checks.card_coverage`).
    """
    train_s, test_s = list(train_surveys), list(test_surveys)
    val_s = list(val_surveys) if val_surveys is not None else train_s
    both = sorted(set(train_s) & set(test_s))
    if both:
        raise ValueError(f"surveys {both} are both training and test surveys")
    from elynx_data.checks import card_coverage_warning

    msg = card_coverage_warning(
        export_dir, train_s, sorted(set(test_s) | set(val_s) - set(train_s))
    )
    if msg:
        warnings.warn(msg, stacklevel=2)
    eval_kw = {
        k: v
        for k, v in kwargs.items()
        if k not in ("balance", "survey_dropout", "band_dropout", "transforms")
    }
    hide = [t for t in kwargs.get("transforms") or [] if getattr(t, "hides", False)]
    if hide:
        eval_kw["transforms"] = hide
    return {
        "train": make_loader(export_dir, "train", surveys=train_s, **kwargs),
        "val": make_loader(export_dir, "val", surveys=val_s, **eval_kw),
        "test_seen": make_loader(export_dir, "test", surveys=train_s, **eval_kw),
        "test_unseen": make_loader(export_dir, "test", surveys=test_s, **eval_kw),
    }
