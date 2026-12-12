"""A data module whose batches can be fed straight into SELDON.

`SELDON <https://github.com/skai-institute/seldon>`_ trains on batches made by its
``FlexibleLightCurveDataLoader`` (``TAE/datasets/lightcurve_dataloader2.py``): items from its
``LightCurvePreprocessor`` (``TAE/datasets/lightcurve_preprocessor.py``) put together by
``enhanced_collate_fn`` (``TAE/datasets/lightcurve_dataset.py``). :class:`SeldonDataModule` has the
same methods and the attributes SELDON's training code reads, and its batches have the same keys,
shapes and dtypes, but the light curves come from an ``elynx_data`` export and its loaders: splits,
balancing, augmentations and point hiding are ours. Written against SELDON commit ``4d4b907`` and
updated to commit ``575c4d6`` (``redshift_error``, and views with ``num_views``).

How a batch is built (SELDON's names in quotes):

- The **full** light curve ("x_input_full", "time_full", ...) is every point of the object after
  our transforms, hidden points included, in time order. Longer curves are cut to a window of
  ``max_length`` points (a random window in training, the first one otherwise), as SELDON does.
- The **part** ("x_input", "band_idx") is what the model sees: the points our transforms leave
  visible (all of them without a hiding transform such as
  :class:`~elynx_data.transforms.Interpolate` or :class:`~elynx_data.transforms.Forecast`), at most
  the first ``max_points``. "in_sample_mask" marks them in the full curve.
- Rows are ``[time, flux, flux_err]``, plus the detection flag with ``include_meta_data=True``.
  Padding repeats the last row (SELDON pads with ``mode="edge"``); band numbers, masks, weights and
  detection flags are padded with 0.
- Time: days since the first visible point, divided by ``t_max`` (``time_normalization="std"``),
  plus ``t_offset``.
- Flux (optional, SELDON's defaults): ``log_flux`` maps flux to ``sign(f) log10(1 + |f|)``, and
  ``flux_normalization="minmax"`` divides by the log of the largest training flux and subtracts
  0.5.
  ``dataset.inverse_transform`` undoes both. Set both off to get FLUXCAL.

SELDON's own augmentations are not reimplemented: use ``elynx_data`` transforms (``transforms=``)
and balancing (``balance=``) instead.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch

from elynx_data.torch_data import Loader, make_loader

try:  # a LightningDataModule when Lightning is installed, a plain class otherwise
    from lightning.pytorch import LightningDataModule as _Base  # type: ignore[import-not-found]
except ImportError:  # pragma: no cover - depends on the environment
    try:
        from pytorch_lightning import LightningDataModule as _Base  # type: ignore[import-not-found]
    except ImportError:
        _Base = object

# SELDON's default band index map (legacy_band_index_map / BAND_IDX_MAP, BSD-3-Clause).
SELDON_BANDS: dict[str, int] = {
    "g": 0, "r": 1, "i": 2, "z": 3, "y": 4, "u": 5,
    "F062": 6, "F087": 7, "F106": 8, "F129": 9, "F146": 10, "F158": 11, "F184": 12, "F213": 13,
    "F070W": 14, "F090W": 15, "F115W": 16, "F140M": 17, "F150W": 18, "F150W2": 19, "F162M": 20,
    "F164N": 21, "F182M": 22, "F187N": 23, "F200W": 24, "F210M": 25, "F212N": 26, "F250M": 27,
    "F277W": 28, "F300M": 29, "F322W2": 30, "F323N": 31, "F335M": 32, "F356W": 33, "F360M": 34,
    "F405N": 35, "F410M": 36, "F430M": 37, "F444W": 38, "F460M": 39, "F466N": 40, "F470N": 41,
    "F480M": 42,
}  # fmt: skip

REDSHIFTS = ("photoz", "best", "true")


def seldon_band_key(name: str) -> str:
    """The name SELDON looks up in its band map: one-letter names are lower-cased.

    Parameters
    ----------
    name : str

    Returns
    -------
    str
    """
    return name.lower() if len(name) == 1 else name


class SemilogTransform:
    """``sign(f) log10(1 + |f|)`` and its inverse (SELDON's ``SemilogTransform``)."""

    def transform(self, data: Any, error: Any = None) -> Any:
        """Forward transform; with ``error``, returns ``(data, error)``.

        Parameters
        ----------
        data : numpy.ndarray or torch.Tensor
            Fluxes.
        error : numpy.ndarray or torch.Tensor, optional
            Their errors.

        Returns
        -------
        array, or (array, array) with ``error``
        """
        mod = torch if isinstance(data, torch.Tensor) else np
        new = mod.sign(data) * mod.log10(1 + mod.abs(data))
        if error is None:
            return new
        return new, error / (mod.abs(data) + 1) / np.log(10)

    def inverse_transform(self, data: Any, error: Any = None) -> Any:
        """Inverse transform; with ``error``, returns ``(data, error)``.

        Parameters
        ----------
        data : numpy.ndarray or torch.Tensor
            Fluxes (transformed).
        error : numpy.ndarray or torch.Tensor, optional
            Their errors.

        Returns
        -------
        array, or (array, array) with ``error``
        """
        mod = torch if isinstance(data, torch.Tensor) else np
        new = mod.sign(data) * (10 ** mod.abs(data) - 1)
        if error is None:
            return new
        return new, error * (mod.abs(new) + 1) * np.log(10)


class MaxTransform:
    """``f / max_value - 0.5`` and its inverse (SELDON's ``MaxTransform``).

    Parameters
    ----------
    max_value : float
    """

    def __init__(self, max_value: float | np.floating):
        self.max_value = max_value

    def transform(self, data: Any, error: Any = None) -> Any:
        """Forward transform; with ``error``, returns ``(data, error)``.

        Parameters
        ----------
        data : numpy.ndarray or torch.Tensor
            Fluxes.
        error : numpy.ndarray or torch.Tensor, optional
            Their errors.

        Returns
        -------
        array, or (array, array) with ``error``
        """
        new = data / self.max_value - 0.5
        return new if error is None else (new, error / self.max_value)

    def inverse_transform(self, data: Any, error: Any = None) -> Any:
        """Inverse transform; with ``error``, returns ``(data, error)``.

        Parameters
        ----------
        data : numpy.ndarray or torch.Tensor
            Fluxes (transformed).
        error : numpy.ndarray or torch.Tensor, optional
            Their errors.

        Returns
        -------
        array, or (array, array) with ``error``
        """
        new = (data + 0.5) * self.max_value
        return new if error is None else (new, error * self.max_value)


class SeldonDatasetInfo:
    """What SELDON's code reads from ``datamodule.dataset``: the flux transforms and sizes.

    Parameters
    ----------
    transforms : list
        Flux transforms, applied in order.
    max_length, max_points : int
    n_objects : int
        Objects in the training split.
    """

    def __init__(self, transforms: list, max_length: int, max_points: int, n_objects: int):
        self.transforms = transforms
        self.max_length, self.max_points, self.n_objects = max_length, max_points, n_objects
        self.semilog_transform = next(
            (t for t in transforms if isinstance(t, SemilogTransform)), None
        )
        self.flux_normalizer = next(
            (t for t in transforms if isinstance(t, MaxTransform)), MaxTransform(1.0)
        )

    def __len__(self) -> int:
        return self.n_objects

    def transform(self, data: Any, error: Any = None) -> Any:
        """Apply the flux transforms (returns ``(data, error)`` when ``error`` is given).

        Parameters
        ----------
        data : numpy.ndarray or torch.Tensor
            Fluxes.
        error : numpy.ndarray or torch.Tensor, optional
            Their errors.

        Returns
        -------
        array, or (array, array) with ``error``
        """
        for t in self.transforms:
            out = t.transform(data, error)
            data, error = out if error is not None else (out, None)
        return data if error is None else (data, error)

    def inverse_transform(self, data: Any, error: Any = None) -> Any:
        """Undo the flux transforms (returns ``(data, error)`` when ``error`` is given).

        Parameters
        ----------
        data : numpy.ndarray or torch.Tensor
            Fluxes (transformed).
        error : numpy.ndarray or torch.Tensor, optional
            Their errors.

        Returns
        -------
        array, or (array, array) with ``error``
        """
        for t in self.transforms[::-1]:
            out = t.inverse_transform(data, error)
            data, error = out if error is not None else (out, None)
        return data if error is None else (data, error)


def _time_spans(st: Any) -> np.ndarray:
    """Last minus first time of every object in a point store [days] (0 without points)."""
    span = np.zeros(st.n_objects)
    for s, p in enumerate(st._points):
        sel = np.nonzero((st.shard_of == s) & (st.hi > st.lo))[0]
        if not len(sel):
            continue
        t = np.asarray(p["time"], dtype=np.float64)
        lo, hi = st.lo[sel], st.hi[sel]
        order = np.argsort(lo)
        lo, hi, sel = lo[order], hi[order], sel[order]
        # objects are stored back to back, so reduceat over their starts gives per-object values
        starts = np.unique(np.concatenate([lo, hi]))
        starts = starts[starts < len(t)]
        mx, mn = np.maximum.reduceat(t, starts), np.minimum.reduceat(t, starts)
        k = np.searchsorted(starts, lo)
        span[sel] = mx[k] - mn[k]
    return span


class SeldonLoader:
    """Iterates over an ``elynx_data`` loader and turns each batch into a SELDON batch.

    Made by :class:`SeldonDataModule`; ``len()`` is the number of batches.

    Parameters
    ----------
    module : SeldonDataModule
    loader : Loader
        The ``elynx_data`` loader.
    train : bool
        Training batches (random windows for long light curves).
    seed : int
    """

    def __init__(self, module: SeldonDataModule, loader: Loader, train: bool, seed: int):
        self.module, self.loader, self.train = module, loader, train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.loader)

    def set_epoch(self, epoch: int) -> None:
        """Pass the epoch on to the ``elynx_data`` loader (new shuffling and augmentations).

        Parameters
        ----------
        epoch : int
        """
        self.loader.set_epoch(epoch)

    def __iter__(self) -> Iterator[dict]:
        for b in self.loader:
            yield self.module.to_seldon(b, self.train, self.rng)


class SeldonDataModule(_Base):
    """Drop-in replacement for SELDON's ``FlexibleLightCurveDataLoader``, built on an export.

    Parameters
    ----------
    export_dir : str or Path
        An ``elynx_data`` export with point columns ``time``, ``flux``, ``flux_err`` and ``band``
        (and ``detected`` for ``include_meta_data``).
    batch_size : int, default 32
    num_workers : int, default 0
    min_points : int, default 5
        Objects with fewer points are left out.
    max_points : int, default 100
        Most points in the part the model sees ("x_input").
    max_length : int, default 400
        Most points in the full light curve ("x_input_full").
    t_max : float or "infer", default 200
        Time scale [days]; "infer" uses the spread of the training light curves' time spans, as
        SELDON does.
    time_normalization : {"std", "none"}, default "std"
        "std" divides times by ``t_max``.
    t_offset : float, default 0.0
        Added to the scaled times.
    log_flux : bool, default True
    flux_normalization : {"minmax", None}, default "minmax"
    include_meta_data : bool, default False
        Adds the detection flag (a 4th column and "detection_flag"), "redshift" and
        "redshift_error".
    redshift : {"photoz", "best", "true"}, default "photoz"
        The redshift in batches: the host photo-z (export with ``objects=["photoz"]``), the spec-z
        when the export has one and the photo-z otherwise ("best", like ``REDSHIFT_FINAL``), or the
        true redshift ("true", export with the ``redshift`` target; for tests only).
    band_names : {"plain", "survey"}, default "plain"
        "plain" uses SELDON's default band map (``g``, ``F062``, ...): surveys that share a band
        letter share its number, and bands not in the map are refused. "survey" numbers every
        ``SURVEY_band`` (sorted names, like SELDON's ``BandIndexMap(mode="strings")``).
    band_index_map : dict, optional
        Your own {band name: number}; replaces the one ``band_names`` picks.
    surveys : list of str, optional
        Only these surveys' points.
    balance, transforms
        Passed to the training loader (``elynx_data`` balancing and augmentations); hiding
        transforms are also used for validation and test, like ``make_loader`` does.
    num_views : int, default 1
        With more than 1, every batch also has SELDON's views (``num_views`` in its config): a
        global view of the whole light curve (keys ending in ``_g0``) and ``num_views`` local views
        (``_v0``, ``_v1``, ...). All views start at the first visible point of the main view and
        share its time zero, as in SELDON. Each local view keeps a random part of the points: up
        to a random time, a random set of bands, a random fraction of the points, or all but a
        random stretch of time (one of the four, chosen at random for each object and view).
    seed : int, default 0
    drop_last : bool, default True
        For training and validation (SELDON drops the last short batch there; never for test).
    **loader_kwargs
        Passed to :func:`~elynx_data.torch_data.make_loader` (for example ``in_memory``).

    Raises
    ------
    ValueError
        For unknown choices, or bands that the band map can't number.
    """

    def __init__(
        self,
        export_dir: str | Path,
        batch_size: int = 32,
        num_workers: int = 0,
        min_points: int = 5,
        max_points: int = 100,
        max_length: int = 400,
        t_max: float | str = 200,
        time_normalization: str = "std",
        t_offset: float = 0.0,
        log_flux: bool = True,
        flux_normalization: str | None = "minmax",
        include_meta_data: bool = False,
        redshift: str = "photoz",
        band_names: str = "plain",
        band_index_map: dict[str, int] | None = None,
        surveys: list[str] | None = None,
        balance: Any = None,
        transforms: list | None = None,
        num_views: int = 1,
        seed: int = 0,
        drop_last: bool = True,
        **loader_kwargs: Any,
    ):
        super().__init__()
        if band_names not in ("plain", "survey"):
            raise ValueError(f"band_names must be 'plain' or 'survey', not {band_names!r}")
        if redshift not in REDSHIFTS:
            raise ValueError(f"redshift must be one of {REDSHIFTS}, not {redshift!r}")
        if flux_normalization not in ("minmax", None):
            raise ValueError("flux_normalization must be 'minmax' or None")
        self.export_dir = Path(export_dir)
        self.batch_size, self.num_workers = int(batch_size), int(num_workers)
        self.min_points, self.max_points, self.max_length = min_points, max_points, max_length
        self.t_max: float | str = t_max
        self.time_normalization, self.t_offset = time_normalization, float(t_offset)
        self.log_flux, self.flux_normalization = log_flux, flux_normalization
        self.include_meta_data, self.redshift = include_meta_data, redshift
        self.band_names, self.surveys = band_names, surveys
        self.user_band_map = band_index_map
        self.balance, self.transforms = balance, transforms
        if int(num_views) < 1:
            raise ValueError("num_views must be at least 1")
        self.num_views = int(num_views)
        self.seed, self.drop_last, self.loader_kwargs = seed, drop_last, loader_kwargs
        self.is_set_up = False

    # ------------------------------------------------------------------ setup
    def prepare_data(self) -> None:
        """Nothing to download (Lightning hook)."""

    def setup(self, stage: str | None = None) -> None:
        """Open the loaders and work out class map, weights and flux statistics.

        Parameters
        ----------
        stage : str, optional
            Ignored (Lightning hook).
        """
        if self.is_set_up:
            return
        columns = ["time", "flux", "flux_err", "band"] + (
            ["detected"] if self.include_meta_data else []
        )
        targets = ["class"] + (["redshift"] if self.redshift == "true" else [])
        common = dict(
            batch_size=self.batch_size,
            columns=columns,
            targets=targets,
            min_points=self.min_points,
            surveys=self.surveys,
            num_workers=self.num_workers,
            seed=self.seed,
            **self.loader_kwargs,
        )
        hide = [t for t in self.transforms or [] if getattr(t, "hides", False)]
        self._loaders = {
            "train": make_loader(
                self.export_dir,
                "train",
                balance=self.balance,
                transforms=self.transforms,
                drop_last=self.drop_last,
                **common,
            ),
            "val": make_loader(
                self.export_dir, "val", transforms=hide or None, drop_last=self.drop_last, **common
            ),
            "test": make_loader(
                self.export_dir, "test", transforms=hide or None, drop_last=False, **common
            ),
        }
        train = self._loaders["train"].dataset
        man = train.manifest
        st = train.store
        if self.include_meta_data and "detected" not in st.point_columns:
            raise ValueError(
                "include_meta_data needs the 'detected' point column: export with "
                "Prepare(points=[..., 'detected'])"
            )
        self._init_bands(man, st)
        self._init_classes(man, st)
        self._init_redshift(man)
        self._init_flux_stats(st)
        self.dataset = SeldonDatasetInfo(
            self._flux_transforms, self.max_length, self.max_points, st.n_objects
        )
        self.is_set_up = True

    def _init_bands(self, man: dict, st: Any) -> None:
        pairs = [(b["survey"], b["band"]) for b in man["bands"]]
        if self.user_band_map is not None:
            bmap = dict(self.user_band_map)
            names = [f"{s}_{b}" if f"{s}_{b}" in bmap else seldon_band_key(b) for s, b in pairs]
        elif self.band_names == "survey":
            names = [f"{s}_{b}" for s, b in pairs]
            bmap = {n: k for k, n in enumerate(sorted(set(names)))}
        else:
            names = [seldon_band_key(b) for s, b in pairs]
            bmap = dict(SELDON_BANDS)
        used = set(self.surveys) if self.surveys else {s for s, _ in pairs}
        missing = sorted(
            f"{s}:{b}"
            for (s, b), n in zip(pairs, names, strict=True)
            if s in used and n not in bmap
        )
        if missing:
            raise ValueError(
                f"bands not in the band map: {', '.join(missing)}; use band_names='survey', "
                "pass band_index_map, or leave those surveys out (surveys=[...])"
            )
        self.band_index_map = bmap
        self.index_band_map = {v: k for k, v in bmap.items()}
        self._band_lookup = torch.tensor([bmap.get(n, 0) for n in names], dtype=torch.long)
        # band weights from the training points: n_points / count / n_bands (SELDON's formula)
        band = np.asarray(np.concatenate([p["band"] for p in st._points])).astype(np.int64)
        if self.surveys:
            keep = np.isin(
                np.asarray(st.survey_of_band)[band],
                [st.surveys.index(s) for s in self.surveys if s in st.surveys],
            )
            band = band[keep]
        sidx = self._band_lookup.numpy()[band]
        counts = np.bincount(sidx, minlength=max(bmap.values()) + 1)
        n_bands = int((counts > 0).sum()) or 1
        self.band_weights = {
            k: (len(sidx) / counts[k] / n_bands if counts[k] else 1.0) for k in range(len(counts))
        }
        self._band_weight_lookup = torch.tensor(
            [self.band_weights[k] for k in range(len(counts))], dtype=torch.float64
        )
        try:
            import matplotlib.colors as mcolors
            import matplotlib.pyplot as plt

            cmap = plt.colormaps["nipy_spectral_r"]
            rgba = cmap(np.linspace(0, 1, len(self.index_band_map) // 2 + 2))
            self.band_index_to_colors: list[str] | None = (
                [mcolors.to_hex(c) for c in rgba[::2]]
                + [mcolors.to_hex(c) for c in rgba[::-2]]
                + [mcolors.to_hex(c) for c in rgba[1::2]]
                + [mcolors.to_hex(c) for c in rgba[1::][::-2]]
            )
        except ImportError:  # pragma: no cover
            self.band_index_to_colors = None

    def _init_classes(self, man: dict, st: Any) -> None:
        labels = list(man["class_map"]["labels"])
        self._label_names = labels
        counts = np.bincount(np.asarray(st.objects["target.class"]), minlength=len(labels))
        names = sorted(labels)
        self.class_label_names = names
        self.class_map = {n: k for k, n in enumerate(names)}
        self.label2class = {k: n for n, k in self.class_map.items()}
        n = int(counts.sum())
        self.class_counts = {lab: int(counts[i]) + 1 for i, lab in enumerate(labels)}
        self.class_weights = {lab: n / self.class_counts[lab] / len(labels) for lab in labels}

    def _init_redshift(self, man: dict) -> None:
        cols = list(man.get("object_columns") or [])
        self._z_col = self._zs_col = self._ze_col = self._zse_col = None
        if not self.include_meta_data or self.redshift == "true":
            return
        if "HOSTGAL_PHOTOZ" not in cols:
            raise ValueError(
                "redshift='photoz'/'best' needs the host photo-z: export with "
                "Prepare(objects=['photoz', ...]) or use redshift='true'"
            )
        self._z_col = cols.index("HOSTGAL_PHOTOZ")
        if "HOSTGAL_PHOTOZ_ERR" in cols:
            self._ze_col = cols.index("HOSTGAL_PHOTOZ_ERR")
        if self.redshift == "best" and "HOSTGAL_SPECZ" in cols:
            self._zs_col = cols.index("HOSTGAL_SPECZ")
            if "HOSTGAL_SPECZ_ERR" in cols:
                self._zse_col = cols.index("HOSTGAL_SPECZ_ERR")

    def _init_flux_stats(self, st: Any) -> None:
        flux = np.asarray(np.concatenate([p["flux"] for p in st._points]), dtype=np.float64)
        self.flux_stats = {
            "min": float(flux.min()),
            "max": float(flux.max()),
            "mean": float(flux.mean()),
            "std": float(flux.std()),
        }
        if self.t_max == "infer":
            self.t_max = float(2 * _time_spans(st).std() / 2)  # SELDON's formula
        self.flux_stats["t_max"] = float(self.t_max)
        tr: list = []
        if self.log_flux:
            tr.append(SemilogTransform())
        if self.flux_normalization == "minmax":
            mx = self.flux_stats["max"]
            mx = float(SemilogTransform().transform(np.float32(mx))) if self.log_flux else mx
            tr.append(MaxTransform(np.float32(mx)))
        self._flux_transforms = tr

    # ------------------------------------------------------------- loaders
    def train_dataloader(self) -> SeldonLoader:
        """Training batches (shuffled; balanced and augmented if asked)."""
        return SeldonLoader(self, self._loaders["train"], True, self.seed)

    def val_dataloader(self) -> SeldonLoader:
        """Validation batches."""
        return SeldonLoader(self, self._loaders["val"], False, self.seed + 1)

    def test_dataloader(self) -> SeldonLoader:
        """Test batches (the last short batch is kept)."""
        return SeldonLoader(self, self._loaders["test"], False, self.seed + 2)

    # ------------------------------------------------------------- batches
    def to_seldon(self, b: dict, train: bool, rng: np.random.Generator) -> dict:
        """Turn one ``elynx_data`` batch into a SELDON batch.

        Parameters
        ----------
        b : dict
            A batch from an ``elynx_data`` loader.
        train : bool
            Random windows for long light curves (training) or the first window.
        rng : numpy.random.Generator

        Returns
        -------
        dict
            The keys, shapes and dtypes of SELDON's ``enhanced_collate_fn`` (and, with
            ``num_views`` above 1, ``enhanced_collate_fn_n_views``).
        """
        n_len = self.max_length
        meta = self.include_meta_data
        keys = ["time", "flux", "flux_err", "band"] + (["detected"] if meta else [])
        cols = {k: b[k] for k in keys}
        mask, visible = b["mask"], b["mask"].clone()
        if "query_mask" in b:  # hidden points: in the full curve, not in the part
            cols = {k: torch.cat([cols[k], b["query_" + k]], 1) for k in keys}
            mask = torch.cat([mask, b["query_mask"]], 1)
            visible = torch.cat([visible, torch.zeros_like(b["query_mask"])], 1)
        n_obj, n_col = mask.shape
        dev = mask.device
        # time order, padding last
        key = torch.where(
            mask, cols["time"].double(), torch.full_like(cols["time"], np.inf).double()
        )
        order = torch.argsort(key, dim=1, stable=True)
        cols = {k: torch.gather(v, 1, order) for k, v in cols.items()}
        visible = torch.gather(visible, 1, order)
        n_full = mask.sum(1)
        # a window of at most n_len points
        extra = (n_full - n_len).clamp(min=0).cpu().numpy()
        start = (
            torch.as_tensor(rng.integers(0, extra + 1), device=dev)
            if train
            else torch.zeros(n_obj, dtype=torch.long, device=dev)
        )
        out, t0, i0 = self._assemble(cols, visible, n_full, start)

        labels = [self._label_names[int(c)] for c in b["class"]]
        scale = self.dataset.flux_normalizer.max_value
        common: dict[str, Any] = {
            "flux_norm_info": [["log", "log", "minmax", scale] for _ in range(n_obj)],
            "time_norm_info": [None] * n_obj,
            "raw_idx": [int(i) for i in b["index"]],
            "class_name": labels,
            "class_weight": torch.tensor([self.class_weights[n] for n in labels]),
            "time_sorted": None,
            "sequence_batch_mask": None,
        }
        if meta:
            common["redshift"] = self._redshift(b)
            common["redshift_error"] = self._redshift_error(b)
        out.update(common)
        if self.num_views > 1:
            # SELDON: every view starts at the main view's first visible point (t0)
            have = torch.arange(n_col, device=dev)[None, :] < n_full[:, None]
            views = [("_g0", have)] + [
                (f"_v{i}", self._view_mask(cols, have, i0, rng)) for i in range(self.num_views)
            ]
            rows = torch.arange(n_obj, device=dev)
            for suffix, vis in views:
                vis = vis.clone()
                vis[rows, i0] = have[rows, i0]  # the t0 point is always in the view
                o, _, _ = self._assemble(cols, vis, n_full, i0, t0=t0)
                o.update(common)
                out.update({k + suffix: v for k, v in o.items()})
        return out

    def _assemble(
        self,
        cols: dict,
        visible: torch.Tensor,
        n_full: torch.Tensor,
        start: torch.Tensor,
        t0: torch.Tensor | None = None,
    ) -> tuple[dict, torch.Tensor, torch.Tensor]:
        """Light-curve tensors of one view: a window from ``start`` and its visible points.

        ``cols`` are sorted by time with padding last; ``visible`` marks the points the view
        may show. Returns the tensors, the view's time zero and the position (in ``cols``) of its
        first visible point.
        """
        n_len, n_pts = self.max_length, self.max_points
        meta = self.include_meta_data
        n_obj, n_col = visible.shape
        dev = visible.device
        w = (n_full - start).clamp(min=0, max=n_len)
        pos = torch.arange(n_len, device=dev)
        valid = pos[None, :] < w[:, None]
        idx = (start[:, None] + pos[None, :]).clamp(max=max(n_col - 1, 0))
        win = {k: torch.gather(v, 1, idx) for k, v in cols.items()}
        part = torch.gather(visible, 1, idx) & valid
        # the part: visible points, at most the first n_pts; at least one point
        part &= torch.cumsum(part.long(), 1) <= n_pts
        none = part.sum(1) == 0
        part[none, 0] = valid[none, 0]
        n_part = part.sum(1)
        first = start + torch.argmax(part.long(), 1)
        # time: since the first visible point (or the given t0), scaled
        t = win["time"].double()
        if t0 is None:
            t0 = torch.where(part, t, torch.full_like(t, np.inf)).min(1).values
        t = t - t0[:, None]
        if self.time_normalization == "std":
            t = t / float(self.t_max)
            t = t + self.t_offset
        f, e = win["flux"].double(), win["flux_err"].double()
        f, e = self.dataset.transform(f, e)
        rows = [t, f, e] + ([win["detected"].double()] if meta else [])
        lc = torch.stack(rows, -1).float()  # (n_obj, n_len, C)
        # edge padding: rows past the end repeat the last row
        last = (w - 1).clamp(min=0)
        edge = torch.minimum(pos[None, :], last[:, None])
        lc_full = torch.gather(lc, 1, edge[..., None].expand(-1, -1, lc.shape[-1]))
        band_full = torch.where(valid, self._band_lookup.to(dev)[win["band"].long()], 0)
        bw = torch.where(
            valid,
            self._band_weight_lookup.to(dev)[band_full],
            torch.zeros((), dtype=torch.float64),
        )
        # part rows in order, edge padded to n_pts
        pkey = torch.where(
            part, pos[None, :].expand(n_obj, -1), torch.full_like(part, n_len, dtype=torch.long)
        )
        porder = torch.argsort(pkey, dim=1, stable=True)[:, :n_pts]
        if porder.shape[1] < n_pts:  # max_length < max_points
            porder = torch.cat([porder, porder[:, -1:].expand(-1, n_pts - porder.shape[1])], 1)
        ppos = torch.arange(n_pts, device=dev)
        pvalid = ppos[None, :] < n_part[:, None]
        plast = torch.gather(porder, 1, (n_part - 1).clamp(min=0)[:, None])
        porder = torch.where(pvalid, porder, plast)
        x_input = torch.gather(lc, 1, porder[..., None].expand(-1, -1, lc.shape[-1]))
        band_part = torch.where(pvalid, torch.gather(band_full, 1, porder), 0)
        out = {
            "x_input": x_input,
            "x_input_full": lc_full,
            "band_idx": band_part[..., None],
            "time_full": lc_full[..., 0:1],
            "flux_full": lc_full[..., 1:2],
            "flux_err_full": lc_full[..., 2:3],
            "band_idx_full": band_full[..., None],
            "in_sample_mask": part,
            "pad_mask_part": pvalid,
            "pad_mask_full": valid,
            "lengths": w.long(),
            "band_weight": bw,
        }
        if meta:
            out["detection_flag"] = torch.where(valid, win["detected"].float(), 0.0)
        return out, t0, first

    def _view_mask(
        self, cols: dict, have: torch.Tensor, i0: torch.Tensor, rng: np.random.Generator
    ) -> torch.Tensor:
        """Points one local view keeps (one of four random choices per object)."""
        n_obj, n_col = have.shape
        dev = have.device
        t = cols["time"].double()
        rows = torch.arange(n_obj, device=dev)
        tmin = t[rows, i0]
        tmax = torch.where(have, t, torch.full_like(t, -np.inf)).max(1).values
        span = (tmax - tmin).clamp(min=0)

        def u(lo: float, hi: float) -> torch.Tensor:
            return torch.as_tensor(rng.uniform(lo, hi, n_obj), device=dev, dtype=torch.float64)

        # 0: up to a random time; 1: a random set of bands; 2: a random fraction of the points;
        # 3: all but a random stretch of time
        cut = t <= (tmin + u(0.2, 1.0) * span)[:, None]
        band = cols["band"].long()
        n_band = int(band.max().item()) + 1 if band.numel() else 1
        keep_band = torch.as_tensor(rng.random((n_obj, n_band)) < 0.5, device=dev)
        bands = torch.gather(keep_band, 1, band.clamp(min=0))
        frac = torch.as_tensor(rng.random((n_obj, n_col)), device=dev) < u(0.3, 0.9)[:, None]
        length = u(0.1, 0.5) * span
        a = tmin + u(0.0, 1.0) * (span - length)
        erase = (t < a[:, None]) | (t > (a + length)[:, None])
        kind = torch.as_tensor(rng.integers(0, 4, n_obj), device=dev)[:, None]
        pick = torch.where(
            kind == 0, cut, torch.where(kind == 1, bands, torch.where(kind == 2, frac, erase))
        )
        return pick & have

    def _redshift_error(self, b: dict) -> torch.Tensor:
        n = len(b["class"])
        if self.redshift == "true" or self._ze_col is None:
            return torch.zeros(n, dtype=torch.float32)
        f = b["features"]
        e = f[:, self._ze_col].float()
        if self._zs_col is not None and self._zse_col is not None:
            zs = f[:, self._zs_col].float()
            fm = b.get("features_mask")
            ok = zs > 0 if fm is None else (zs > 0) & fm[:, self._zs_col]
            e = torch.where(ok, f[:, self._zse_col].float(), e)
        return e

    def _redshift(self, b: dict) -> torch.Tensor:
        if self.redshift == "true":
            return b["redshift"].float()
        f = b["features"]
        z = f[:, self._z_col].float()
        if self._zs_col is not None:
            zs = f[:, self._zs_col].float()
            fm = b.get("features_mask")
            ok = zs > 0 if fm is None else (zs > 0) & fm[:, self._zs_col]
            z = torch.where(ok, zs, z)
        return z
