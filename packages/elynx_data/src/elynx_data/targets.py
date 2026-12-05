"""Targets: what the model is asked to predict. Each target adds arrays to a batch.

Built in: ``ClassTarget`` ("class"), ``RedshiftTarget`` ("redshift"), ``NoiselessCurve``
("noiseless") and ``HostTarget`` ("host"). They read the targets stored in the export, so the
export must have been made with ``Prepare(targets=[...])``. Interpolation and forecasting targets
hide points instead: see ``elynx_data.transforms``.

Your own target: subclass ``Target`` and fill in ``__call__``. It gets the object numbers of a
batch and the ``PointStore`` (and, if it takes a third argument, the batch's ``FlatBatch`` after
the transforms), and returns
{name: numpy array with one row per object}. Example, a "is it a type Ia?" target::

    class IsIa(Target):
        name = "is_ia"
        def __call__(self, objects, store):
            names = store.manifest["class_map"]["labels"]
            return {"is_ia": store.objects["target.class"][objects] == names.index("SNIa")}
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Iterable

    from elynx_data.store import PointStore
    from elynx_data.transforms import FlatBatch


class Target:
    """Base class of targets: what a model learns to predict.

    A target turns the objects of a batch into one or more tensors in the batch. To make your
    own, subclass it, set ``name``, and write ``setup`` and ``__call__``.

    Attributes
    ----------
    name : str
        The batch key (for targets that give one tensor).
    """

    name = "target"

    def setup(self, store: PointStore) -> None:
        """Check that the export has what the target needs; called once before the first batch.

        Parameters
        ----------
        store : PointStore
        """

    def __call__(self, objects: np.ndarray, store: PointStore) -> dict:
        """Make the target values of a batch.

        Parameters
        ----------
        objects : numpy.ndarray
            Object numbers of the batch, in batch order.
        store : PointStore
            Where to read them from (``store.objects["target.<name>"]``, ...).

        Returns
        -------
        dict of str to numpy.ndarray or torch.Tensor
            Batch keys and values; the first dimension is the batch. The loader turns arrays into
            tensors.

        Notes
        -----
        A target may also take a third argument, ``fb`` (the
        :class:`~elynx_data.transforms.FlatBatch` after the transforms), to follow what they did to
        the times and fluxes.
        """
        raise NotImplementedError


class ClassTarget(Target):
    """Class number (int64), under the batch key ``class``.

    ``names`` gives the class names, in order, and ``n_classes`` their number (both set by
    :meth:`setup`).
    """

    name = "class"

    def setup(self, store: PointStore) -> None:
        """Check that the export has a class target, and read the class names."""
        if "target.class" not in store.objects:
            raise ValueError(
                "the export has no class target (export with Prepare(targets=['class', ...]))"
            )
        cm = store.manifest.get("class_map") or {}
        self.names = list(cm.get("labels", []))
        self.n_classes = len(self.names) or int(np.max(store.objects["target.class"])) + 1

    def __call__(self, objects: np.ndarray, store: PointStore) -> dict[str, np.ndarray]:
        return {"class": store.objects["target.class"][objects].astype(np.int64)}


class RedshiftTarget(Target):
    """True redshift (float32), under the batch key ``redshift``.

    Follows a :class:`~elynx_data.transforms.Redshift` transform.

    Parameters
    ----------
    transform : {None, "log1p"}, default None
        ``"log1p"`` gives log(1 + z) instead.
    """

    name = "redshift"

    def __init__(self, transform: str | None = None):
        if transform not in (None, "log1p"):
            raise ValueError("transform must be None or 'log1p'")
        self.transform = transform

    def setup(self, store: PointStore) -> None:
        """Check that the export has a redshift target."""
        if "target.redshift" not in store.objects:
            raise ValueError(
                "the export has no redshift target (export with Prepare(targets=[..., "
                "'redshift']))"
            )

    def __call__(
        self, objects: np.ndarray, store: PointStore, fb: FlatBatch | None = None
    ) -> dict[str, np.ndarray]:
        z = store.objects["target.redshift"][objects].astype(np.float32)
        if fb is not None and "redshift" in fb.extra:  # after a Redshift transform
            z = fb.extra["redshift"].cpu().numpy().astype(np.float32)
        return {"redshift": np.log1p(z) if self.transform == "log1p" else z}


class HostTarget(Target):
    """Host-galaxy values: ``host`` [B, k] (float32) and ``host_mask`` (False where missing).

    The column names are in ``names`` (default: stellar mass and star-formation rate).
    """

    name = "host"

    def setup(self, store: PointStore) -> None:
        """Check that the export has host targets, and read their names."""
        if "target.host" not in store.objects:
            raise ValueError(
                "the export has no host target (export with Prepare(targets=[..., 'host']))"
            )
        self.names = list(store.manifest.get("host_targets", []))

    def __call__(self, objects: np.ndarray, store: PointStore) -> dict[str, np.ndarray]:
        return {
            "host": store.objects["target.host"][objects].astype(np.float32),
            "host_mask": store.objects["target.host_mask"][objects].astype(bool),
        }


class NoiselessCurve(Target):
    """The noiseless model flux, from the TRUEGRID files, in each band of an object.

    Batch keys:

    * ``true_flux`` [B, E, T] and ``true_flux_mask`` [B, E, T] (False outside the simulated
      span or for padding);
    * ``true_band`` [B, E]: band numbers, -1 for padding;
    * ``true_time`` [B, T]: days from the anchor.

    E is the largest number of bands in the batch; T is set by ``Prepare.true_curve_step`` and
    ``true_curve_span``. The ``TimeShift``, ``FluxScale`` and ``Redshift`` transforms are applied
    to it too, so it stays true.
    """

    name = "noiseless"

    def setup(self, store: PointStore) -> None:
        """Check that the export has the noiseless-curve target."""
        if not store.entry_columns:
            raise ValueError(
                "the export has no noiseless target (export with Prepare(targets=[..., "
                "'noiseless']))"
            )
        self.times = np.asarray(store.manifest["true_curve"]["times"], np.float32)

    def __call__(
        self, objects: np.ndarray, store: PointStore, fb: FlatBatch | None = None
    ) -> dict[str, np.ndarray]:
        e, counts = store.gather_entries(objects, ["band", "flux", "mask"])
        n, width, nt = len(objects), int(counts.max()) if len(counts) else 0, len(self.times)
        flux = np.zeros((n, width, nt), np.float32)
        mask = np.zeros((n, width, nt), bool)
        band = np.full((n, width), -1, np.int64)
        row = np.repeat(np.arange(n), counts)
        col = np.arange(len(row)) - np.repeat(np.cumsum(counts) - counts, counts)
        flux[row, col], mask[row, col], band[row, col] = e["flux"], e["mask"], e["band"]
        times = np.broadcast_to(self.times, (n, nt)).copy()
        if fb is not None:
            times = (
                times * fb.time_stretch.cpu().numpy()[:, None]
                + fb.time_shift.cpu().numpy()[:, None]
            )
            flux *= fb.flux_scale.cpu().numpy()[:, None, None]
        return {"true_flux": flux, "true_flux_mask": mask, "true_band": band, "true_time": times}


BUILTIN = {
    "class": ClassTarget,
    "redshift": RedshiftTarget,
    "noiseless": NoiselessCurve,
    "host": HostTarget,
}


def make_targets(spec: Iterable[str | Target] | None, store: PointStore) -> list[Target]:
    """Turn target names into Target objects.

    Parameters
    ----------
    spec : list of str or Target, or None
        Names ("class", "redshift", "noiseless", "host") and/or Target objects. None means every
        target the export has.
    store : PointStore

    Returns
    -------
    list of Target
        Each already set up.

    Raises
    ------
    ValueError
        For an unknown name.
    """
    if spec is None:
        spec = [t for t in store.manifest.get("targets", []) if t in BUILTIN]
    out = []
    for t in spec:
        if isinstance(t, str):
            if t not in BUILTIN:
                raise ValueError(
                    f"unknown target {t!r}; built in: {list(BUILTIN)}, or pass a Target object"
                )
            t = BUILTIN[t]()
        t.setup(store)
        out.append(t)
    return out
