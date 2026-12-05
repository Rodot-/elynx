"""Targets: what the model is asked to predict. Each target adds arrays to a batch.

Built in: ``ClassTarget`` ("class"), ``RedshiftTarget`` ("redshift"), ``NoiselessCurve`` ("noiseless") and
``HostTarget`` ("host"). They read the targets stored in the export, so the export must have been made with
``Prepare(targets=[...])``. Interpolation and forecasting targets hide points instead: see
``elynx_data.transforms``.

Your own target: subclass ``Target`` and fill in ``__call__``. It gets the object numbers of a batch and the
``PointStore`` (and, if it takes a third argument, the batch's ``FlatBatch`` after the transforms), and returns
{name: numpy array with one row per object}. Example, a "is it a type Ia?" target::

    class IsIa(Target):
        name = "is_ia"
        def __call__(self, objects, store):
            names = store.manifest["class_map"]["labels"]
            return {"is_ia": store.objects["target.class"][objects] == names.index("SNIa")}
"""

from __future__ import annotations

import numpy as np


class Target:
    name = "target"

    def setup(self, store) -> None:
        """Called once with the store before the first batch (check that what you need is there)."""

    def __call__(self, objects: np.ndarray, store) -> dict:
        raise NotImplementedError


class ClassTarget(Target):
    """Class number (int64). ``names`` gives the class names, in order."""

    name = "class"

    def setup(self, store):
        if "target.class" not in store.objects:
            raise ValueError(
                "the export has no class target (export with Prepare(targets=['class', ...]))"
            )
        cm = store.manifest.get("class_map") or {}
        self.names = list(cm.get("labels", []))
        self.n_classes = len(self.names) or int(store.objects["target.class"].max()) + 1

    def __call__(self, objects, store):
        return {"class": store.objects["target.class"][objects].astype(np.int64)}


class RedshiftTarget(Target):
    """True redshift (float32). ``transform="log1p"`` gives log(1 + z) instead."""

    name = "redshift"

    def __init__(self, transform: str | None = None):
        if transform not in (None, "log1p"):
            raise ValueError("transform must be None or 'log1p'")
        self.transform = transform

    def setup(self, store):
        if "target.redshift" not in store.objects:
            raise ValueError(
                "the export has no redshift target (export with Prepare(targets=[..., "
                "'redshift']))"
            )

    def __call__(self, objects, store, fb=None):
        z = store.objects["target.redshift"][objects].astype(np.float32)
        if fb is not None and "redshift" in fb.extra:  # after a Redshift transform
            z = fb.extra["redshift"].cpu().numpy().astype(np.float32)
        return {"redshift": np.log1p(z) if self.transform == "log1p" else z}


class HostTarget(Target):
    """Host-galaxy values (``host`` [B, k], float32) and ``host_mask`` (False where missing).
    The column names are in ``names`` (default: stellar mass and star-formation rate)."""

    name = "host"

    def setup(self, store):
        if "target.host" not in store.objects:
            raise ValueError(
                "the export has no host target (export with Prepare(targets=[..., 'host']))"
            )
        self.names = list(store.manifest.get("host_targets", []))

    def __call__(self, objects, store):
        return {
            "host": store.objects["target.host"][objects].astype(np.float32),
            "host_mask": store.objects["target.host_mask"][objects].astype(bool),
        }


class NoiselessCurve(Target):
    """The noiseless model flux, from the TRUEGRID files, in each band of an object:

    ``true_flux`` [B, E, T], ``true_flux_mask`` [B, E, T] (False outside the simulated span or for padding),
    ``true_band`` [B, E] (band numbers; -1 for padding) and ``true_time`` [B, T] (days from the anchor).
    E is the largest number of bands in the batch; T is set by ``Prepare.true_curve_step`` and ``true_curve_span``.
    ``TimeShift``, ``FluxScale`` and ``Redshift`` transforms are applied to it too."""

    name = "noiseless"

    def setup(self, store):
        if not store.entry_columns:
            raise ValueError(
                "the export has no noiseless target (export with Prepare(targets=[..., "
                "'noiseless']))"
            )
        self.times = np.asarray(store.manifest["true_curve"]["times"], np.float32)

    def __call__(self, objects, store, fb=None):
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


def make_targets(spec, store) -> list[Target]:
    """Target objects from names and/or Target objects; None = every target the export has."""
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
