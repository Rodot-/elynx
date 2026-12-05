"""Targets: what the model is asked to predict. Each target adds arrays to a batch.

Built in: ``ClassTarget`` ("class") and ``RedshiftTarget`` ("redshift"). They read the targets stored in the export,
so the export must have been made with ``Prepare(targets=[...])``.

Your own target: subclass ``Target`` and fill in ``__call__``. It gets the object numbers of a batch and the
``PointStore``, and returns {name: numpy array with one row per object}. Example, a "is it a type Ia?" target::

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
            raise ValueError("the export has no class target (export with Prepare(targets=['class', ...]))")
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
            raise ValueError("the export has no redshift target (export with Prepare(targets=[..., 'redshift']))")

    def __call__(self, objects, store):
        z = store.objects["target.redshift"][objects].astype(np.float32)
        return {"redshift": np.log1p(z) if self.transform == "log1p" else z}


BUILTIN = {"class": ClassTarget, "redshift": RedshiftTarget}


def make_targets(spec, store) -> list[Target]:
    """Target objects from names and/or Target objects; None = every target the export has."""
    if spec is None:
        spec = [t for t in store.manifest.get("targets", []) if t in BUILTIN]
    out = []
    for t in spec:
        if isinstance(t, str):
            if t not in BUILTIN:
                raise ValueError(f"unknown target {t!r}; built in: {list(BUILTIN)}, or pass a Target object")
            t = BUILTIN[t]()
        t.setup(store)
        out.append(t)
    return out
