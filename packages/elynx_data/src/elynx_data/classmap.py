"""Class maps: which label each simulated model gets.

A map lists labels in order; each label has a list of patterns. A pattern is either
* a whole number: matches the class ID (SIM_CLASSID), e.g. 2222 for all SN Ia models, or
* text: matches the model name, with ``*`` and ``?`` wildcards, e.g. ``SNIa-*``.

Each model may match only one label. Models that match none are handled by ``unlisted``:
``drop`` (left out), ``error`` (stop), or ``other`` (an extra last label called "other").

Built-in maps (in ``maps/``): ``broad`` (default, 12 classes by class ID), ``model`` (one label per
model), ``thermonuclear_vs_cc``.
"""

from __future__ import annotations

import fnmatch
from importlib import resources
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
import yaml

if TYPE_CHECKING:
    from collections.abc import Iterable

    from elynx_data.catalog import Catalog

UNLISTED = ("drop", "error", "other")
DROPPED = -1  # label number of objects that are left out


def builtin_maps() -> list[str]:
    """Names of the built-in class maps.

    Returns
    -------
    list of str
        For example ``["broad", "model", "thermonuclear_vs_cc"]``.
    """
    return sorted(
        p.name[:-5]
        for p in resources.files("elynx_data.maps").iterdir()
        if p.name.endswith(".yaml")
    )


class ClassMap:
    """Which label each simulated model gets.

    Usually made with :meth:`ClassMap.load`.

    Parameters
    ----------
    name : str
        Name of the map (saved with every export).
    classes : dict of str to list, or None
        {label: [patterns]}, in label order. A pattern is a class ID (a whole number) or a model
        name with ``*`` and ``?`` wildcards. None means one label per model (filled in on first
        use).
    unlisted : {"drop", "error", "other"}, default "drop"
        What happens to models that match no label: left out, an error, or an extra last label
        called "other".

    Raises
    ------
    ValueError
        If ``unlisted`` is not one of the three choices, or a label is called "other" while
        ``unlisted="other"``.
    """

    def __init__(self, name: str, classes: dict | None, unlisted: str = "drop"):
        if unlisted not in UNLISTED:
            raise ValueError(f"unlisted must be one of {UNLISTED}, not {unlisted!r}")
        self.name, self.unlisted = name, unlisted
        self.classes = (
            None
            if classes is None
            else {
                str(k): list(v if isinstance(v, (list, tuple)) else [v])
                for k, v in classes.items()
            }
        )
        if self.classes is not None and unlisted == "other" and "other" in self.classes:
            raise ValueError("a label called 'other' cannot be used with unlisted: other")

    # ------------------------------------------------------------------ loading and saving
    @classmethod
    def load(cls, spec: str | Path | dict | ClassMap = "broad") -> ClassMap:
        """Get a class map.

        Parameters
        ----------
        spec : str, Path, dict or ClassMap, default "broad"
            A built-in map name (see :func:`builtin_maps`), a YAML file path, a dict laid out like
            the YAML, or a ClassMap (returned as it is).

        Returns
        -------
        ClassMap

        Raises
        ------
        ValueError
            If ``spec`` is neither a built-in name nor a file.
        """
        if isinstance(spec, ClassMap):
            return spec
        if isinstance(spec, dict):
            return cls(
                spec.get("name", "custom"), spec.get("classes"), spec.get("unlisted", "drop")
            )
        spec = str(spec)
        if spec in builtin_maps():
            text = resources.files("elynx_data.maps").joinpath(spec + ".yaml").read_text()
        elif Path(spec).is_file():
            text = Path(spec).read_text()
        else:
            raise ValueError(
                f"unknown class map {spec!r}; built-in: {builtin_maps()}, or give a YAML file"
            )
        d = yaml.safe_load(text)
        return cls(d.get("name", Path(spec).stem), d.get("classes"), d.get("unlisted", "drop"))

    def to_dict(self) -> dict:
        """Everything needed to rebuild the map (saved with every export).

        Returns
        -------
        dict
            Keys ``name``, ``unlisted`` and ``classes``; ``ClassMap.load`` accepts it.
        """
        return {
            "name": self.name,
            "unlisted": self.unlisted,
            "classes": self.classes,
            "labels": self.labels,
        }

    def save(self, path: str | Path) -> None:
        """Write the map as a YAML file.

        Parameters
        ----------
        path : str or Path
            File to write; :meth:`ClassMap.load` reads it back.
        """
        Path(path).write_text(yaml.safe_dump(self.to_dict(), sort_keys=False))

    # ------------------------------------------------------------------ use
    @property
    def labels(self) -> list[str] | None:
        """Label names, in label order (with "other" last if ``unlisted="other"``).

        None for a one-label-per-model map that has not been used yet.
        """
        if self.classes is None:
            return None
        return list(self.classes) + (["other"] if self.unlisted == "other" else [])

    def _match(self, model: str, classid) -> list[str]:
        hits = []
        for label, pats in cast(dict, self.classes).items():
            for p in pats:
                if isinstance(p, (int, np.integer)) and not isinstance(p, bool):
                    ok = classid is not None and not pd.isna(classid) and int(classid) == int(p)
                else:
                    ok = fnmatch.fnmatchcase(model, str(p))
                if ok:
                    hits.append(label)
                    break
        return hits

    def model_labels(self, models_and_ids: Iterable[tuple[str, int]]) -> dict[str, int]:
        """Label number of each model.

        Parameters
        ----------
        models_and_ids : iterable of (str, int)
            (model name, class ID) pairs.

        Returns
        -------
        dict of str to int
            {model: label number}; DROPPED (-1) for left-out models.

        Raises
        ------
        ValueError
            If a model matches more than one label, or matches none with ``unlisted="error"``.
        """
        pairs = list(
            dict.fromkeys(
                (str(m), None if c is None or pd.isna(c) else int(c)) for m, c in models_and_ids
            )
        )
        if self.classes is None:  # one label per model, in name order; fixed from now on
            self.classes = {m: [m] for m in sorted({m for m, _ in pairs})}
        labels = cast(list[str], self.labels)
        out: dict[str, int] = {}
        missing: list[str] = []
        for m, c in pairs:
            hits = self._match(m, c)
            if len(hits) > 1:
                raise ValueError(
                    f"class map {self.name!r}: model {m} matches several labels {hits}"
                )
            if hits:
                num = labels.index(hits[0])
            elif self.unlisted == "other":
                num = labels.index("other")
            else:
                num = DROPPED
                missing.append(m)
            if m in out and out[m] != num:
                raise ValueError(
                    f"class map {self.name!r}: model {m} gets different labels for "
                    f"different class IDs"
                )
            out[m] = num
        if missing and self.unlisted == "error":
            raise ValueError(
                f"class map {self.name!r} has no label for models {sorted(set(missing))}"
            )
        return out

    def assign(self, catalog: Catalog | pd.DataFrame) -> np.ndarray:
        """Label number of every catalog object.

        Parameters
        ----------
        catalog : Catalog or pandas.DataFrame
            A catalog, or a table with MODEL (and SIM_CLASSID) columns.

        Returns
        -------
        numpy.ndarray
            One integer per object, in catalog order; DROPPED (-1) for left-out objects.
        """
        t = catalog if isinstance(catalog, pd.DataFrame) else catalog.table
        cid = t["SIM_CLASSID"] if "SIM_CLASSID" in t else pd.Series([None] * len(t), index=t.index)
        lut = self.model_labels(zip(t["MODEL"], cid, strict=True))
        return t["MODEL"].map(lut).to_numpy(np.int64)

    def report(self, catalog: Catalog) -> pd.DataFrame:
        """Models, their label and object counts.

        Parameters
        ----------
        catalog : Catalog

        Returns
        -------
        pandas.DataFrame
            One row per model, dropped models included.
        """
        t = catalog.table
        lab = self.assign(catalog)
        labels = cast(list[str], self.labels)
        names = np.array(labels + ["(dropped)"])[np.where(lab >= 0, lab, len(labels))]
        return (
            pd.DataFrame({"label": names, "MODEL": t["MODEL"].to_numpy()})
            .groupby(["label", "MODEL"])
            .size()
            .rename("objects")
            .reset_index()
        )
