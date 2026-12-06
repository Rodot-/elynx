"""Balancing: choose how often each training object is used in an epoch.

``Balance(by=[...])`` groups objects by any mix of these keys and gives every group the same share
of the epoch:

    class      the class target                  model     the simulated model
    redshift   true-redshift bin (target.redshift; ``z_bins`` equal-width bins)
    length     number-of-points bin (``length_bins`` bins, equal-width in log)
    survey     which surveys the object has points in (e.g. "LSST+ZTF"), or which survey
               groups (``survey_groups``, e.g. "real+made_up")
    dataset    the dataset the object came from

``power`` tempers this: 1 gives every group the same share, 0 keeps the natural mix, 0.5 is in
between. ``max_repeat`` limits how many times one object can be used in an epoch. Then small groups
get less than an equal share, but repeating an object adds no new information anyway.

``per_class=n`` instead uses exactly n objects of every class each epoch (a random subset of large
classes, and repeats of small ones).

Each epoch's object list is drawn with the expected counts rounded up or down at random, so an
object with an expected 2.3 uses is used 2 or 3 times, never 7. Validation and test data keep their
natural mix unless a Balance is given for them too.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from collections.abc import Callable

    from elynx_data.store import PointStore

KEYS = ("class", "model", "redshift", "length", "survey", "dataset")


def survey_sets(store: PointStore, keep_bands: np.ndarray | None = None) -> np.ndarray:
    """Which surveys each object has points in.

    Parameters
    ----------
    store : PointStore
    keep_bands : numpy.ndarray, optional
        bool per band; only points in these bands count.

    Returns
    -------
    numpy.ndarray
        bool [objects, surveys]: True where the object has points in ``store.surveys[k]``.
    """
    n_s = len(store.surveys)
    out = np.zeros((len(store), n_s), bool)
    for s in range(n_s):
        kb = store.survey_of_band == s
        if keep_bands is not None:
            kb = kb & keep_bands
        out[:, s] = store.points_in_bands(kb) > 0
    return out


def _mask_names(masks: np.ndarray, names: list[str]) -> list[str]:
    """Names like "A+B" of the sets in a bool [objects, n] table (each name once, in order)."""
    out = []
    for row in masks:
        seen = list(dict.fromkeys(n for n, m in zip(names, row, strict=True) if m))
        out.append("+".join(seen) or "none")
    return out


def survey_group_names(
    store: PointStore, survey_groups: dict | str | Callable[[str, object], str]
) -> list[str]:
    """The group of each survey of a store, for ``Balance(by=["survey"], survey_groups=...)``.

    Parameters
    ----------
    store : PointStore
    survey_groups : dict, "made_up" or callable
        {survey label: group} (surveys not listed are their own group); ``"made_up"`` for the
        groups ``real`` and ``made_up`` (from the survey cards); or ``f(label, card)`` returning
        a group name (``card`` is the survey card, or None).

    Returns
    -------
    list of str
        One group name per survey in ``store.surveys``.
    """
    from elynx_data.surveycard import export_cards

    surveys = list(store.surveys)
    if isinstance(survey_groups, dict):
        g = {str(k).upper(): v for k, v in survey_groups.items()}
        return [str(g.get(s.upper(), s)) for s in surveys]
    cards = export_cards(store.folder, store.manifest, surveys)
    if survey_groups == "made_up":
        return [
            "made_up"
            if (c := cards.get(s.upper())) is not None and c.info.get("made_up")
            else "real"
            for s in surveys
        ]
    if callable(survey_groups):
        return [str(survey_groups(s, cards.get(s.upper()))) for s in surveys]
    raise ValueError("survey_groups must be a dict, 'made_up' or a function")


@dataclasses.dataclass
class Balance:
    """How often each training object is used in an epoch.

    Objects are grouped by ``by``, and every group gets the same share of the epoch (tempered
    by ``power`` and ``max_repeat``).

    Parameters
    ----------
    by : list of str, default ["class"]
        Any of ``class``, ``model``, ``redshift``, ``length``, ``survey`` and ``dataset`` (see
        the module description).
    power : float, default 1.0
        1 gives every group the same share, 0 keeps the natural mix, 0.5 is in between.
    max_repeat : float, optional
        At most this many uses of one object in an epoch. Then small groups get less than an
        equal share, but repeating an object adds no new information anyway.
    per_class : int, optional
        Instead: exactly this many objects of every group (every class with the default ``by``)
        each epoch: a random subset of large groups, and repeats of small ones.
    num_samples : int, optional
        Objects per epoch (default: the number of objects).
    z_bins : int, default 10
        Equal-width true-redshift bins for ``by="redshift"``.
    length_bins : int, default 8
        Number-of-points bins (equal-width in log) for ``by="length"``.
    survey_groups : dict, "made_up" or callable, optional
        With ``by="survey"``: balance by sets of survey *groups* instead of surveys, e.g.
        ``"made_up"`` (groups ``real`` and ``made_up``). With many surveys the sets of surveys
        are too many to balance. See :func:`survey_group_names`.

    Raises
    ------
    ValueError
        For an unknown key, ``power`` outside 0-1, or ``max_repeat`` below 1.

    Examples
    --------
    >>> Balance(by=["class", "redshift"], power=0.5, max_repeat=10)
    """

    by: list = dataclasses.field(default_factory=lambda: ["class"])
    power: float = 1.0
    max_repeat: float | None = None
    per_class: int | None = None
    num_samples: int | None = None
    z_bins: int = 10
    length_bins: int = 8
    survey_groups: dict | str | Callable | None = None

    def __post_init__(self):
        if isinstance(self.by, str):
            self.by = [self.by]
        bad = [k for k in self.by if k not in KEYS]
        if bad:
            raise ValueError(f"unknown balancing keys {bad}; choose from {KEYS}")
        if not 0 <= self.power <= 1:
            raise ValueError("power must be between 0 (natural mix) and 1 (equal groups)")
        if self.max_repeat is not None and self.max_repeat < 1:
            raise ValueError("max_repeat must be at least 1")

    # ------------------------------------------------------------------ groups
    def group_keys(
        self,
        store: PointStore,
        objects: np.ndarray | None = None,
        survey_mask: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """The balancing keys of each object, as readable values.

        Parameters
        ----------
        store : PointStore
        objects : array of int, optional
            Object numbers (default: all).
        survey_mask : numpy.ndarray, optional
            bool [objects, surveys] table to use for ``by="survey"`` (default: from the store).

        Returns
        -------
        pandas.DataFrame
            One column per key, one row per object.
        """
        idx = np.arange(len(store)) if objects is None else np.asarray(objects)
        out = {}
        for k in self.by:
            if k == "class":
                out[k] = _need(store, "target.class", "class")[idx]
            elif k == "model":
                out[k] = np.asarray(store.manifest["models"])[store.objects["meta.model"][idx]]
            elif k == "dataset":
                out[k] = np.asarray([d["name"] for d in store.manifest["datasets"]])[
                    store.objects["meta.dataset"][idx]
                ]
            elif k == "redshift":
                z = _need(store, "target.redshift", "redshift").astype(float)
                edges = np.linspace(z.min(), z.max(), self.z_bins + 1)
                b = np.clip(np.searchsorted(edges, z[idx], side="right") - 1, 0, self.z_bins - 1)
                out[k] = [f"{edges[i]:.2f}-{edges[i + 1]:.2f}" for i in b]
            elif k == "length":
                ln = np.log10(np.maximum(store.lengths, 1))
                edges = np.linspace(ln.min(), ln.max() + 1e-9, self.length_bins + 1)
                b = np.clip(
                    np.searchsorted(edges, ln[idx], side="right") - 1, 0, self.length_bins - 1
                )
                out[k] = [f"{10 ** edges[i]:.0f}-{10 ** edges[i + 1]:.0f}" for i in b]
            elif k == "survey":
                m = survey_sets(store) if survey_mask is None else survey_mask
                names = (
                    list(store.surveys)
                    if self.survey_groups is None
                    else survey_group_names(store, self.survey_groups)
                )
                out[k] = _mask_names(m[idx], names)
        return pd.DataFrame(out)

    def groups(
        self,
        store: PointStore,
        objects: np.ndarray | None = None,
        survey_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Group number of every object; objects with the same values of all keys share one.

        Parameters
        ----------
        store, objects, survey_mask
            As in :meth:`group_keys`.

        Returns
        -------
        numpy.ndarray
        """
        idx = np.arange(len(store)) if objects is None else np.asarray(objects)
        if self.per_class is not None:
            return np.unique(_need(store, "target.class", "class")[idx], return_inverse=True)[1]
        keys = self.group_keys(store, idx, survey_mask)
        if not len(keys.columns):
            return np.zeros(len(idx), np.int64)
        return keys.groupby(list(keys.columns), sort=True).ngroup().to_numpy()

    def expected_counts(
        self,
        store: PointStore,
        objects: np.ndarray | None = None,
        survey_mask: np.ndarray | None = None,
    ) -> np.ndarray:
        """Expected number of uses of every object in one epoch.

        Parameters
        ----------
        store, objects, survey_mask
            As in :meth:`group_keys`.

        Returns
        -------
        numpy.ndarray
            float, one per object.
        """
        idx = np.arange(len(store)) if objects is None else np.asarray(objects)
        n = len(idx)
        total = self.num_samples or n
        if n == 0:
            return np.zeros(0)
        gid = self.groups(store, idx, survey_mask)
        size = np.bincount(gid)[gid].astype(float)
        if self.per_class is not None:
            return self.per_class / size
        w = size**-self.power
        exp = w / w.sum() * total
        if self.max_repeat is not None:
            for _ in range(100):  # cap, then share what was cut among the objects below the cap
                over = exp > self.max_repeat
                if not over.any():
                    break
                spare = (exp[over] - self.max_repeat).sum()
                exp[over] = self.max_repeat
                under = exp < self.max_repeat
                if not under.any():
                    break
                exp[under] += spare * exp[under] / exp[under].sum()
        return exp

    @staticmethod
    def draw(
        expected: np.ndarray, rng: np.random.Generator, groups: np.ndarray | None = None
    ) -> np.ndarray:
        """Draw one epoch's object list.

        Every object is used floor or ceil of its expected count. Objects are lined up in random
        order (grouped by ``groups`` if given) and counted off with one random start ("systematic
        sampling"), so the total, and each group's total, is within 1 of what is expected.

        Parameters
        ----------
        expected : numpy.ndarray
            Expected uses of each object, from :meth:`expected_counts`.
        rng : numpy.random.Generator
        groups : numpy.ndarray, optional
            Group number of each object.

        Returns
        -------
        numpy.ndarray
            Positions into ``expected``, in random order.
        """
        n = len(expected)
        order = (
            rng.permutation(n)
            if groups is None
            else np.lexsort((rng.random(n), np.asarray(groups)))
        )
        cum = np.concatenate([[0.0], np.cumsum(expected[order])])
        hits = np.floor(cum + rng.random())
        counts = np.empty(n, np.int64)
        counts[order] = np.diff(hits).astype(np.int64)
        return rng.permutation(np.repeat(np.arange(n), counts))

    def report(
        self,
        store: PointStore,
        objects: np.ndarray | None = None,
        survey_mask: np.ndarray | None = None,
    ) -> pd.DataFrame:
        """Objects per group before balancing, and expected uses per epoch after.

        Parameters
        ----------
        store, objects, survey_mask
            As in :meth:`group_keys`.

        Returns
        -------
        pandas.DataFrame
            One row per group.
        """
        idx = np.arange(len(store)) if objects is None else np.asarray(objects)
        keys = (
            self.group_keys(store, idx, survey_mask)
            if self.per_class is None
            else pd.DataFrame({"class": _need(store, "target.class", "class")[idx]})
        )
        keys["before"] = 1
        keys["after"] = self.expected_counts(store, idx, survey_mask)
        cols = [c for c in keys.columns if c not in ("before", "after")]
        rep = keys.groupby(cols).agg(before=("before", "sum"), after=("after", "sum"))
        rep["after"] = rep["after"].round(1)
        return rep.sort_values("before", ascending=False)


def class_weights(
    store: PointStore, power: float = 1.0, n_classes: int | None = None
) -> np.ndarray:
    """Weights for a loss function, instead of balancing.

    Parameters
    ----------
    store : PointStore
    power : float, default 1.0
        Weight = (class size) ** -power, scaled so the average weight per object is 1.
    n_classes : int, optional
        Number of classes (default: from the data).

    Returns
    -------
    numpy.ndarray
        One weight per class; classes with no objects get 0.
    """
    lab = _need(store, "target.class", "class")
    n_classes = n_classes or int(lab.max()) + 1
    size = np.bincount(lab, minlength=n_classes).astype(float)
    w = np.where(size > 0, np.maximum(size, 1) ** -power, 0.0)
    return w * len(lab) / (w * size).sum()


def _need(store, name, target):
    if name not in store.objects:
        raise ValueError(
            f"the export has no {target} target (export with Prepare(targets=[..., '{target}']))"
        )
    return np.asarray(store.objects[name])
