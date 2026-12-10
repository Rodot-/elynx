"""Train / validation / test splits.

A split is a table with one row per object: DATASET, SNID, split ("train", "val" or "test") and
group. Objects in the same group always land in the same split. The same catalog, method, fractions
and seed always give the same split, whatever order the objects were read in.

How objects are grouped:

* ``template`` (default): group = (model, template). A template used for training is never used for
  testing. Models with fewer than ``min_templates`` templates (or no template column) fall back to
  ``random``; the report lists them.
* ``random``: every object on its own, split separately for each model.
* ``model``: whole models are held out. Models are split separately for each label (``labels``,
  default: class ID), so every class keeps some models for training. A class with one model goes
  entirely to training.
* ``host``: group = host galaxy (SIM_HOST_OBJID, or HOSTGAL_OBJID in older datasets). Use for
  host-property targets. With ``host_images=``, group = the HST picture used for the host's
  image (a look-alike picture can be shared by several hosts), so no picture is in two parts:
  use this when training on host images.
* A table: ``Split.from_table(df, catalog)``, with the columns DATASET, SNID, split.

Groups ignore the dataset, so the same template in two datasets is in one split.
"""

from __future__ import annotations

import zlib
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from elynx_data.catalog import KEY

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from elynx_data.catalog import Catalog

SPLITS = ("train", "val", "test")
METHODS = ("template", "random", "model", "host")


def _rng(seed: int, *labels) -> np.random.Generator:
    return np.random.default_rng([int(seed)] + [zlib.crc32(str(x).encode()) for x in labels])


def _fractions(fractions) -> np.ndarray:
    f = np.asarray(fractions, float)
    if f.shape != (3,) or (f < 0).any() or not np.isclose(f.sum(), 1.0):
        raise ValueError(
            f"fractions must be 3 numbers >= 0 that add up to 1 (train, val, test), not "
            f"{fractions}"
        )
    return f


def _split_objects(n: int, frac: np.ndarray, rng) -> np.ndarray:
    """Split n objects at random: exact counts (rounded), returned as split numbers 0/1/2."""
    counts = np.floor(frac * n).astype(int)
    # hand out what rounding left over
    for k in np.argsort(-(frac * n - counts))[: n - counts.sum()]:
        counts[k] += 1
    out = np.repeat(np.arange(3), counts)
    return out[rng.permutation(n)]


def _split_groups(sizes: np.ndarray, frac: np.ndarray, rng) -> np.ndarray:
    """Split whole groups between train, val and test.

    Largest groups first (random order among equals); each goes to the split furthest below its
    target.
    """
    order = np.lexsort((rng.permutation(len(sizes)), -sizes))
    target = frac * sizes.sum()
    have = np.zeros(3)
    out = np.empty(len(sizes), int)
    for g in order:
        k = int(np.argmax(np.where(frac > 0, target - have, -np.inf)))
        out[g] = k
        have[k] += sizes[g]
    return out


def _template_group(t: pd.DataFrame) -> pd.Series:
    """(model, template) key; missing where the object has no template."""
    if "SIM_TEMPLATE_KEY" in t:
        key = t["SIM_TEMPLATE_KEY"].astype("string")
    else:
        key = pd.Series(pd.NA, index=t.index, dtype="string")
    if "SIM_selected_template" in t:
        tmpl = t["SIM_selected_template"]
        num = pd.to_numeric(tmpl, errors="coerce")
        if num.notna().sum() == tmpl.notna().sum() and (num.dropna() % 1 == 0).all():
            # 7 and 7.0 (a column with gaps after joining datasets) are the same template
            tmpl = num.astype("Int64")
        old = t["MODEL"].astype(str) + ":" + tmpl.astype("string")
        key = key.fillna(old.where(tmpl.notna()))
    return key


class Split:
    """Which objects are for training, validation and testing.

    Make one with :meth:`Split.make`, :meth:`Split.from_table` or :meth:`Split.load`.

    Parameters
    ----------
    table : pandas.DataFrame
        One row per object: DATASET, SNID, split ("train", "val" or "test") and group.
    info : dict
        The settings that made the split (method, fractions, seed, ...).
    """

    def __init__(self, table: pd.DataFrame, info: dict):
        self.table = table.reset_index(drop=True)
        self.info = info

    # ------------------------------------------------------------------ making
    @classmethod
    def make(
        cls,
        catalog: Catalog,
        method: str = "template",
        fractions: Sequence[float] = (0.8, 0.1, 0.1),
        seed: int = 0,
        min_templates: int = 20,
        labels: Sequence[int] | np.ndarray | None = None,
        host_images: Any = None,
    ) -> Split:
        """Split a catalog into training, validation and test objects.

        The same catalog, method, fractions and seed always give the same split, whatever order the
        objects were read in.

        Parameters
        ----------
        catalog : Catalog
            The objects to split.
        method : {"template", "random", "model", "host"}, default "template"
            How objects are grouped; a group always lands in one split. See the module description.
        fractions : tuple of float, default (0.8, 0.1, 0.1)
            Shares for train, val and test.
        seed : int, default 0
            Random seed.
        min_templates : int, default 20
            With ``method="template"``, models with fewer templates than this are split object by
            object instead (listed in :meth:`report`).
        labels : array-like, optional
            With ``method="model"``: the label of each catalog object. Models are split separately
            for each label. Default: the class ID.
        host_images : HostImages, path, or dict, optional
            With ``method="host"``: group by the HST picture of each object's host image
            (:class:`~elynx_data.host_images.HostImages`; a dict maps dataset name to one).

        Returns
        -------
        Split

        Raises
        ------
        ValueError
            For an unknown method or bad fractions.
        KeyError
            For ``method="host"`` without a host ID column.
        """
        frac = _fractions(fractions)
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}, or use Split.from_table")
        t = catalog.table
        # a fixed order (by key) so the result does not depend on how the catalog was read
        order = np.lexsort((t["SNID"].to_numpy(), t["DATASET"].to_numpy()))
        t = t.iloc[order].reset_index(drop=True)
        split = np.full(len(t), -1)
        group = pd.Series("", index=t.index, dtype=object)
        info = {
            "method": method,
            "fractions": frac.tolist(),
            "seed": int(seed),
            "min_templates": int(min_templates),
            "random_fallback": {},
        }

        def by_object(idx, name):
            split[idx] = _split_objects(len(idx), frac, _rng(seed, "random", name))
            group.iloc[idx] = (t["DATASET"].iloc[idx] + "/" + t["SNID"].iloc[idx]).to_numpy()

        def by_group(idx, keys, name):
            uniq, inv = np.unique(np.asarray(keys, dtype=str), return_inverse=True)
            g = _split_groups(np.bincount(inv), frac, _rng(seed, method, name))
            split[idx] = g[inv]
            group.iloc[idx] = uniq[inv]  # type: ignore[call-overload]  # pandas-stubs gap

        if method == "random":
            for m, idx in t.groupby("MODEL").indices.items():
                by_object(idx, m)
        elif method == "template":
            tkey = _template_group(t)
            for m, idx in t.groupby("MODEL").indices.items():
                k = tkey.iloc[idx]
                n_t = k.dropna().nunique()
                if k.isna().any() or n_t < min_templates:
                    info["random_fallback"][m] = int(n_t)
                    by_object(idx, m)
                else:
                    by_group(idx, k.to_numpy(), m)
        elif method == "model":
            lab = t["SIM_CLASSID"].to_numpy() if labels is None else np.asarray(labels)[order]
            for lv, idx in pd.Series(lab).groupby(lab).indices.items():
                by_group(idx, t["MODEL"].iloc[idx].to_numpy(), f"label{lv}")
        elif method == "host":
            col = next((c for c in ("SIM_HOST_OBJID", "HOSTGAL_OBJID") if c in t), None)
            if col is None:
                raise KeyError("method 'host' needs SIM_HOST_OBJID or HOSTGAL_OBJID")
            h = t[col]
            if "SIM_HOST_OBJID" in t and "HOSTGAL_OBJID" in t:  # datasets of both kinds
                h = t["SIM_HOST_OBJID"].fillna(t["HOSTGAL_OBJID"])
            has = h.notna().to_numpy()
            key = "host:" + h.fillna(-1).astype("int64").astype(str).to_numpy()
            if host_images is not None:
                from elynx_data.host_images import _as_images

                imgs = _as_images(host_images)
                pic = np.full(len(t), -1, np.int64)
                for ds, idx in t.groupby("DATASET").indices.items():
                    hi = imgs.get(ds, imgs.get(None))
                    if hi is None:
                        raise KeyError(f"no host images for dataset {ds}")
                    pic[idx] = hi.groups(hi.rows(t["SNID"].iloc[idx].to_numpy()))
                has = pic >= 0
                key = "picture:" + pic.astype(str)
                info["host_images"] = True
            if (~has).any():
                by_object(np.flatnonzero(~has), "no-host")
            idx = np.flatnonzero(has)
            by_group(idx, key[idx], "all")
        out = pd.DataFrame(
            {
                "DATASET": t["DATASET"],
                "SNID": t["SNID"],
                "split": np.array(SPLITS)[split],
                "group": group.astype(str).to_numpy(),
                "MODEL": t["MODEL"],
            }
        )
        return cls(out, info)

    @classmethod
    def from_table(cls, table: pd.DataFrame, catalog: Catalog | None = None) -> Split:
        """Use your own split.

        Parameters
        ----------
        table : pandas.DataFrame
            Columns DATASET, SNID and split ("train", "val" or "test"); optional column group.
        catalog : Catalog, optional
            If given, every catalog object must appear exactly once.

        Returns
        -------
        Split

        Raises
        ------
        KeyError
            If DATASET, SNID or split is missing.
        ValueError
            If a split name is unknown, an object appears twice, or the table does not match the
            catalog.
        """
        t = table.copy()
        missing = [c for c in KEY + ["split"] if c not in t]
        if missing:
            raise KeyError(f"split table needs columns {missing}")
        t["SNID"] = t["SNID"].astype(str)
        bad = set(t["split"]) - set(SPLITS)
        if bad:
            raise ValueError(f"unknown split names {sorted(bad)}; use {SPLITS}")
        if t.duplicated(KEY).any():
            raise ValueError("an object appears more than once in the split table")
        if "group" not in t:
            t["group"] = t["DATASET"] + "/" + t["SNID"]
        if catalog is not None:
            m = catalog.table[KEY + ["MODEL"]].merge(
                t.drop(columns=["MODEL"], errors="ignore"), on=KEY, how="left"
            )
            if m["split"].isna().any():
                raise ValueError(f"{int(m['split'].isna().sum())} catalog objects have no split")
            t = m
        return cls(
            t[KEY + ["split", "group"] + (["MODEL"] if "MODEL" in t else [])], {"method": "table"}
        )

    # ------------------------------------------------------------------ use
    def keys(self, name: str) -> pd.DataFrame:
        """The objects in one split.

        Parameters
        ----------
        name : {"train", "val", "test"}

        Returns
        -------
        pandas.DataFrame
            Columns DATASET and SNID.
        """
        return self.table.loc[self.table["split"] == name, KEY].reset_index(drop=True)

    def of(self, catalog: Catalog) -> np.ndarray:
        """Split name of each catalog object.

        Parameters
        ----------
        catalog : Catalog

        Returns
        -------
        numpy.ndarray
            "train", "val", "test", or "" for objects not in the split; in catalog order.
        """
        m = catalog.table[KEY].merge(self.table[KEY + ["split"]], on=KEY, how="left")
        return m["split"].fillna("").to_numpy()

    def check(self) -> None:
        """Make sure no object and no group is in more than one split.

        Raises
        ------
        AssertionError
            If one is.
        """
        if self.table.duplicated(KEY).any():
            raise AssertionError("an object is in more than one split")
        per_group = self.table.groupby("group")["split"].nunique()
        if (per_group > 1).any():
            raise AssertionError(
                f"groups in more than one split: {per_group[per_group > 1].index[:5].tolist()}"
            )

    def report(self, min_objects: int = 10) -> pd.DataFrame:
        """Objects and groups per model and split.

        Parameters
        ----------
        min_objects : int, default 10
            Warn where a split of a model has fewer objects than this.

        Returns
        -------
        pandas.DataFrame
            One row per model, with counts per split, the method used and a warning column.
        """
        t = self.table
        n = (
            t.groupby(["MODEL", "split"])
            .size()
            .unstack(fill_value=0)
            .reindex(columns=list(SPLITS), fill_value=0)
        )
        g = t.groupby("MODEL")["group"].nunique().rename("groups")
        rep = n.join(g)
        fb = self.info.get("random_fallback", {})
        rep["method"] = [
            ("random (" + str(fb[m]) + " templates)") if m in fb else self.info["method"]
            for m in rep.index
        ]
        want = np.asarray(self.info.get("fractions", [1, 1, 1])) > 0
        small = (rep[list(SPLITS)].to_numpy() < min_objects) & want
        rep["warning"] = [
            "few in " + ",".join(np.array(SPLITS)[row]) if row.any() else "" for row in small
        ]
        return rep

    def save(self, path: str | Path) -> None:
        """Write the split to a file.

        Parameters
        ----------
        path : str or Path
            Parquet (``.parquet``) or CSV (anything else). The settings go in a ``.json`` file next
            to it.
        """
        import json

        path = Path(path)
        if path.suffix == ".parquet":
            self.table.to_parquet(path, index=False)
        else:
            self.table.to_csv(path, index=False)
        path.with_suffix(".json").write_text(json.dumps(self.info, indent=1))

    @classmethod
    def load(cls, path: str | Path) -> Split:
        """Read a split written by :meth:`save`.

        Parameters
        ----------
        path : str or Path

        Returns
        -------
        Split
        """
        import json

        path = Path(path)
        t = (
            pd.read_parquet(path)
            if path.suffix == ".parquet"
            else pd.read_csv(path, dtype={"SNID": str})
        )
        meta = path.with_suffix(".json")
        info = json.loads(meta.read_text()) if meta.exists() else {"method": "table"}
        return cls(t, info)


def split_surveys(
    export_dir: str | Path,
    fractions: Sequence[float] = (0.6, 0.2, 0.2),
    seed: int = 0,
    where: Callable[[str, object], bool] | None = None,
) -> dict[str, list[str]]:
    """Split the surveys of an export into training, validation and test surveys.

    For tests on surveys a model has never seen, e.g. many made-up surveys. Use it with
    :func:`elynx_data.torch_data.cross_survey`. Objects are split separately (by the export's
    object split), so no object is in two parts.

    Parameters
    ----------
    export_dir : str or Path
        An export.
    fractions : tuple of float, default (0.6, 0.2, 0.2)
        Shares of the surveys for train, val and test. Every part with a share above 0 gets at
        least one survey.
    seed : int, default 0
        The same surveys, fractions and seed always give the same split.
    where : callable, optional
        ``where(label, card)``: only split the surveys where this is True (``card`` is the
        survey card, or None); the others are listed under ``"other"``. For example
        ``lambda s, c: c is not None and c.info.get("made_up")`` splits only made-up surveys.

    Returns
    -------
    dict of str to list of str
        ``train``, ``val``, ``test`` and ``other``.

    Raises
    ------
    ValueError
        For bad fractions, or fewer surveys than parts with a share above 0.
    """
    import json

    from elynx_data.surveycard import export_cards

    frac = _fractions(fractions)
    manifest = json.loads((Path(export_dir) / "manifest.json").read_text())
    surveys = sorted({b["survey"] for b in manifest["bands"]})
    cards = export_cards(export_dir, manifest, surveys) if where is not None else {}
    pool = [s for s in surveys if where is None or where(s, cards.get(s.upper()))]
    other = [s for s in surveys if s not in pool]
    need = int((frac > 0).sum())
    if len(pool) < need:
        raise ValueError(f"{len(pool)} surveys cannot fill {need} parts")
    order = list(np.asarray(pool)[_rng(seed, "surveys").permutation(len(pool))])
    # sizes: at least one per part with a share, the rest by largest remainder
    n = len(pool)
    base = np.where(frac > 0, 1, 0)
    want = frac * n - base
    rest = n - base.sum()
    extra = np.floor(np.clip(want, 0, None) / max(np.clip(want, 0, None).sum(), 1e-12) * rest)
    extra = extra.astype(int)
    left = rest - extra.sum()
    rem = np.clip(want, 0, None) - extra
    for i in np.argsort(-rem, kind="stable")[:left]:
        extra[i] += 1
    sizes = base + extra
    edges = np.concatenate([[0], np.cumsum(sizes)])
    parts = [sorted(order[edges[i] : edges[i + 1]]) for i in range(3)]
    return {"train": parts[0], "val": parts[1], "test": parts[2], "other": other}
