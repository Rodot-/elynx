"""Catalog: the objects in one or more finished elynx datasets (HEAD tables only).

An object is identified by the key (DATASET, SNID): the same SNID can appear in different datasets.
The model (simulated class) of each object comes from its folder name, ``<GENVERSION>_<MODEL>``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable

KEY = ["DATASET", "SNID"]


def _dataset_name(ddir: Path) -> str:
    meta = ddir / "A_DATASET.json"
    if meta.exists():
        return json.loads(meta.read_text())["genversion"]
    return ddir.name


def _model_folders(ddir: Path, name: str) -> dict[str, Path]:
    """{model: folder} for every model folder ``<name>_<model>`` that has Parquet HEAD files."""
    out = {}
    for d in sorted(ddir.iterdir()):
        if d.is_dir() and d.name.startswith(name + "_") and (d / "parquet").is_dir():
            out[d.name[len(name) + 1 :]] = d
    return out


def _read_heads(folder: Path, columns: list[str] | None) -> pd.DataFrame:
    files = sorted((folder / "parquet").glob("*_HEAD.parquet"))
    if not files:
        return pd.DataFrame()
    parts = []
    for f in files:
        cols = None
        if columns is not None:
            have = set(pq.read_schema(f).names)
            cols = [c for c in columns if c in have]
        parts.append(pq.read_table(f, columns=cols).to_pandas())
    return pd.concat(parts, ignore_index=True)


def find_dataset(path: str | Path) -> Path:
    """Find a dataset folder.

    Parameters
    ----------
    path : str or Path
        A folder path, or the name of a folder inside ``$ELYNX_OUTPUT_DIR``.

    Returns
    -------
    Path
        ``path`` itself if it is a folder, else ``path`` inside ``$ELYNX_OUTPUT_DIR``.

    Raises
    ------
    FileNotFoundError
        If neither exists.
    """
    import os

    ddir = Path(path)
    if ddir.is_dir():
        return ddir
    root = os.environ.get("ELYNX_OUTPUT_DIR")
    if root and not ddir.is_absolute() and (Path(root) / ddir).is_dir():
        return Path(root) / ddir
    where = (
        f"; also not in ELYNX_OUTPUT_DIR ({root})"
        if root
        else "; set ELYNX_OUTPUT_DIR to find datasets by name"
    )
    raise FileNotFoundError(f"{path} is not a folder{where}")


class Catalog:
    """Objects of one or more datasets, one row each.

    Make one with :meth:`Catalog.open`.

    Parameters
    ----------
    table : pandas.DataFrame
        DATASET, MODEL, SNID and the HEAD columns (all of them, or those asked for). Columns a
        dataset does not have are missing values (NaN) for its objects.
    columns_by_dataset : dict of str to list of str
        The HEAD columns each dataset really has.
    paths : dict of str to str
        The folder of each dataset.
    """

    def __init__(
        self, table: pd.DataFrame, columns_by_dataset: dict[str, list[str]], paths: dict[str, str]
    ):
        self.table = table.reset_index(drop=True)
        self.columns_by_dataset = columns_by_dataset
        self.paths = paths

    # ------------------------------------------------------------------ opening
    @classmethod
    def open(
        cls,
        datasets: str | Path | Iterable[str | Path],
        columns: list[str] | None = None,
        models: list[str] | None = None,
    ) -> Catalog:
        """Read the HEAD tables of one or more dataset folders.

        Parameters
        ----------
        datasets : str, Path or list of them
            Folder paths, or names of folders inside ``$ELYNX_OUTPUT_DIR`` (e.g.
            ``"ELYNX_TRAIN_03_dev"``).
        columns : list of str, optional
            HEAD columns to read (default: all). SNID, SIM_CLASSID and template columns are always
            read.
        models : list of str, optional
            Read only these models (default: all).

        Raises
        ------
        ValueError
            If two datasets have the same name, no objects are found, or a (DATASET, SNID) key
            repeats.

        Returns
        -------
        Catalog
            One row per object. Objects are identified by (DATASET, SNID), because the same SNID
            can appear in two datasets.

        Examples
        --------
        >>> cat = Catalog.open(["ELYNX_TRAIN_03_dev"])
        >>> cat.filter(z_true=(0, 0.5)).counts("MODEL")
        """
        if isinstance(datasets, (str, Path)):
            datasets = [datasets]
        if columns is not None:
            columns = list(
                dict.fromkeys(
                    ["SNID", "SIM_CLASSID", "SIM_TEMPLATE_KEY", "SIM_selected_template"]
                    + list(columns)
                )
            )
        frames: list[pd.DataFrame] = []
        cols_by_ds: dict[str, list[str]] = {}
        paths: dict[str, str] = {}
        for path in datasets:
            ddir = find_dataset(path)
            name = _dataset_name(ddir)
            if name in paths:
                raise ValueError(f"two datasets are called {name!r}: {paths[name]} and {ddir}")
            folders = _model_folders(ddir, name)
            if not folders:
                raise ValueError(
                    f"{ddir} has no model folders with Parquet files ({name}_<MODEL>/parquet)"
                )
            have = set()
            for model, folder in folders.items():
                if models is not None and model not in models:
                    continue
                h = _read_heads(folder, columns)
                if h.empty:
                    continue
                have |= set(h.columns)
                # one concat instead of two inserts: HEAD tables with many surveys have hundreds of
                # columns, and inserting into them makes pandas warn about a fragmented frame
                ids = pd.DataFrame({"DATASET": name, "MODEL": model}, index=h.index)
                frames.append(pd.concat([ids, h], axis=1))
            cols_by_ds[name] = sorted(have)
            paths[name] = str(ddir.resolve())
        if not frames:
            raise ValueError("no objects found")
        table = pd.concat(frames, ignore_index=True)
        table["SNID"] = table["SNID"].astype(str)
        if table.duplicated(KEY).any():
            dup = table.loc[table.duplicated(KEY), KEY].head(3).values.tolist()
            raise ValueError(f"repeated (DATASET, SNID) keys, e.g. {dup}")
        return cls(table, cols_by_ds, paths)

    # ------------------------------------------------------------------ basics
    def cards(self) -> dict[str, str]:
        """Survey cards stored in the datasets (``A_CARDS/``, written for made-up surveys).

        Returns
        -------
        dict of str to str
            Survey label -> path of its card's YAML file.

        Raises
        ------
        ValueError
            If two datasets hold different cards for the same survey label.
        """
        out: dict[str, str] = {}
        for name in sorted(self.paths):
            for p in sorted((Path(self.paths[name]) / "A_CARDS").glob("*.yaml")):
                label = p.stem.upper()
                if label in out and Path(out[label]).read_text() != p.read_text():
                    other = Path(out[label]).read_text().splitlines()
                    mine = p.read_text().splitlines()
                    # the date the card was made may differ; anything else is a clash
                    diff = [
                        (a, b)
                        for a, b in zip(other, mine, strict=False)
                        if a != b and not a.startswith(("made:", "made_by:"))
                    ]
                    if diff or len(other) != len(mine):
                        raise ValueError(
                            f"two datasets hold different cards for survey {label}: "
                            f"{out[label]} and {p}"
                        )
                    continue
                out.setdefault(label, str(p))
        return out

    def __len__(self) -> int:
        return len(self.table)

    def __repr__(self) -> str:
        return (
            f"Catalog({len(self)} objects, {self.table['MODEL'].nunique()} models, "
            f"datasets {list(self.paths)})"
        )

    @property
    def models(self) -> list[str]:
        """Names of the models in the catalog.

        Returns
        -------
        list of str
            Sorted model names.
        """
        return sorted(self.table["MODEL"].unique())

    def keys(self) -> pd.DataFrame:
        """The (DATASET, SNID) key of every object.

        Returns
        -------
        pandas.DataFrame
            Columns DATASET and SNID, in catalog order.
        """
        return self.table[KEY].copy()

    def counts(self, by: str = "MODEL") -> pd.Series:
        """Number of objects in each group.

        Parameters
        ----------
        by : str, default "MODEL"
            Column to group by.

        Returns
        -------
        pandas.Series
            Objects per value of ``by``, largest first.
        """
        return self.table.groupby(by).size().sort_values(ascending=False)

    def _subset(self, mask) -> Catalog:
        return Catalog(self.table[np.asarray(mask, bool)], self.columns_by_dataset, self.paths)

    # ------------------------------------------------------------------ filtering
    def filter(
        self,
        models: Iterable[str] | None = None,
        classids: Iterable[int] | None = None,
        datasets: Iterable[str] | None = None,
        z_true: tuple[float, float] | None = None,
        surveys: Iterable[str] | None = None,
        min_detections: int = 1,
        min_points: int | None = None,
        where: Callable[[pd.DataFrame], np.ndarray] | None = None,
    ) -> Catalog:
        """Keep the objects that pass every given condition.

        Parameters
        ----------
        models, classids, datasets : list, optional
            Keep only these models, class IDs (SIM_CLASSID) or datasets.
        z_true : tuple of float, optional
            (low, high) on the true redshift SIM_REDSHIFT_CMB (low <= z < high).
        surveys : list of str, optional
            Keep objects with at least ``min_detections`` detections in *each* of these surveys
            (column NDET_<SURVEY>; an object of a dataset without that survey fails).
        min_detections : int, default 1
            Detections needed in each survey of ``surveys``.
        min_points : int, optional
            At least this many observations in total (NOBS).
        where : callable, optional
            A function of the table that returns a True/False array, for anything else.

        Returns
        -------
        Catalog
            A new catalog; this one is not changed.

        Raises
        ------
        KeyError
            If no dataset has one of the ``surveys``.
        """
        t = self.table
        keep = np.ones(len(t), bool)
        if models is not None:
            keep &= t["MODEL"].isin(list(models)).to_numpy()
        if classids is not None:
            keep &= t["SIM_CLASSID"].isin([int(c) for c in classids]).to_numpy()
        if datasets is not None:
            keep &= t["DATASET"].isin(list(datasets)).to_numpy()
        if z_true is not None:
            z = t["SIM_REDSHIFT_CMB"].to_numpy(float)
            keep &= (z >= z_true[0]) & (z < z_true[1])
        for s in surveys or []:
            col = f"NDET_{s.upper()}"
            if col not in t:
                raise KeyError(f"no column {col}: no dataset has survey {s}")
            keep &= t[col].fillna(-1).to_numpy() >= min_detections
        if min_points is not None:
            keep &= t["NOBS"].to_numpy() >= min_points
        if where is not None:
            keep &= np.asarray(where(t), bool)
        return self._subset(keep)
