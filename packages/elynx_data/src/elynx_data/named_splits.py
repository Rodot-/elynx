"""Named splits stored inside a dataset (issue #187).

A dataset's splits live in its ``SPLITS/`` folder as small files that say which rows and columns
of the dataset each split uses. Nothing is copied.

* ``base.yaml`` + ``base.parquet``: the top split. The Parquet table is the outcome of the random
  draw (one row per object: DATASET, SNID, split, group), so the split never changes when the code
  does. The YAML file holds the settings that made it.
* ``<SUFFIX>.yaml``: a child split. It holds only rules, applied on top of its parent: which
  models, which surveys (per part), which columns, which days. A child can only narrow its
  parent, so an object never moves between train, val and test, and the parts stay disjoint.

Names: ``<DATASET>_TRAIN``, ``<DATASET>_VAL`` and ``<DATASET>_TEST`` for ``base``, and
``<DATASET>_TEST_<SUFFIX>`` for a child, for example ``ELYNX_FULL_01_TEST_EARLY``.

>>> fam = make_base("ELYNX_FULL_01")                       # once, after the dataset is made
>>> fam, part = load_split("ELYNX_FULL_01_TEST")           # later, by name
>>> cat = fam.catalog(part)                                # the test objects
"""

from __future__ import annotations

import datetime as _dt
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

import pandas as pd
import yaml

from elynx_data.catalog import KEY, Catalog, find_dataset
from elynx_data.splits import Split

if TYPE_CHECKING:
    from collections.abc import Iterable, Sequence

SPLITS_DIR = "SPLITS"
PARTS = ("train", "val", "test")
#: Keys a child split file may hold.
CHILD_KEYS = {"name", "parent", "models", "surveys", "columns", "window", "note"}
_SUFFIX = re.compile(r"^[A-Z0-9]+(_[A-Z0-9]+)*$")


def splits_dir(dataset: str | Path) -> Path:
    """The ``SPLITS`` folder of a dataset (a path, or a name inside ``$ELYNX_OUTPUT_DIR``)."""
    return find_dataset(dataset) / SPLITS_DIR


# --------------------------------------------------------------------------- the family
@dataclass
class SplitFamily:
    """The train, val and test parts of one split (``base`` or a child), with its rules.

    Parameters
    ----------
    dataset : Path
        The dataset folder.
    name : str
        ``base`` or the child's suffix (``EARLY``, ``SURVEY_EARLY``, ...).
    split : Split
        Which objects are in which part, after the chain's model filters.
    chain : list of str
        From ``base`` down to this split.
    models : list of str or None
        Only these models (None: all).
    surveys : dict
        Per part, the surveys to keep (None: all).
    columns : list of str or None
        Only these columns (None: all).
    window : tuple of float or None
        (days before, days after) the first detection (None: the whole light curve).
    """

    dataset: Path
    name: str
    split: Split
    chain: list[str]
    models: list[str] | None = None
    surveys: dict[str, list[str] | None] = field(default_factory=dict)
    columns: list[str] | None = None
    window: tuple[float, float] | None = None

    def part_name(self, part: str) -> str:
        """The full name of one part, e.g. ``ELYNX_FULL_01_TEST_EARLY``."""
        _check_part(part)
        out = f"{self.dataset.name}_{part.upper()}"
        return out if self.name == "base" else f"{out}_{self.name}"

    def keys(self, part: str) -> pd.DataFrame:
        """DATASET and SNID of the objects in one part."""
        _check_part(part)
        t = self.split.table
        return t.loc[t["split"] == part, KEY].reset_index(drop=True)

    def counts(self) -> pd.Series:
        """Objects per part."""
        return self.split.table["split"].value_counts().reindex(list(PARTS), fill_value=0)

    def catalog(self, part: str | None = None, columns: list[str] | None = None) -> Catalog:
        """The dataset's catalog, cut to this split (or to one part of it).

        Parameters
        ----------
        part : {"train", "val", "test"}, optional
            Default: all three parts.
        columns : list of str, optional
            HEAD columns to read; default: the split's ``columns``, or all.
        """
        cat = Catalog.open(self.dataset, columns=columns or self.columns, models=self.models)
        where = self.split.of(cat)
        keep = where != "" if part is None else where == part
        return Catalog(cat.table[keep], cat.columns_by_dataset, cat.paths)

    def loader_kwargs(self, part: str) -> dict[str, Any]:
        """Settings for :func:`~elynx_data.torch_data.make_loader` that apply the split's rules."""
        _check_part(part)
        out: dict[str, Any] = {}
        if self.surveys.get(part) is not None:
            out["surveys"] = list(self.surveys[part] or [])
        return out

    def prepare_kwargs(self) -> dict[str, Any]:
        """Settings for :class:`~elynx_data.prepare.Prepare` that apply this split's rules."""
        return {} if self.window is None else {"window": tuple(self.window)}


def _check_part(part: str) -> None:
    if part not in PARTS:
        raise ValueError(f"part must be one of {PARTS}, not {part!r}")


# --------------------------------------------------------------------------- making
def make_base(
    dataset: str | Path,
    method: str = "template",
    fractions: Sequence[float] = (0.8, 0.1, 0.1),
    seed: int = 1,
    min_templates: int = 20,
    force: bool = False,
) -> SplitFamily:
    """Draw the top split of a dataset and store it in ``SPLITS/base.{yaml,parquet}``.

    Parameters
    ----------
    dataset : str or Path
        A dataset folder, or its name inside ``$ELYNX_OUTPUT_DIR``.
    method, fractions, seed, min_templates
        See :meth:`elynx_data.splits.Split.make`. The default keeps objects that share a template
        together (models without templates are split object by object), with 80/10/10.
    force : bool, default False
        Replace an existing ``base``. Its children are kept and apply to the new one.

    Returns
    -------
    SplitFamily

    Raises
    ------
    FileExistsError
        If ``base`` exists and ``force`` is False.
    """
    ddir = find_dataset(dataset)
    sdir = ddir / SPLITS_DIR
    if (sdir / "base.parquet").exists() and not force:
        raise FileExistsError(f"{sdir / 'base.parquet'} exists (use force=True to replace it)")
    cat = Catalog.open(ddir, columns=[])
    split = Split.make(
        cat, method=method, fractions=fractions, seed=seed, min_templates=min_templates
    )
    sdir.mkdir(exist_ok=True)
    split.table[KEY + ["split", "group"]].to_parquet(sdir / "base.parquet", index=False)
    counts = split.table["split"].value_counts()
    info = {
        "name": "base",
        "rows": {
            "method": method,
            "fractions": dict(
                zip(PARTS, [float(x) for x in split.info["fractions"]], strict=True)
            ),
            "seed": int(seed),
            "min_templates": int(min_templates),
            "split_one_by_one": sorted(split.info.get("random_fallback", {})),
        },
        "objects": {p: int(counts.get(p, 0)) for p in PARTS},
        "made": _dt.datetime.now().isoformat(timespec="seconds"),
    }
    (sdir / "base.yaml").write_text(yaml.safe_dump(info, sort_keys=False))
    write_readme(ddir)
    return load_family(ddir, "base")


def write_child(
    dataset: str | Path,
    name: str,
    parent: str = "base",
    models: Iterable[str] | None = None,
    surveys: Iterable[str] | dict[str, Iterable[str] | None] | None = None,
    columns: Iterable[str] | None = None,
    window: Sequence[float] | None = None,
    note: str = "",
    force: bool = False,
) -> SplitFamily:
    """Write a child split: rules that narrow its parent.

    Parameters
    ----------
    dataset : str or Path
        A dataset folder, or its name inside ``$ELYNX_OUTPUT_DIR``.
    name : str
        The suffix, in capitals (``EARLY``); the test part is then ``<DATASET>_TEST_EARLY``.
    parent : str, default "base"
    models : list of str, optional
        Keep only these models.
    surveys : list of str, or dict of part -> list, optional
        Keep only these surveys (in every part, or per part).
    columns : list of str, optional
        Keep only these HEAD columns.
    window : (float, float), optional
        Keep only observations from ``window[0]`` days before to ``window[1]`` days after the
        first detection.
    note : str
        What the split is for.
    force : bool, default False
        Replace an existing child of that name.

    Returns
    -------
    SplitFamily

    Raises
    ------
    ValueError
        For a bad name, or rules that would widen the parent.
    """
    sdir = splits_dir(dataset)
    if name == "base" or not _SUFFIX.match(name):
        raise ValueError(f"a child's name is capitals, digits and _ (e.g. EARLY), not {name!r}")
    path = sdir / f"{name}.yaml"
    if path.exists() and not force:
        raise FileExistsError(f"{path} exists (use force=True to replace it)")
    info: dict[str, Any] = {"name": name, "parent": parent}
    if models is not None:
        info["models"] = sorted(models)
    if surveys is not None:
        info["surveys"] = (
            {p: (None if v is None else list(v)) for p, v in surveys.items()}
            if isinstance(surveys, dict)
            else list(surveys)
        )
    if columns is not None:
        info["columns"] = list(columns)
    if window is not None:
        info["window"] = [float(window[0]), float(window[1])]
    if note:
        info["note"] = note
    path.write_text(yaml.safe_dump(info, sort_keys=False))
    try:
        fam = load_family(sdir.parent, name)
    except Exception:
        path.unlink()
        raise
    write_readme(sdir.parent)
    return fam


# --------------------------------------------------------------------------- loading
def _read(sdir: Path, name: str) -> dict:
    path = sdir / f"{name}.yaml"
    if not path.exists():
        have = sorted(p.stem for p in sdir.glob("*.yaml"))
        raise FileNotFoundError(f"no split {name!r} in {sdir} (have: {have})")
    info = yaml.safe_load(path.read_text()) or {}
    if name != "base":
        bad = set(info) - CHILD_KEYS
        if bad:
            raise ValueError(f"{path}: unknown keys {sorted(bad)} (allowed: {sorted(CHILD_KEYS)})")
    return info


def _narrow(have: list[str] | None, want: list[str] | None, what: str, name: str) -> list | None:
    if want is None:
        return have
    if have is not None and not set(want) <= set(have):
        raise ValueError(
            f"split {name!r} would add {what} {sorted(set(want) - set(have))} that its parent "
            "doesn't have; a child can only narrow its parent"
        )
    return list(want)


def load_family(dataset: str | Path, name: str = "base") -> SplitFamily:
    """Read one split (``base`` or a child) of a dataset, applying its parent chain.

    Raises
    ------
    FileNotFoundError
        If the dataset has no such split.
    ValueError
        If a child widens its parent, or the parent chain loops.
    """
    ddir = find_dataset(dataset)
    sdir = ddir / SPLITS_DIR
    chain: list[str] = []
    infos: list[dict] = []
    cur = name
    while True:
        if cur in chain:
            raise ValueError(f"split parents loop: {' -> '.join(chain + [cur])}")
        info = _read(sdir, cur)
        chain.append(cur)
        infos.append(info)
        if cur == "base":
            break
        cur = str(info.get("parent", "base"))
    chain.reverse()
    infos.reverse()
    table = pd.read_parquet(sdir / "base.parquet")
    table["DATASET"] = table["DATASET"].astype(str)
    table["SNID"] = table["SNID"].astype(str)
    models: list[str] | None = None
    surveys: dict[str, list[str] | None] = {p: None for p in PARTS}
    columns: list[str] | None = None
    window: tuple[float, float] | None = None
    for nm, info in zip(chain[1:], infos[1:], strict=True):
        models = _narrow(models, info.get("models"), "models", nm)
        s = info.get("surveys")
        if s is not None:
            per = s if isinstance(s, dict) else {p: s for p in PARTS}
            for p in PARTS:
                surveys[p] = _narrow(surveys[p], per.get(p), f"{p} surveys", nm)
        columns = _narrow(columns, info.get("columns"), "columns", nm)
        if info.get("window") is not None:
            lo, hi = (float(x) for x in info["window"])
            if window is not None and (lo > window[0] or hi > window[1]):
                raise ValueError(
                    f"split {nm!r}: window {[lo, hi]} is wider than its parent's {list(window)}"
                )
            window = (lo, hi)
    if models is not None:
        # the model of each object is in the catalog; keep the stored rows of those models
        cat = Catalog.open(ddir, columns=[], models=models)
        keep = table.merge(cat.table[KEY], on=KEY, how="inner")
        table = keep
    split = Split(table, {**infos[0].get("rows", {}), "named": name})
    return SplitFamily(ddir, name, split, chain, models, surveys, columns, window)


def parse_name(full_name: str) -> tuple[Path, str, str]:
    """Split ``ELYNX_FULL_01_TEST_EARLY`` into (dataset folder, part, split name).

    The dataset is the longest prefix that names a dataset folder with a ``SPLITS`` folder.

    Raises
    ------
    ValueError
        If no prefix of the name is such a dataset.
    """
    m = list(re.finditer(r"_(TRAIN|VAL|TEST)(?=_|$)", full_name))
    tried = []
    for hit in reversed(m):
        ds = full_name[: hit.start()]
        rest = full_name[hit.end() :].lstrip("_")
        tried.append(ds)
        try:
            ddir = find_dataset(ds)
        except FileNotFoundError:
            continue
        if (ddir / SPLITS_DIR).is_dir():
            return ddir, hit.group(1).lower(), rest or "base"
    raise ValueError(
        f"{full_name!r} is not <DATASET>_<TRAIN|VAL|TEST>[_<SUFFIX>] for a dataset with a "
        f"{SPLITS_DIR} folder (tried {tried}; set ELYNX_OUTPUT_DIR to find datasets by name)"
    )


def load_split(full_name: str) -> tuple[SplitFamily, str]:
    """Load a split by its full name, e.g. ``ELYNX_FULL_01_TEST_EARLY``.

    Returns
    -------
    (SplitFamily, str)
        The split's family and the part (``"test"``).
    """
    ddir, part, name = parse_name(full_name)
    return load_family(ddir, name), part


# --------------------------------------------------------------------------- checking
def check(dataset: str | Path) -> list[str]:
    """Problems with a dataset's splits; an empty list means all is well.

    Checks that every object of the dataset is in exactly one part of ``base`` and nothing else
    is, that no group (template, host) is in two parts, and that every child loads (only narrows
    its parent).
    """
    ddir = find_dataset(dataset)
    sdir = ddir / SPLITS_DIR
    if not (sdir / "base.parquet").exists():
        return [f"{sdir} has no base split (elynx split make)"]
    out: list[str] = []
    t = pd.read_parquet(sdir / "base.parquet")
    t["SNID"] = t["SNID"].astype(str)
    dup = t.duplicated(KEY)
    if dup.any():
        out.append(f"{int(dup.sum())} objects are in base more than once")
    bad = ~t["split"].isin(PARTS)
    if bad.any():
        out.append(f"{int(bad.sum())} objects have a part other than {PARTS}")
    crossing = t.groupby("group")["split"].nunique()
    if (crossing > 1).any():
        out.append(f"{int((crossing > 1).sum())} groups are in more than one part")
    cat = Catalog.open(ddir, columns=[])
    m = cat.table[KEY].merge(t[KEY], on=KEY, how="outer", indicator=True)
    new = int((m["_merge"] == "left_only").sum())
    gone = int((m["_merge"] == "right_only").sum())
    if new:
        out.append(f"{new} objects of the dataset are in no part (added after the split?)")
    if gone:
        out.append(f"{gone} objects in base are not in the dataset")
    for p in sorted(sdir.glob("*.yaml")):
        if p.stem == "base":
            continue
        try:
            load_family(ddir, p.stem)
        except Exception as e:  # noqa: BLE001  (report every problem, not only the first)
            out.append(f"{p.name}: {e}")
    return out


def list_splits(dataset: str | Path) -> pd.DataFrame:
    """One row per split of a dataset: name, parent, objects per part, and its rules."""
    ddir = find_dataset(dataset)
    rows = []
    for p in sorted((ddir / SPLITS_DIR).glob("*.yaml"), key=lambda x: (x.stem != "base", x.stem)):
        fam = load_family(ddir, p.stem)
        n = fam.counts()
        info = yaml.safe_load(p.read_text()) or {}
        rows.append(
            {
                "split": p.stem,
                "parent": "" if p.stem == "base" else info.get("parent", "base"),
                "test_name": fam.part_name("test"),
                **{p_: int(n[p_]) for p_ in PARTS},
                "models": "all" if fam.models is None else len(fam.models),
                "surveys": "all"
                if all(v is None for v in fam.surveys.values())
                else "; ".join(f"{k}: {','.join(v or ['all'])}" for k, v in fam.surveys.items()),
                "window": ""
                if fam.window is None
                else f"{fam.window[0]:g} to {fam.window[1]:g} d",
                "note": info.get("note", ""),
            }
        )
    return pd.DataFrame(rows)


def write_readme(dataset: str | Path) -> Path:
    """Write ``SPLITS/README.md``: the splits, their names and counts."""
    ddir = find_dataset(dataset)
    tab = list_splits(ddir)
    lines = [
        f"# Splits of {ddir.name}",
        "",
        "Each split is a file here that picks rows and columns of this dataset; nothing is",
        "copied. `base.parquet` says which part (train, val, test) each object is in; the other",
        "files are rules that narrow their parent. Load one by name with elynx_data:",
        "",
        "```python",
        "from elynx_data.named_splits import load_split",
        f'fam, part = load_split("{ddir.name}_TEST")',
        "cat = fam.catalog(part)",
        "```",
        "",
        "| split | names | parent | train | val | test | rules | note |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for _, r in tab.iterrows():
        suffix = "" if r["split"] == "base" else f"_{r['split']}"
        names = f"{ddir.name}_{{TRAIN,VAL,TEST}}{suffix}"
        rules = ", ".join(
            x
            for x in (
                "" if r["models"] == "all" else f"{r['models']} models",
                "" if r["surveys"] == "all" else f"surveys {r['surveys']}",
                "" if not r["window"] else f"window {r['window']}",
            )
            if x
        )
        lines.append(
            f"| {r['split']} | `{names}` | {r['parent']} | {r['train']} | {r['val']} | "
            f"{r['test']} | {rules} | {r['note']} |"
        )
    path = ddir / SPLITS_DIR / "README.md"
    path.write_text("\n".join(lines) + "\n")
    return path
