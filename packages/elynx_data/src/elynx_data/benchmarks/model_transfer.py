"""T10: model transfer.

T8 asks how well a classifier works on a survey it never saw; T10 asks how well it works on an
astrophysical model it never saw. In each broad class with more than one model, one model (or one
family of models made the same way) is left out of training, and the classifier is tested on that
model's objects. Real transients match no simulation model exactly, so the drop against having the
model in training is a proxy for what to expect on real data.

Three settings:

- ``elynx``: train and test within elynx (all broad classes);
- ``elasticc``: train and test within ELAsTiCC (its broad classes with more than one model);
- ``cross``: train on elynx without the model, test on ELAsTiCC's objects of the same model.

Families come from the run file (``model_transfer.families``), so they can be changed or split
(for example 91T-like SNe Ia as their own family).
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import HOST_FEATURES, LC_FEATURES, make_model, split
from .compare import derive
from .progress import Steps
from .report import Report

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "settings": ["elynx", "elasticc", "cross"],
    "units": ["model", "family"],
    "models": ["lgbm"],
    "seeds": [0, 1, 2],
    "test_fraction": 0.2,
    "host_features": False,
    "jobs": 16,
    "families": {},
}


def family_of(models: list[str], families: dict[str, list[str]]) -> dict[str, str]:
    """Family of each model; a model in no family is its own family.

    Parameters
    ----------
    models : list of str
    families : dict
        Family name -> its models (from the run file).

    Returns
    -------
    dict
        Model -> family name.

    Raises
    ------
    ValueError
        If a model is listed in two families.
    """
    out: dict[str, str] = {}
    for fam, members in (families or {}).items():
        for m in members:
            if m in out:
                raise ValueError(f"model {m!r} is in two families: {out[m]!r} and {fam!r}")
            out[m] = fam
    return {m: out.get(m, m) for m in models}


def folds(groups: dict[str, str], families: dict[str, list[str]], units: list[str]) -> list[dict]:
    """The hold-out folds of one side.

    Parameters
    ----------
    groups : dict
        Model -> broad class, for the models present on this side.
    families : dict
        Family name -> models.
    units : list of {"model", "family"}

    Returns
    -------
    list of dict
        Each with ``unit`` ("model" or "family"), ``name``, ``group`` and ``held`` (models). Only
        broad classes with more than one model get folds, and a fold never holds out a whole broad
        class. Family folds are made only for families with at least two models in the class
        (otherwise they repeat a model fold).
    """
    by_group: dict[str, list[str]] = {}
    for m, g in groups.items():
        if g:
            by_group.setdefault(g, []).append(m)
    fam = family_of(sorted(groups), families)
    out = []
    for g, members in sorted(by_group.items()):
        members = sorted(members)
        if len(members) < 2:
            continue
        if "model" in units:
            out += [{"unit": "model", "name": m, "group": g, "held": [m]} for m in members]
        if "family" in units:
            fams: dict[str, list[str]] = {}
            for m in members:
                fams.setdefault(fam[m], []).append(m)
            for f, held in sorted(fams.items()):
                if 2 <= len(held) < len(members):
                    out.append({"unit": "family", "name": f, "group": g, "held": held})
    return out


def _side_table(path: str, side: str, cmap: BenchClassMap, elasticc_groups: bool) -> pd.DataFrame:
    """Features of one side with ``LABEL`` = broad class ("" when not used)."""
    df = derive(pd.read_parquet(path))
    group = cmap.group_of(side)
    lab = df["MODEL"].map(group).fillna("")
    if elasticc_groups:  # only broad classes ELAsTiCC has
        keep = {g for g, m in cmap.groups.items() if m["elasticc"]}
        lab = lab.where(lab.isin(keep), "")
    df["LABEL"] = lab.to_numpy()
    return df[df["LABEL"] != ""].reset_index(drop=True)


def _fit(kind: str, seed: int, jobs: int, x: np.ndarray, y: np.ndarray) -> Any:
    return make_model(kind, seed, jobs).fit(x, y)


def _score_fold(
    fold: dict, pred_out: np.ndarray, pred_in: np.ndarray, y: np.ndarray, models: np.ndarray,
    test: np.ndarray,
) -> dict:  # fmt: skip
    """Scores of one fold: held-out objects, and every other test object."""
    from sklearn.metrics import balanced_accuracy_score

    held = np.isin(models, fold["held"]) & test
    other = ~np.isin(models, fold["held"]) & test
    out: dict[str, Any] = {
        "n_held": int(held.sum()),
        "recall_out": float((pred_out[held] == fold["group"]).mean()) if held.any() else np.nan,
        "recall_in": float((pred_in[held] == fold["group"]).mean()) if held.any() else np.nan,
    }
    out["drop"] = out["recall_in"] - out["recall_out"]
    if other.any():
        out["others_bacc_out"] = float(balanced_accuracy_score(y[other], pred_out[other]))
        out["others_bacc_in"] = float(balanced_accuracy_score(y[other], pred_in[other]))
    wrong = pd.Series(pred_out[held])
    wrong = wrong[wrong != fold["group"]].value_counts(normalize=False)
    out["goes_to"] = ", ".join(
        f"{k} ({v / max(held.sum(), 1):.0%})" for k, v in wrong.head(3).items()
    )
    return out


def run_fold_set(
    setting: str, train: pd.DataFrame, test: pd.DataFrame | None, cols: list[str], fds: list[dict],
    kind: str, seed: int, frac: float, jobs: int,
) -> list[dict]:  # fmt: skip
    """All folds of one setting, model kind and seed.

    Parameters
    ----------
    setting : {"elynx", "elasticc", "cross"}
    train : DataFrame
        Training side (``LABEL``, ``MODEL`` and the feature columns).
    test : DataFrame or None
        Other side to test on (``cross``); None tests on the training side's held-out split.
    cols : list of str
        Feature columns.
    fds : list of dict
        Folds (:func:`folds`).
    kind : str
        Model kind (``lgbm`` or ``rf``).
    seed : int
    frac : float
        Test share of each model's objects (within-side settings).
    jobs : int

    Returns
    -------
    list of dict
        One row per fold.
    """
    y = train["LABEL"].to_numpy()
    models = train["MODEL"].to_numpy()
    x = train[cols].to_numpy(float)
    is_test = split(pd.Series(models), frac, seed)
    m_in = _fit(kind, seed, jobs, x[~is_test], y[~is_test])
    if test is None:
        xt, yt, mt, tmask = x, y, models, is_test
    else:
        xt, yt = test[cols].to_numpy(float), test["LABEL"].to_numpy()
        mt, tmask = test["SHARED"].fillna("").astype(str).to_numpy(), np.ones(len(test), bool)
    pred_in = m_in.predict(xt)
    rows = []
    for fd in fds:
        keep = ~is_test & ~np.isin(models, fd["held"])
        if test is not None and not np.isin(mt, fd["held"]).any():
            continue  # nothing of this model on the other side
        m_out = _fit(kind, seed, jobs, x[keep], y[keep])
        r = _score_fold(fd, m_out.predict(xt), pred_in, yt, mt, tmask)
        rows.append({"setting": setting, "unit": fd["unit"], "held_out": fd["name"],
                     "group": fd["group"], "models": "+".join(fd["held"]), "model": kind,
                     "seed": seed, **r})  # fmt: skip
        logger.info("T10 %s %s %s seed %d: recall %.2f -> %.2f", setting, fd["unit"], fd["name"],
                    seed, r["recall_in"], r["recall_out"])  # fmt: skip
    return rows


def run_model_transfer(
    cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None
) -> Path:
    """Run T10 and write its report to ``<run_dir>/T10``.

    Parameters
    ----------
    cfg : dict
        Run settings (``model_transfer`` section).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    mc = {**DEFAULTS, **(cfg.get("model_transfer") or {})}
    frac, jobs = float(mc["test_fraction"]), int(mc["jobs"])
    cols_all = LC_FEATURES + (HOST_FEATURES if mc["host_features"] else [])
    windows: dict[str, tuple[str, str]] = {"all": ("elynx", "elasticc")}
    for k in paths:
        if k.startswith("elynx_") and f"elasticc_{k[6:]}" in paths:
            windows[k[6:]] = (k, f"elasticc_{k[6:]}")
    rows: list[dict] = []
    steps = Steps("T10", len(windows) * len(mc["settings"]) * len(mc["models"]) * len(mc["seeds"]))
    for wname, (ka, kb) in windows.items():
        tabs = {}
        for setting in mc["settings"]:
            if setting == "elynx":
                tr, te = _side_table(paths[ka], "elynx", cmap, False), None
                groups = cmap.group_of("elynx")
            elif setting == "elasticc":
                tr, te = _side_table(paths[kb], "elasticc", cmap, True), None
                # one name per physical model: ELAsTiCC's SLSN-I with and without a host are one
                shared = tr["SHARED"].fillna("").astype(str)
                tr["MODEL"] = shared.where(shared != "", tr["MODEL"]).to_numpy()
                groups = cmap.group_of("elynx")
            elif setting == "cross":
                tr = _side_table(paths[ka], "elynx", cmap, True)
                te = _side_table(paths[kb], "elasticc", cmap, True)
                te = te[te["SHARED"].fillna("").astype(str) != ""].reset_index(drop=True)
                groups = cmap.group_of("elynx")
            else:
                raise ValueError(f"unknown T10 setting {setting!r}")
            present = set(tr["MODEL"])
            fds = folds({m: g for m, g in groups.items() if m in present},
                        mc["families"], list(mc["units"]))  # fmt: skip
            cols = [c for c in cols_all if c in tr and (te is None or c in te)]
            tabs[setting] = len(fds)
            for kind in mc["models"]:
                for seed in [int(s) for s in mc["seeds"]]:
                    steps(f"{wname} {setting} {kind} seed {seed} ({len(fds)} folds)")
                    for r in run_fold_set(setting, tr, te, cols, fds, kind, seed, frac, jobs):
                        rows.append({"window": wname, **r})
        logger.info("T10: window %s done (%s folds)", wname, tabs)
    return write_report(cfg, rows)


def write_report(
    cfg: dict, rows: list[dict], folder: str = "T10", title: str = "T10: model transfer"
) -> Path:
    """Write T10's report from its fold rows.

    Parameters
    ----------
    cfg : dict
        Run settings.
    rows : list of dict
        One row per (window, setting, fold, model kind, seed).
    folder, title : str, optional
        Report folder under the run folder, and title (``T10nn`` for the networks).

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    rep = Report(Path(cfg["run_dir"]) / folder, title, cfg)
    rep.section(
        "How to read this",
        "In each broad class with more than one model, one model (`unit` = model) or one family "
        "of models (`unit` = family) is left out of training. `recall_in`: the share of its test "
        "objects put in the right broad class by a classifier trained with it; `recall_out`: the "
        "same without it; `drop` = recall_in - recall_out. `others_bacc_*`: balanced accuracy on "
        "every other test object, with and without the held-out model in training. `goes_to`: the "
        "wrong broad classes its objects are put in instead (first seed). Settings: `elynx` "
        "(within elynx), `elasticc` (within ELAsTiCC), `cross` (trained on elynx without the "
        "model, tested on ELAsTiCC's objects of it).",
    )
    if not len(res):
        rep.section("Results", "No folds: no broad class has more than one model.")
        return rep.write()
    keys = ["window", "setting", "unit", "group", "held_out", "models", "model"]
    num = ["n_held", "recall_in", "recall_out", "drop", "others_bacc_in", "others_bacc_out"]
    num = [c for c in num if c in res]
    per = res.groupby(keys, sort=False)[num].mean().reset_index()
    first = res[res["seed"] == res["seed"].min()].set_index(keys)["goes_to"]
    per = per.join(first, on=keys)
    summ = (per.groupby(["window", "setting", "unit", "group"], sort=False)
            .agg(folds=("drop", "size"), mean_drop=("drop", "mean"),
                 worst_drop=("drop", "max"), mean_recall_out=("recall_out", "mean"))
            .reset_index())  # fmt: skip
    rep.section(
        "Mean drop per broad class",
        "Means over the held-out models or families of each class (and over seeds).",
    )
    rep.table(summ.set_index("window"))
    rep.section("Every fold")
    rep.table(per.set_index("window"))
    rep.add_numbers("folds", res.to_dict("records"))
    rep.add_numbers("summary", summ.to_dict("records"))
    path = rep.write()
    logger.info("%s report: %s", folder, path)
    return path
