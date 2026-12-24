"""T11 (issue #142): survey transfer and model transfer together.

A classifier trained on the randomized surveys only, with one family of models of a broad class
left out, is tested on that family's objects seen by a real survey it never saw. That is the
closest elynx comes to "real transients seen by a real survey". Three other cells separate the
two effects, for each held-out real survey X (T8's list) and family F (T10's families):

========================  ======================  =====================
training surveys          all models              family F left out
========================  ======================  =====================
real surveys except X     reference               T10 alone
randomized surveys only   T8 alone                T11 (both)
========================  ======================  =====================

Features are T8's (per-band features on a wavelength grid, so any filter set can be read), with
T8's LightGBM; labels are broad classes (a left-out family's fine class can't be learned). The
test rows are X's observations of F's test objects; objects are split once per seed into training
and test objects, so no object is in both.

Each cell's score is the recall of F's objects (the share put in the right broad class). The drops
from the reference: ``drop_t10`` (family left out), ``drop_t8`` (randomized surveys), ``drop_t11``
(both), and ``interaction`` = drop_t11 - drop_t8 - drop_t10: above 0 the two effects compound,
below 0 they overlap. ``false_in_*`` is the share of X's objects of other classes put in F's class,
so a classifier that calls everything one class doesn't look good by recall alone.

The randomized-only fits don't depend on X, so they are shared across held-out surveys. Cells
with fewer than ``min_test`` test objects are skipped and listed in the report.

With ``elasticc`` on (issue #164), ELAsTiCC's LSST light curves of the models elynx shares with it
are one more test set (``held_out`` = ``ELASTICC``). No ELAsTiCC object is trained on, and LSST is
in training, so this is an unseen-simulation test rather than an unseen-survey one; its ``ref``
and ``t10`` cells are trained on all real surveys.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import split
from .model_transfer import folds
from .progress import Steps
from .report import Report
from .survey_transfer import OVERALL, _fit, elasticc_survey_features, survey_features

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "held_out": None,  # default: T8's held-out surveys (``surveys.held_out``)
    "families": None,  # default: T10's families (``model_transfer.families``)
    "seeds": [0, 1, 2],
    "min_test": 20,
    "test_fraction": 0.2,
    "rounds": 300,
    "jobs": 16,
    "elasticc": True,  # also test on ELAsTiCC's objects of shared models (needs tests.elasticc)
}

CELLS = ("ref", "t10", "t8", "t11")


def effects(recall: dict[str, float]) -> dict[str, float]:
    """The drops from the reference cell, and their interaction.

    Parameters
    ----------
    recall : dict
        Recall of the held-out family's objects in each cell: ``ref`` (real surveys, all models),
        ``t10`` (real surveys, family left out), ``t8`` (randomized surveys, all models), ``t11``
        (randomized surveys, family left out).

    Returns
    -------
    dict
        ``drop_t10``, ``drop_t8``, ``drop_t11`` and ``interaction``.
    """
    d10 = recall["ref"] - recall["t10"]
    d8 = recall["ref"] - recall["t8"]
    d11 = recall["ref"] - recall["t11"]
    return {"drop_t10": d10, "drop_t8": d8, "drop_t11": d11, "interaction": d11 - d8 - d10}


def score_cells(
    cells: dict[str, Any], group: str, x_fam: np.ndarray, x_not_g: np.ndarray,
    x_other: np.ndarray, y_other: np.ndarray,
) -> dict[str, float]:  # fmt: skip
    """Recall, drops, false-in shares and balanced accuracies of one survey and family.

    Parameters
    ----------
    cells : dict
        Classifier of each cell (``ref``, ``t10``, ``t8``, ``t11``).
    group : str
        The family's broad class.
    x_fam : ndarray
        Features of the family's test objects.
    x_not_g : ndarray
        Features of the test objects of other broad classes.
    x_other, y_other : ndarray
        Features and broad classes of the test objects outside the family.

    Returns
    -------
    dict
        ``recall_*``, the drops (:func:`effects`), ``false_in_*`` (other classes' objects put in
        the family's class) and ``others_bacc_ref`` / ``others_bacc_t11``.
    """
    from sklearn.metrics import balanced_accuracy_score

    recall = {k: float((m.predict(x_fam) == group).mean()) for k, m in cells.items()}
    r: dict[str, float] = {**{f"recall_{k}": v for k, v in recall.items()}, **effects(recall)}
    for k in CELLS:
        # a high recall means little if the classifier puts everything in the family's class
        if len(x_not_g):
            r[f"false_in_{k}"] = float((cells[k].predict(x_not_g) == group).mean())
        if len(x_other) and k in ("ref", "t11"):
            r[f"others_bacc_{k}"] = float(
                balanced_accuracy_score(y_other, cells[k].predict(x_other))
            )
    return r


def run_survey_model_transfer(cfg: dict, cmap: BenchClassMap | None = None) -> Path:
    """Run T11 and write its report to ``<run_dir>/T11``.

    Parameters
    ----------
    cfg : dict
        Run settings (``survey_model_transfer`` section; held-out surveys default to
        ``surveys.held_out`` and families to ``model_transfer.families``; ``tests.elasticc`` is
        the ELAsTiCC dataset for the ``elasticc`` test).
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    sc = {**DEFAULTS, **(cfg.get("survey_model_transfer") or {})}
    held_out = sc["held_out"] or (cfg.get("surveys") or {}).get("held_out", [])
    held_out = [str(s).upper() for s in held_out]
    families = sc["families"]
    if families is None:
        families = (cfg.get("model_transfer") or {}).get("families") or {}
    seeds = [int(s) for s in sc["seeds"]]
    frac, jobs, rounds = float(sc["test_fraction"]), int(sc["jobs"]), int(sc["rounds"])
    min_test = int(sc["min_test"])

    df = pd.read_parquet(survey_features(cfg, cmap))
    feats = [str(c) for c in df.columns if str(c).rsplit("_w", 1)[-1].isdigit() or c in OVERALL]
    y = df["GROUP"].astype(str)
    ok = (y != "").to_numpy()
    df, y = df[ok].reset_index(drop=True), y[ok].reset_index(drop=True)
    x = df[feats].to_numpy(float)
    yv = y.to_numpy()
    models = df["MODEL"].astype(str).to_numpy()
    rand = df["SURVEY"].astype(str).str.startswith("MU").to_numpy()
    real = ~rand
    survey = df["SURVEY"].astype(str).str.upper().to_numpy()
    key = df["MODEL"].astype(str) + "/" + df["SNID"].astype(str)
    obj = df[["MODEL", "SNID"]].astype(str).drop_duplicates().reset_index(drop=True)
    groups = dict(zip(df["MODEL"].astype(str), y, strict=True))
    fds = folds(groups, families, ["family"])
    if not fds:
        logger.warning("T11: no broad class has two families; nothing to do")
    ela = None
    if sc["elasticc"]:
        ela_ds = (cfg.get("tests") or {}).get("elasticc")
        if ela_ds and Path(ela_ds).exists():
            ela = pd.read_parquet(elasticc_survey_features(cfg, cmap))
            ela = ela[ela["GROUP"].astype(str) != ""].reset_index(drop=True)
        else:
            logger.warning("T11: no ELAsTiCC dataset (tests.elasticc); its test is skipped")

    def fit(mask: np.ndarray, seed: int) -> Any:
        w = 1.0 / key[mask].map(key[mask].value_counts()).to_numpy(float)
        return _fit(x[mask], yv[mask], w, seed, jobs, rounds)

    rows: list[dict] = []
    skipped: list[dict] = []
    steps = Steps("T11", len(seeds) * max(len(held_out) + (ela is not None), 1))
    for seed in seeds:
        test_obj = set((obj["MODEL"] + "/" + obj["SNID"])[split(obj["MODEL"], frac, seed)])
        is_test = key.isin(test_obj).to_numpy()
        train = ~is_test
        c_fits: dict[str, Any] = {}  # randomized-only fits, shared across held-out surveys
        for held in held_out:
            steps(f"seed {seed}: held-out survey {held}")
            at_x = survey == held
            b = real & ~at_x & train
            ref = None
            for fd in fds:
                fam = np.isin(models, fd["held"])
                te = at_x & is_test & fam
                n = int(te.sum())
                if n < min_test:
                    if seed == seeds[0]:
                        skipped.append({"held_out": held, "group": fd["group"],
                                        "family": fd["name"], "n_test": n})  # fmt: skip
                    continue
                ref = ref if ref is not None else fit(b, seed)
                fkey = f"{fd['name']}/{fd['group']}"
                if "all" not in c_fits:
                    c_fits["all"] = fit(rand & train, seed)
                if fkey not in c_fits:
                    c_fits[fkey] = fit(rand & train & ~fam, seed)
                cells = {"ref": ref, "t10": fit(b & ~fam, seed), "t8": c_fits["all"],
                         "t11": c_fits[fkey]}  # fmt: skip
                other = at_x & is_test & ~fam
                not_g = at_x & is_test & (yv != fd["group"])
                rows.append({
                    "seed": seed, "held_out": held, "group": fd["group"], "family": fd["name"],
                    "models": "+".join(fd["held"]), "n_test": n,
                    **score_cells(cells, fd["group"], x[te], x[not_g], x[other], yv[other]),
                })  # fmt: skip
            logger.info("T11 seed %d %s done", seed, held)
        if ela is not None:
            steps(f"seed {seed}: ELAsTiCC")
            xe = ela[feats].to_numpy(float)
            ye = ela["GROUP"].astype(str).to_numpy()
            shared = ela["SHARED"].astype(str).to_numpy()
            b = real & train  # no survey is held out: LSST is in training
            ref = None
            for fd in fds:
                te = np.isin(shared, fd["held"])
                n = int(te.sum())
                if n < min_test:
                    if seed == seeds[0]:
                        skipped.append({"held_out": "ELASTICC", "group": fd["group"],
                                        "family": fd["name"], "n_test": n})  # fmt: skip
                    continue
                fam = np.isin(models, fd["held"])
                ref = ref if ref is not None else fit(b, seed)
                fkey = f"{fd['name']}/{fd['group']}"
                if "all" not in c_fits:
                    c_fits["all"] = fit(rand & train, seed)
                if fkey not in c_fits:
                    c_fits[fkey] = fit(rand & train & ~fam, seed)
                cells = {"ref": ref, "t10": fit(b & ~fam, seed), "t8": c_fits["all"],
                         "t11": c_fits[fkey]}  # fmt: skip
                rows.append({
                    "seed": seed, "held_out": "ELASTICC", "group": fd["group"],
                    "family": fd["name"], "models": "+".join(fd["held"]), "n_test": n,
                    **score_cells(cells, fd["group"], xe[te], xe[ye != fd["group"]], xe[~te],
                                  ye[~te]),
                })  # fmt: skip
            logger.info("T11 seed %d ELAsTiCC done", seed)
    return write_report(cfg, rows, skipped, min_test)


def write_report(
    cfg: dict, rows: list[dict], skipped: list[dict], min_test: int, network: bool = False
) -> Path:
    """Write T11's report (``T11nn`` with ``network``).

    Parameters
    ----------
    cfg : dict
        Run settings.
    rows : list of dict
        One row per (seed, held-out survey, family).
    skipped : list of dict
        Cells with too few test objects (first seed).
    min_test : int
        The threshold they missed.
    network : bool, default False
        T8's network instead of LightGBM (:func:`run_survey_model_transfer_nn`).

    Returns
    -------
    Path
        The report file.
    """
    res = pd.DataFrame(rows)
    name = "T11nn" if network else "T11"
    title = "T11: survey and model transfer together" + (", with T8's network" if network else "")
    rep = Report(Path(cfg["run_dir"]) / name, title, cfg)
    rep.section(
        "How to read this",
        "For each real survey X held out of training and each family F of models left out of a "
        "broad class: the share of F's objects, as seen by X, put in the right broad class "
        "(`recall_*`), by four classifiers: `ref` (trained on the real surveys except X, all "
        "models), `t10` (the same without F), `t8` (trained on the randomized surveys only, all "
        "models) and `t11` (randomized surveys only, without F: the estimate for real transients "
        "of an unseen kind seen by an unseen survey). `drop_*` = recall_ref - recall_*. "
        "`interaction` = drop_t11 - drop_t8 - drop_t10: above 0 the two effects compound, below 0 "
        "they overlap. `false_in_*`: the share of X's test objects of other broad classes put in "
        "F's class; a high recall with a high `false_in` means the classifier calls most objects "
        "that class. `others_bacc_*`: balanced accuracy on X's other test objects. Features are "
        "T8's (tied to wavelength); labels are broad classes. Means over the seeds in which the "
        "cell had enough test objects (`seeds`). `ELASTICC`: ELAsTiCC's LSST light curves of the "
        "models elynx shares with it (none is trained on). LSST is in training, so this tests an "
        "unseen simulation, not an unseen survey; its `ref` and `t10` are trained on all real "
        "surveys."
        + (
            " Here the classifier is T8's GRU (each band given by its wavelength and width, one "
            "survey of each object at a time), on T8's export and split; no ELAsTiCC test."
            if network
            else ""
        ),
    )
    if len(res):
        keys = ["held_out", "group", "family", "models"]
        num = [c for c in res if c not in keys and c not in ("seed", "network")]
        per = res.groupby(keys, sort=False)[num].mean().reset_index()
        # a cell can pass min_test in some seeds only
        per.insert(len(keys), "seeds", res.groupby(keys, sort=False).size().to_numpy())
        summ = (per.groupby("held_out", sort=False)
                .agg(families=("family", "size"), n_test=("n_test", "sum"),
                     drop_t10=("drop_t10", "mean"), drop_t8=("drop_t8", "mean"),
                     drop_t11=("drop_t11", "mean"), interaction=("interaction", "mean"),
                     recall_t11=("recall_t11", "mean"), false_in_t11=("false_in_t11", "mean"))
                .reset_index())  # fmt: skip
        rep.section("Mean over families, per held-out survey")
        rep.table(summ.set_index("held_out"))
        rep.section("Every cell")
        rep.table(per.set_index("held_out"))
        rep.add_numbers("cells", res.to_dict("records"))
        rep.add_numbers("summary", summ.to_dict("records"))
    else:
        rep.section("Results", f"No cell had {min_test} or more test objects.")
    if skipped:
        rep.section(
            "Skipped cells",
            f"Fewer than {min_test} test objects of the family at that survey (`min_test`).",
        )
        rep.table(pd.DataFrame(skipped).set_index("held_out"))
        rep.add_numbers("skipped", skipped)
    path = rep.write()
    logger.info("%s report: %s", name, path)
    return path


NN_DEFAULTS: dict[str, Any] = {
    "held_out": ["JWST", "ROMAN"],  # the surveys with enough test objects on TRAIN_03_dev
    "families": None,  # default: T10's families (``model_transfer.families``)
    "seeds": [0, 1, 2],
    "min_test": 20,
    "models": ["gru"],
}


def run_survey_model_transfer_nn(cfg: dict, cmap: BenchClassMap | None = None) -> Path:
    """Run T11 with T8's network (issue #163) and write its report to ``<run_dir>/T11nn``.

    The same four cells as :func:`run_survey_model_transfer`, at the broad level, with the network
    of :func:`~elynx_data.benchmarks.neural.run_surveys_nn` (trained on one randomly chosen
    allowed survey of each object at a time, tested on the held-out survey's points only) on T8's
    export and split. The randomized-only networks don't depend on the held-out survey, so they
    are shared.

    Parameters
    ----------
    cfg : dict
        Run settings: ``survey_model_transfer_nn`` (held-out surveys, families, seeds,
        ``min_test``), training settings from ``surveys_nn`` (overridden by the former).
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    import json

    from ..torch_data import make_loader
    from .classify import scores
    from .neural import _device, survey_export, test_survey_classifier, train_survey_classifier
    from .sequence import _Encoder

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    nc = {**(cfg.get("surveys_nn") or {}), **NN_DEFAULTS,
          **(cfg.get("survey_model_transfer_nn") or {})}  # fmt: skip
    families = nc["families"]
    if families is None:
        families = (cfg.get("model_transfer") or {}).get("families") or {}
    min_test = int(nc["min_test"])
    dev = _device(nc)
    ex = survey_export(cfg, cmap)
    mem = nc.get("in_memory", "cuda") if dev.type == "cuda" else True
    loaders = {
        "train": make_loader(
            ex, "train", batch_size=int(nc.get("batch_size", 256)), in_memory=mem, seed=0
        ),  # fmt: skip
        "val": make_loader(ex, "val", batch_size=512, in_memory=mem),
        "test": make_loader(ex, "test", batch_size=512, in_memory=mem),
    }
    surveys = [str(s).upper() for s in loaders["train"].dataset.surveys]
    n_s = len(surveys)
    rand = np.array([s.startswith("MU") for s in surveys])
    held_out = [str(s).upper() for s in nc["held_out"] if str(s).upper() in surveys]
    models = np.array(json.loads((ex / "manifest.json").read_text())["class_map"]["labels"])
    gmap = cmap.group_of("elynx")
    names = sorted({gmap.get(m, "") for m in models} - {""})
    gidx = np.array([names.index(gmap[m]) if gmap.get(m, "") in names else -1 for m in models])
    fds = folds({m: gmap[m] for m in models if gmap.get(m)}, families, ["family"])
    enc = _Encoder(ex, dev)
    seeds = [int(s) for s in nc["seeds"]]
    rows: list[dict] = []
    skipped: list[dict] = []
    steps = Steps("T11nn", len(nc["models"]) * len(seeds) * max(len(held_out), 1))
    for kind in nc["models"]:
        for seed in seeds:

            def train(allowed: np.ndarray, tab: np.ndarray, seed: int = seed, kind: str = kind):
                return train_survey_classifier(ex, allowed, tab, len(names), kind, seed, nc, dev,
                                               enc, loaders)  # fmt: skip

            def test(net: Any, x: int, tab: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
                yt, yp = test_survey_classifier(net, loaders["test"], x, n_s, tab, nc, dev, enc)
                return np.asarray(yt), np.asarray(yp)

            c_fits: dict[str, Any] = {}  # randomized-only networks, shared across surveys
            for held in held_out:
                steps(f"{kind} seed {seed}: held-out survey {held}")
                x = surveys.index(held)
                b = ~rand & (np.arange(n_s) != x)
                ref = None
                for fd in fds:
                    fam = np.isin(models, fd["held"])
                    g = names.index(fd["group"])
                    tab_fam = np.where(fam, gidx, -1)
                    tab_without = np.where(fam, -1, gidx)
                    ref = ref if ref is not None else train(b, gidx)
                    yt, yp = test(ref, x, tab_fam)
                    if len(yt) < min_test:
                        if seed == seeds[0]:
                            skipped.append({"held_out": held, "group": fd["group"],
                                            "family": fd["name"], "n_test": len(yt)})  # fmt: skip
                        continue
                    fkey = f"{fd['name']}/{fd['group']}"
                    if "all" not in c_fits:
                        c_fits["all"] = train(rand, gidx)
                    if fkey not in c_fits:
                        c_fits[fkey] = train(rand, tab_without)
                    cells = {"ref": ref, "t10": train(b, tab_without), "t8": c_fits["all"],
                             "t11": c_fits[fkey]}  # fmt: skip
                    recall = {}
                    r: dict[str, float] = {}
                    tab_not_g = np.where(gidx != g, gidx, -1)
                    for k, net in cells.items():
                        _, p = test(net, x, tab_fam)
                        recall[k] = float((p == g).mean())
                        _, p = test(net, x, tab_not_g)
                        if len(p):
                            r[f"false_in_{k}"] = float((p == g).mean())
                        if k in ("ref", "t11"):
                            yo, po = test(net, x, tab_without)
                            if len(yo):
                                nm = np.array(names)
                                r[f"others_bacc_{k}"] = scores(nm[yo], nm[po])["balanced_accuracy"]
                    rows.append({
                        "seed": seed, "network": kind, "held_out": held, "group": fd["group"],
                        "family": fd["name"], "models": "+".join(fd["held"]), "n_test": len(yt),
                        **{f"recall_{k}": v for k, v in recall.items()}, **effects(recall), **r,
                    })  # fmt: skip
                logger.info("T11nn %s seed %d %s done", kind, seed, held)
    return write_report(cfg, rows, skipped, min_test, network=True)
