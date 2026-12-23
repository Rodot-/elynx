"""T3 (issue #82): classify from light-curve features; train on elynx, test on ELAsTiCC.

Labels: ``fine`` (the shared classes; ELAsTiCC's two SLSN-I classes are one) and ``broad``
(the groups that have ELAsTiCC members; elynx trains on all members of each group). Each side is
split by class into a training and a held-out test part (``classify.test_fraction``). For every
label, feature set and model:

- **transfer**: trained on elynx, tested on ELAsTiCC's held-out part;
- **elynx**: trained and tested on elynx (how well the classes separate in elynx);
- **upper**: trained and tested on ELAsTiCC (the best a model of this kind can do there);
- **guess**: a class-frequency guess, tested on ELAsTiCC.

``gap_closed`` = (transfer - guess) / (upper - guess) on balanced accuracy: 1 means elynx training
is as good as training on ELAsTiCC itself, 0 means no better than guessing.
"""

from __future__ import annotations

import functools
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .compare import derive
from .features import BANDS
from .progress import Steps
from .report import Report
from .stored import Predictions, confusion_rows, roc_rows

logger = logging.getLogger(__name__)

#: light-curve features used by the classifiers. Point counts (npts_*) are left out: they depend on
#: how long each simulation keeps observing an object, not on the object.
LC_FEATURES = [
    *(f"{k}_{b}" for b in BANDS for k in ("ndet", "peak", "tpeak", "rise", "decline", "snr")),
    "ndet", "duration", "samenight", "gap_night", "tpeak", "g_r", "r_i", "i_z",
]  # fmt: skip
#: added in the host variant
HOST_FEATURES = ["HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR", "HOSTGAL_MAG_r", "HOSTGAL_MAG_i",
                 "HOSTGAL_SNSEP"]  # fmt: skip


def labels(df: pd.DataFrame, side: str, level: str, cmap: BenchClassMap) -> pd.Series:
    """The label of each row ("" = not used).

    Parameters
    ----------
    df : DataFrame
        A feature file.
    side : {"elynx", "elasticc"}
    level : {"fine", "broad"}
    cmap : BenchClassMap

    Returns
    -------
    Series
    """
    if level == "fine":
        if side == "elasticc":
            return df["MODEL"].map(cmap.elasticc_to_elynx()).fillna("")
        return df["SHARED"].fillna("")
    groups = {g for g, m in cmap.groups.items() if m["elasticc"]}
    return df["GROUP"].where(df["GROUP"].isin(groups), "").fillna("")


@functools.lru_cache(maxsize=4)
def _stored_parts(name: str) -> pd.DataFrame:
    from elynx_data.named_splits import load_split

    fam, _ = load_split(name)
    return fam.split.table[["DATASET", "SNID", "split"]].astype(str)


def elynx_parts(
    frame: pd.DataFrame, y: pd.Series, frac: float, seed: int, cfg: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Training and held-out masks for the elynx side.

    With ``split: <name>`` in the run file (a stored split, #187, e.g. ``ELYNX_FULL_01_TEST``),
    training is that split's train part and the held-out objects its test part, the same for
    every seed (its validation part is left out). Otherwise ``frac`` of each class is held out
    at random (:func:`split`).

    Parameters
    ----------
    frame : DataFrame
        The elynx rows, with DATASET and SNID.
    y : Series
        Their labels.
    frac : float
    seed : int
    cfg : dict
        The run settings.

    Returns
    -------
    (ndarray of bool, ndarray of bool)
        Training mask, held-out mask.
    """
    name = cfg.get("split")
    if not name:
        test = split(y.reset_index(drop=True), frac, seed)
        return ~test, test
    keys = frame[["DATASET", "SNID"]].astype(str).reset_index(drop=True)
    part = keys.merge(_stored_parts(str(name)), on=["DATASET", "SNID"], how="left")["split"]
    if part.isna().all():
        raise ValueError(f"no object of the training set is in the split {name!r}")
    where = part.fillna("").to_numpy(str)
    return where == "train", where == "test"


def split(y: pd.Series, frac: float, seed: int) -> np.ndarray:
    """Held-out mask: ``frac`` of each class, at random.

    Parameters
    ----------
    y : Series
        Labels.
    frac : float
    seed : int

    Returns
    -------
    ndarray of bool
    """
    rng = np.random.default_rng(seed)
    test = np.zeros(len(y), bool)
    for c in np.unique(y):
        idx = np.nonzero(y.to_numpy() == c)[0]
        k = int(round(frac * len(idx)))
        test[rng.choice(idx, k, replace=False)] = True
    return test


def make_model(kind: str, seed: int, jobs: int) -> Any:
    """A classifier.

    Parameters
    ----------
    kind : {"rf", "lgbm", "guess"}
        Random forest (500 trees, balanced class weights), gradient-boosted trees (LightGBM, 500
        rounds, depth 6; scikit-learn's HistGradientBoosting if LightGBM is missing) or a
        class-frequency guess.
    seed : int
    jobs : int

    Returns
    -------
    estimator
    """
    if kind == "rf":
        from sklearn.ensemble import RandomForestClassifier

        return RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", n_jobs=jobs, random_state=seed
        )
    if kind == "lgbm":
        try:
            from lightgbm import LGBMClassifier

            return LGBMClassifier(
                n_estimators=500, max_depth=6, num_leaves=63, learning_rate=0.05,
                class_weight="balanced", subsample=0.8, subsample_freq=1, colsample_bytree=0.8,
                n_jobs=jobs, random_state=seed, verbose=-1, deterministic=True,
                force_col_wise=True,
            )  # fmt: skip
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingClassifier

            return HistGradientBoostingClassifier(
                max_iter=500, max_depth=6, class_weight="balanced", random_state=seed
            )
    if kind == "guess":
        from sklearn.dummy import DummyClassifier

        return DummyClassifier(strategy="stratified", random_state=seed)
    raise ValueError(f"unknown model {kind!r}")


def scores(y: np.ndarray, p: np.ndarray, weights: dict[str, float] | None = None) -> dict:
    """Balanced accuracy, macro F1, accuracy, and (with ``weights``) rate-weighted accuracy.

    Parameters
    ----------
    y, p : ndarray
        True and predicted labels.
    weights : dict, optional
        Class -> rate. Each test object is weighted by its class's rate / its class's count, as if
        the test set had the classes in their real proportions.

    Returns
    -------
    dict
    """
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score

    out = {
        "balanced_accuracy": float(balanced_accuracy_score(y, p)),
        "macro_f1": float(f1_score(y, p, average="macro", labels=np.unique(y), zero_division=0)),
        "accuracy": float(accuracy_score(y, p)),
    }
    if weights:
        cls, n = np.unique(y, return_counts=True)
        per = {c: weights.get(c, 0.0) / k for c, k in zip(cls, n, strict=True)}
        w = np.array([per[c] for c in y])
        out["rate_weighted_accuracy"] = float(accuracy_score(y, p, sample_weight=w))
    return out


def class_rates(dataset: str | Path, cmap: BenchClassMap) -> dict[str, dict[str, float]]:
    """Relative class rates from the dataset's requested class sizes (``n_req``).

    TRAIN_03-style datasets set class sizes in proportion to their rates, with a floor (100), so
    the rarest classes get more weight than their rate.

    Parameters
    ----------
    dataset : str or Path
    cmap : BenchClassMap

    Returns
    -------
    dict
        ``{"fine": {class: rate}, "broad": {group: rate}}`` (empty if the summary is missing).
    """
    path = Path(dataset) / "A_MODEL_SUMMARY.json"
    if not path.exists():
        return {"fine": {}, "broad": {}}
    n = {r["model"]: float(r.get("n_req") or 0) for r in json.loads(path.read_text())}
    fine = {c: n.get(c, 0.0) for c in cmap.shared}
    broad = {g: sum(n.get(c, 0.0) for c in m["elynx"]) for g, m in cmap.groups.items()}
    return {"fine": fine, "broad": broad}


def _matrix_figure(y, p, classes, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import confusion_matrix

    m = confusion_matrix(y, p, labels=classes, normalize="true")
    n = len(classes)
    fig, ax = plt.subplots(figsize=(0.42 * n + 2.5, 0.42 * n + 2))
    ax.imshow(m, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(n), classes, rotation=90, fontsize=8)
    ax.set_yticks(range(n), classes, fontsize=8)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    for i in range(n):
        for j in range(n):
            if m[i, j] >= 0.05:
                ax.text(j, i, f"{m[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if m[i, j] > 0.5 else "black")  # fmt: skip
    ax.set_title(title, fontsize=10)
    fig.tight_layout()
    return fig


def model_path(folder: Path, window: str, level: str, features: str, kind: str) -> Path:
    """File of one saved T3 model (see :func:`save_model`)."""
    return Path(folder) / f"{window}_{level}_{features}_{kind}.joblib"


def save_model(
    folder: Path, model: Any, window: str, level: str, features: str, kind: str,
    columns: list[str], seed: int,
) -> Path:  # fmt: skip
    """Save a classifier trained on elynx, with what is needed to use it again (T9).

    Parameters
    ----------
    folder : Path
        ``<run_dir>/T3/models``.
    model : estimator
        Fitted on elynx's training objects.
    window, level, features, kind : str
        Light-curve window (``all``, ``30d``, ...), class level, feature set and model kind.
    columns : list of str
        Feature columns, in the order the model expects.
    seed : int

    Returns
    -------
    Path
        The file written (joblib, compressed).
    """
    import joblib

    path = model_path(folder, window, level, features, kind)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "columns": list(columns), "window": window, "level": level,
                 "features": features, "kind": kind, "seed": seed}, path, compress=3)  # fmt: skip
    return path


def run_classify(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T3 and write its report to ``<run_dir>/T3``.

    Parameters
    ----------
    cfg : dict
        Run settings (``classify`` section).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    import matplotlib.pyplot as plt
    from sklearn.metrics import precision_recall_fscore_support

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    cc = cfg.get("classify") or {}
    models = list(cc.get("models", ["rf", "lgbm"]))
    seeds = [int(s) for s in cc.get("seeds", [0, 1, 2])]
    frac = float(cc.get("test_fraction", 0.2))
    jobs = int(cc.get("jobs", 16))
    variants = {"lc": LC_FEATURES}
    if cc.get("host_features", True):
        variants["lc+host"] = LC_FEATURES + HOST_FEATURES
    windows: dict[str, tuple[str, str]] = {"all": ("elynx", "elasticc")}
    for k in paths:
        if k.startswith("elynx_") and f"elasticc_{k[6:]}" in paths:
            windows[k[6:]] = (k, f"elasticc_{k[6:]}")
    rates = class_rates(cfg["train"], cmap) if "train" in cfg else {"fine": {}, "broad": {}}
    save_dir = Path(cfg["run_dir"]) / "T3" / "models" if cc.get("save_models", True) else None
    rows, per_class, confusion, roc = [], [], [], []
    rep = Report(Path(cfg["run_dir"]) / "T3", "T3: classification from features", cfg)
    preds = Predictions(rep.folder)
    figs = []
    steps = Steps("T3", len(windows) * 2 * len(variants) * len(seeds))
    for wname, (ka, kb) in windows.items():
        a = derive(pd.read_parquet(paths[ka]))
        b = derive(pd.read_parquet(paths[kb]))
        for level in ("fine", "broad"):
            ya, yb = labels(a, "elynx", level, cmap), labels(b, "elasticc", level, cmap)
            ua, ub = ya != "", yb != ""
            xa_all, xb_all = a[ua.to_numpy()], b[ub.to_numpy()]
            ya, yb = ya[ua].reset_index(drop=True), yb[ub].reset_index(drop=True)
            w = rates[level]
            for vname, cols in variants.items():
                cols = [c for c in cols if c in xa_all and c in xb_all]
                xa = xa_all[cols].to_numpy(float)
                xb = xb_all[cols].to_numpy(float)
                for seed in seeds:
                    steps(f"{wname} {level} {vname} seed {seed}")
                    ra, ta = elynx_parts(xa_all, ya, frac, seed, cfg)
                    tb = split(yb, frac, seed)
                    for kind in models + ["guess"]:
                        runs = {}
                        m = make_model(kind, seed, jobs).fit(xa[ra], ya[ra])
                        if save_dir is not None and seed == seeds[0] and kind != "guess":
                            save_model(save_dir, m, wname, level, vname, kind, cols, seed)
                        runs["transfer"] = (yb[tb].to_numpy(), m.predict(xb[tb]))
                        if kind != "guess":
                            runs["elynx"] = (ya[ta].to_numpy(), m.predict(xa[ta]))
                        mu = make_model(kind, seed, jobs).fit(xb[~tb], yb[~tb])
                        runs["upper" if kind != "guess" else "guess"] = (
                            yb[tb].to_numpy(), mu.predict(xb[tb]),
                        )  # fmt: skip
                        fitted = {"transfer": (m, xb[tb], xb_all.iloc[tb]),
                                  "elynx": (m, xa[ta], xa_all.iloc[ta]),
                                  "upper": (mu, xb[tb], xb_all.iloc[tb])}  # fmt: skip
                        if kind == "guess":
                            runs.pop("transfer")
                        for rname, (yt, yp) in runs.items():
                            rows.append({"window": wname, "level": level, "features": vname,
                                         "model": kind, "run": rname, "seed": seed,
                                         **scores(yt, yp, w)})  # fmt: skip
                            if seed == seeds[0] and kind != "guess":
                                lab = {"window": wname, "level": level, "features": vname,
                                       "model": kind, "run": rname}  # fmt: skip
                                confusion += confusion_rows(yt, yp, lab)
                                if wname == "all":
                                    fm, fx, fids = fitted[rname]
                                    proba = fm.predict_proba(fx)
                                    preds.add(lab, fids, yt, yp, proba.max(axis=1))
                                    if rname != "elynx":
                                        for j, c in enumerate(fm.classes_):
                                            roc += roc_rows(
                                                yt == c, proba[:, j], {**lab, "class": str(c)}, 50
                                            )
                            if seed == seeds[0] and kind != "guess" and rname != "elynx":
                                cl = sorted(np.unique(yt))
                                pr, rc, f1, n = precision_recall_fscore_support(
                                    yt, yp, labels=cl, zero_division=0
                                )
                                per_class += [
                                    {"window": wname, "level": level, "features": vname,
                                     "model": kind, "run": rname, "class": c,
                                     "precision": float(pr[i]), "recall": float(rc[i]),
                                     "f1": float(f1[i]), "n": int(n[i])}
                                    for i, c in enumerate(cl)
                                ]  # fmt: skip
                                if vname == "lc" and wname == "all" and kind == models[0]:
                                    figs.append((
                                        _matrix_figure(yt, yp, cl, f"{kind}, {level}: {rname}"),
                                        f"cm_{level}_{rname}_{kind}",
                                        f"Confusion matrix ({level}, {rname}, {kind}; "
                                        "rows sum to 1)",
                                    ))  # fmt: skip
                logger.info("T3: %s %s %s done", wname, level, vname)
    res = pd.DataFrame(rows)
    keys = ["window", "level", "features", "model", "run"]
    summary = res.groupby(keys).agg(["mean", "std"]).drop(columns="seed")
    summary.columns = ["_".join(map(str, c)) for c in summary.columns]
    summary = summary.reset_index()
    # gap closed, per window/level/features/model, on balanced accuracy
    gaps = []
    for (wn, lv, fs), g in summary.groupby(["window", "level", "features"]):
        guess = g[(g["model"] == "guess")]["balanced_accuracy_mean"]
        for kind in models:
            gk = g[g["model"] == kind].set_index("run")["balanced_accuracy_mean"]
            if {"transfer", "upper"} <= set(gk.index) and len(guess):
                c = float(guess.iloc[0])
                den = gk["upper"] - c
                closed = (gk["transfer"] - c) / den if den > 0 else np.nan
                gaps.append({"window": wn, "level": lv, "features": fs, "model": kind,
                             "transfer": gk["transfer"], "upper": gk["upper"],
                             "elynx": gk.get("elynx", np.nan), "guess": c,
                             "gap_closed": closed})  # fmt: skip
    gap = pd.DataFrame(gaps)
    rep.section(
        "How to read this",
        "Balanced accuracy is the mean recall over classes (1/number of classes for a guess). "
        "`transfer`: trained on elynx, tested on ELAsTiCC's held-out objects; `upper`: trained "
        "and tested on ELAsTiCC; `elynx`: trained and tested on elynx; `guess`: a class-frequency "
        "guess. `gap_closed` = (transfer - guess) / (upper - guess): 1 = as good as training on "
        "ELAsTiCC, 0 = no better than guessing. Means over seeds; the full table has the spreads.",
    )
    if not gap.empty:
        rep.section("Balanced accuracy and gap closed")
        rep.table(gap.set_index("window"))
    rep.section("All runs (mean over seeds)")
    show = [c for c in summary.columns if c.endswith("_mean")]
    rep.table(summary.set_index("window")[["level", "features", "model", "run", *show]])
    pc = pd.DataFrame(per_class)
    if not pc.empty:
        rep.section(
            "Per class (first seed, all points, light-curve features)",
            "Recall on ELAsTiCC's held-out objects when trained on elynx (`transfer`) and on "
            "ELAsTiCC (`upper`).",
        )
        sel = pc[(pc["window"] == "all") & (pc["features"] == "lc")]
        for (lv, kind), g in sel.groupby(["level", "model"]):
            t = g.pivot_table(index="class", columns="run", values="recall")
            rep.section(f"{lv}, {kind}: recall")
            rep.table(t.sort_values(t.columns[-1]) if len(t.columns) else t)
    for fig, name, cap in figs:
        rep.figure(fig, name, cap)
        plt.close(fig)
    rep.add_numbers("runs", res.to_dict(orient="records"))
    rep.add_numbers("gap_closed", gap.to_dict(orient="records"))
    rep.add_numbers("per_class", pc.to_dict(orient="records"))
    rep.add_numbers("class_rates", rates)
    rep.add_numbers("confusion", confusion)
    rep.add_numbers("roc", roc)
    preds.write()
    path = rep.write()
    logger.info("T3 report: %s", path)
    return path
