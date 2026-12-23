"""T2 (issue #81): a classifier that tries to tell elynx from ELAsTiCC objects of one class.

"Adversarial validation": for each shared class, and for all shared classes together, a random
forest is trained to say which simulation an object comes from, using the same features as T3.
Equal numbers come from each side; scores are from 5-fold cross-validation.

- **AUC** (area under the ROC curve): 0.5 means the two simulations can't be told apart from these
  features; 1.0 means they always can.
- **Top features**: by permutation importance on the held-out folds (how much the AUC drops when
  one feature's values are shuffled), so they show *what* differs.
- **Without the top feature**: the AUC again after removing the most important feature, to see how
  much difference remains elsewhere.
- **Shape only**: the AUC from the light-curve shape alone (peak flux, rise, decline, colours),
  without cadence, detection counts or host columns: do the transients themselves differ?

It is a diagnostic for explaining T3 and for checking ELYNX_FULL_01 options (does turning on
detection efficiency or host noise make elynx harder to tell from ELAsTiCC?), not a score to
maximize.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import HOST_FEATURES, LC_FEATURES, labels
from .compare import derive
from .features import BANDS
from .report import Report

logger = logging.getLogger(__name__)

#: features that describe the transient's light curve, not how often it was observed or its host:
#: peak flux, rise and decline per band, and colours near peak
SHAPE_FEATURES = [
    *(f"{k}_{b}" for b in BANDS for k in ("peak", "rise", "decline")), "g_r", "r_i", "i_z",
]  # fmt: skip


def domain_auc(
    xa: np.ndarray,
    xb: np.ndarray,
    names: list[str],
    trees: int = 500,
    folds: int = 5,
    seed: int = 0,
    jobs: int = 16,
    importance: bool = True,
) -> dict:
    """Cross-validated AUC of a random forest telling sample ``a`` from sample ``b``.

    Parameters
    ----------
    xa, xb : ndarray
        Features of each side (rows = objects); NaN allowed.
    names : list of str
        Feature names (columns).
    trees, folds, seed, jobs : int
        Forest size, number of folds, random seed, cores.
    importance : bool
        Also compute permutation importances on the held-out folds.

    Returns
    -------
    dict
        ``auc`` (mean over folds), ``auc_std``, ``n`` (objects per side) and, with
        ``importance``, ``importance`` (feature -> mean drop in AUC).
    """
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.inspection import permutation_importance
    from sklearn.metrics import roc_auc_score
    from sklearn.model_selection import StratifiedKFold

    x = np.vstack([xa, xb])
    y = np.r_[np.zeros(len(xa), int), np.ones(len(xb), int)]
    aucs, imps = [], []
    for tr, te in StratifiedKFold(folds, shuffle=True, random_state=seed).split(x, y):
        m = RandomForestClassifier(
            n_estimators=trees, min_samples_leaf=2, n_jobs=jobs, random_state=seed
        ).fit(x[tr], y[tr])
        aucs.append(roc_auc_score(y[te], m.predict_proba(x[te])[:, 1]))
        if importance:
            r = permutation_importance(
                m, x[te], y[te], scoring="roc_auc", n_repeats=3, random_state=seed, n_jobs=1
            )
            imps.append(r.importances_mean)
    out: dict[str, Any] = {
        "auc": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
        "n": len(xa),
    }
    if importance:
        out["importance"] = dict(zip(names, np.mean(imps, axis=0).tolist(), strict=True))
    return out


def run_domain(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T2 and write its report to ``<run_dir>/T2``.

    Parameters
    ----------
    cfg : dict
        Run settings (``domain`` section).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    dc = cfg.get("domain") or {}
    trees, folds = int(dc.get("trees", 500)), int(dc.get("folds", 5))
    top, cap = int(dc.get("top", 5)), int(dc.get("max_per_side", 2000))
    jobs = int(dc.get("jobs", 16))
    feats = LC_FEATURES + (HOST_FEATURES if dc.get("host_features", True) else [])
    a = derive(pd.read_parquet(paths["elynx"]))
    b = derive(pd.read_parquet(paths["elasticc"]))
    feats = [f for f in feats if f in a and f in b]
    ya = labels(a, "elynx", "fine", cmap).to_numpy()
    yb = labels(b, "elasticc", "fine", cmap).to_numpy()
    rng = np.random.default_rng(0)

    def pick(x: pd.DataFrame, mask: np.ndarray, n: int) -> np.ndarray:
        idx = np.nonzero(mask)[0]
        return x.iloc[rng.choice(idx, n, replace=False)][feats].to_numpy(float)

    rows = []
    groups = [(c, ya == c, yb == c) for c in sorted(set(ya) & set(yb)) if c]
    groups.append(("all classes", ya != "", yb != ""))
    for name, ma, mb in groups:
        n = min(int(ma.sum()), int(mb.sum()), cap if name != "all classes" else 5 * cap)
        if n < 4 * folds:
            continue
        xa, xb = pick(a, ma, n), pick(b, mb, n)
        r = domain_auc(xa, xb, feats, trees, folds, jobs=jobs)
        ranked = sorted(r["importance"].items(), key=lambda kv: -kv[1])
        first = ranked[0][0]
        keep = [i for i, f in enumerate(feats) if f != first]
        r2 = domain_auc(xa[:, keep], xb[:, keep], [feats[i] for i in keep], trees, folds,
                        jobs=jobs, importance=False)  # fmt: skip
        shape = [i for i, f in enumerate(feats) if f in SHAPE_FEATURES]
        r3 = domain_auc(xa[:, shape], xb[:, shape], [feats[i] for i in shape], trees, folds,
                        jobs=jobs, importance=False)  # fmt: skip
        rows.append({
            "class": name, "n_per_side": n, "auc": r["auc"], "auc_std": r["auc_std"],
            "auc_without_top": r2["auc"], "auc_shape_only": r3["auc"], "top_feature": first,
            "top_features": [f for f, _ in ranked[:top]],
            "importance": {f: v for f, v in ranked[:top]},
        })  # fmt: skip
        logger.info("T2 %s: AUC %.3f (without %s: %.3f; shape only: %.3f)", name, r["auc"],
                    first, r2["auc"], r3["auc"])  # fmt: skip
    res = pd.DataFrame(rows)
    rep = Report(Path(cfg["run_dir"]) / "T2", "T2: telling elynx from ELAsTiCC", cfg)
    rep.section(
        "How to read this",
        "A random forest tries to tell which simulation each object comes from, using the T3 "
        f"features ({len(feats)}), with equal numbers per side and {folds}-fold cross-validation. "
        "AUC 0.5: indistinguishable; 1.0: always told apart. Top features are ranked by how much "
        "the AUC drops when each is shuffled. `auc_without_top` is the AUC after removing the top "
        "feature: if it stays high, the difference is spread over many features. "
        "`auc_shape_only` uses only the light-curve shape (peak flux, rise and decline per band, "
        "colours), without cadence, detection counts or host columns: it asks whether the "
        "transients themselves differ, rather than how they were observed.",
    )
    if not res.empty:
        t = res.assign(top_features=res["top_features"].map(", ".join))
        rep.section("AUC per class")
        cols = ["n_per_side", "auc", "auc_std", "auc_without_top", "auc_shape_only",
                "top_features"]  # fmt: skip
        rep.table(t.set_index("class")[cols].sort_values("auc_shape_only"))
        counts = pd.Series([f for fs in res["top_features"] for f in fs]).value_counts()
        rep.section(
            "Features most often in a class's top list",
            "How many classes list each feature among their top features.",
        )
        rep.table(counts.rename("classes").to_frame())
    rep.add_numbers("by_class", rows)
    path = rep.write()
    logger.info("T2 report: %s", path)
    return path
