"""Pick each side's objects (a fixed random subsample per class) and compute their features."""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from ..catalog import Catalog
from .classes import BenchClassMap
from .features import features
from .progress import Steps

logger = logging.getLogger(__name__)

#: true values (targets for T5); each side has some of them
TRUTH = [
    "SIM_REDSHIFT_CMB", "SIM_PEAKMJD", "SIM_PEAKMAG_r",
    "SIM_x1", "SIM_c", "SIM_SALT2x1", "SIM_SALT2c",
]  # fmt: skip
#: HEAD columns copied to the feature files (both datasets have them)
HEAD_COLS = [
    "HOSTGAL_MAG_r", "HOSTGAL_MAG_i", "HOSTGAL_SNSEP", "HOSTGAL_DDLR", "HOSTGAL_LOGMASS",
    "HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR",
]  # fmt: skip
#: feature columns a cached file must have; older files without them are recomputed
REQUIRED = ["samenight", "gap_night", "t_first", "SIM_PEAKMJD", *HEAD_COLS]


def subsample(cat: Catalog, per_class: int, seed: int) -> pd.DataFrame:
    """Up to ``per_class`` objects of each MODEL, chosen at random (reproducible).

    Parameters
    ----------
    cat : Catalog
    per_class : int
    seed : int

    Returns
    -------
    DataFrame
        The chosen rows of ``cat.table``, sorted by MODEL and SNID.
    """
    rng = np.random.default_rng(seed)
    parts = []
    for model in sorted(cat.table["MODEL"].unique()):
        t = cat.table[cat.table["MODEL"] == model].sort_values("SNID")
        if len(t) > per_class:
            t = t.iloc[np.sort(rng.choice(len(t), per_class, replace=False))]
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def _chunk_features(args: tuple[str, str, list[str], str, float | None]) -> pd.DataFrame:
    path, model, snids, survey, max_days = args
    phot = pd.read_parquet(path)
    phot = phot[phot["SNID"].astype(str).isin(set(snids))]
    f = features(phot, survey=survey, max_days=max_days)
    f.index = f.index.astype(str)
    return f.reset_index().assign(MODEL=model)


def side_features(
    dataset: str | Path,
    side: str,
    cfg: dict,
    cmap: BenchClassMap,
    models: list[str] | None = None,
    max_days: float | None = None,
) -> pd.DataFrame:
    """Features of one side's subsample.

    Parameters
    ----------
    dataset : str or Path
        Dataset folder.
    side : {"elynx", "elasticc"}
    cfg : dict
        Run settings (:func:`elynx_data.benchmarks.config.load_config`).
    cmap : BenchClassMap
    models : list of str, optional
        Only these models.
    max_days : float, optional
        Use only points up to this many days after the first detection.

    Returns
    -------
    DataFrame
        One row per object: DATASET, MODEL, SNID, GROUP, SHARED (the shared elynx class, or empty),
        the truth columns and the features.
    """
    survey = cfg["survey"]
    cat = Catalog.open(
        dataset, columns=TRUTH + HEAD_COLS + ["NOBS", f"NDET_{survey.upper()}"], models=models
    )
    if side == "elynx":  # ELAsTiCC objects are all LSST-detected; keep the same for elynx
        cat = cat.filter(surveys=[survey])
    sub = subsample(cat, int(cfg["subsample"]["per_class"]), int(cfg["subsample"]["seed"]))
    jobs = []
    for model, t in sub.groupby("MODEL"):
        folder = Path(cat.paths[t["DATASET"].iloc[0]]) / f"{t['DATASET'].iloc[0]}_{model}"
        snids = t["SNID"].tolist()
        for f in sorted((folder / "parquet").glob("*_PHOT.parquet")):
            jobs.append((str(f), str(model), snids, survey, max_days))
    with ProcessPoolExecutor(max_workers=int(cfg.get("workers", 8))) as ex:
        parts = [p for p in ex.map(_chunk_features, jobs, chunksize=1) if len(p)]
    feats = (
        pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=["MODEL", "SNID"])
    )
    out = sub[["DATASET", "MODEL", "SNID"] + [c for c in TRUTH + HEAD_COLS if c in sub]].copy()
    group = cmap.group_of(side)
    out["GROUP"] = out["MODEL"].map(group).fillna("")
    if side == "elasticc":
        out["SHARED"] = out["MODEL"].map(cmap.elasticc_to_elynx()).fillna("")
    else:
        out["SHARED"] = np.where(out["MODEL"].isin(list(cmap.shared)), out["MODEL"], "")
    out = out.merge(feats, on=["MODEL", "SNID"], how="left", validate="one_to_one")
    missing = out["ndet"].isna().sum() if "ndet" in out else len(out)
    if missing:
        logger.warning("%s: %d objects have no %s points", side, missing, survey)
    return out


def run_features(cfg: dict, cmap: BenchClassMap | None = None, force: bool = False) -> dict:
    """Compute and cache the features of the training set and of ELAsTiCC.

    Parameters
    ----------
    cfg : dict
        Run settings.
    cmap : BenchClassMap, optional
        Default: the one named in ``cfg`` (or shipped).
    force : bool, default False
        Recompute even if the cached files exist.

    Returns
    -------
    dict
        ``{"elynx": path, "elasticc": path}`` of the feature files (all points), and
        ``{"elynx_30d": path, ...}`` for each cut in ``cfg["windows"]`` (days after the first
        detection).
    """
    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    run = Path(cfg["run_dir"])
    run.mkdir(parents=True, exist_ok=True)
    paths = {}
    cuts = [None] + [float(w) for w in cfg.get("windows") or [] if w is not None]
    jobs = [
        (side, ds, cut)
        for cut in cuts
        for side, ds in (("elynx", cfg["train"]), ("elasticc", cfg["tests"]["elasticc"]))
    ]
    steps = Steps("features", len(jobs))
    for side, ds, cut in jobs:
        steps(f"{side}{'' if cut is None else f' first {cut:g} d'}")
        key = side if cut is None else f"{side}_{cut:g}d"
        path = run / f"features_{key}.parquet"
        stale = path.exists() and not set(REQUIRED) <= set(pq.read_schema(path).names)
        if force or stale or not path.exists():
            df = side_features(ds, side, cfg, cmap, max_days=cut)
            tmp = path.with_suffix(".tmp.parquet")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)
            logger.info("%s: %d objects -> %s", key, len(df), path)
        paths[key] = str(path)
    return paths
