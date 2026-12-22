"""T8 (issue #87): survey transfer inside elynx, the same objects seen by different surveys.

A classifier is trained on some surveys and tested on a real survey it never saw. Features have
to work for any set of filters, so they are tied to wavelength, not to band names:

- for each object and survey, the per-band features of T3 (``peak``, ``rise``, ``decline``,
  ``snr``, ``tpeak``) are placed at each band's pivot wavelength (from the survey cards) and
  interpolated onto a fixed observer-frame grid, evenly spaced in log wavelength. Grid points
  outside the survey's bands are left empty (a single band fills only its nearest grid point);
- plus ``ndet``, ``duration``, ``samenight`` and ``gap_night``.

Training sets, for each held-out real survey X: ``a`` (LSST only), ``b`` (the real surveys
except X), ``c`` (the randomized surveys only), ``d`` (b + c), and ``self`` (X itself; the best
case). Objects are split once per seed into training and test objects (stratified by class), so
an object is never in both; the test rows are X's observations of the test objects. Each training
row is weighted by 1 / (its object's number of rows), so every object counts once.
"""

from __future__ import annotations

import logging
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import scores, split
from .features import object_features
from .progress import Steps
from .report import Report
from .stored import Predictions, confusion_rows

logger = logging.getLogger(__name__)

BAND_STATS = ("peak", "rise", "decline", "snr", "tpeak")
OVERALL = ("ndet", "duration", "samenight", "gap_night")


def wavelength_grid(lo: float = 3500.0, hi: float = 25000.0, n: int = 8) -> np.ndarray:
    """The observer-frame grid, log10 of wavelength in Angstrom.

    Parameters
    ----------
    lo, hi : float
        Ends of the grid [Angstrom].
    n : int
        Number of points.

    Returns
    -------
    ndarray
    """
    return np.linspace(np.log10(lo), np.log10(hi), n)


def on_grid(feat: dict[str, float], pivots: dict[str, float], grid: np.ndarray) -> dict:
    """Per-band features moved onto the wavelength grid.

    Parameters
    ----------
    feat : dict
        Output of :func:`~elynx_data.benchmarks.features.object_features` for the survey's bands.
    pivots : dict
        Band -> log10 pivot wavelength [Angstrom].
    grid : ndarray
        log10 wavelengths.

    Returns
    -------
    dict
        ``<stat>_w<k>`` for each statistic and grid point, and the overall features.
    """
    out = {k: feat.get(k, np.nan) for k in OVERALL}
    half = (grid[1] - grid[0]) / 2 if len(grid) > 1 else np.inf
    for stat in BAND_STATS:
        pts = sorted(
            (pivots[b], feat.get(f"{stat}_{b}", np.nan))
            for b in pivots
            if np.isfinite(feat.get(f"{stat}_{b}", np.nan))
        )
        vals = np.full(len(grid), np.nan)
        if len(pts) == 1:
            k = int(np.argmin(np.abs(grid - pts[0][0])))
            if abs(grid[k] - pts[0][0]) <= half:
                vals[k] = pts[0][1]
        elif len(pts) > 1:
            x, y = np.array(pts).T
            inside = (grid >= x[0]) & (grid <= x[-1])
            vals[inside] = np.interp(grid[inside], x, y)
        out.update({f"{stat}_w{k}": float(v) for k, v in enumerate(vals)})
    return out


def _chunk(args: tuple) -> pd.DataFrame:
    path, model, snids, pivots, grid = args
    phot = pd.read_parquet(
        path, columns=["SNID", "SURVEY", "MJD", "BAND", "FLUXCAL", "FLUXCALERR", "PHOTFLAG"]
    )
    phot = phot[phot["SNID"].astype(str).isin(snids)]
    rows = []
    for (snid, survey), g in phot.groupby(["SNID", "SURVEY"], sort=False):
        piv = pivots.get(str(survey))
        if not piv:
            continue
        f = object_features(
            g["MJD"].to_numpy(float), g["BAND"].astype(str).to_numpy(),
            g["FLUXCAL"].to_numpy(float), g["FLUXCALERR"].to_numpy(float),
            g["PHOTFLAG"].to_numpy(), bands=tuple(piv),
        )  # fmt: skip
        if not f["ndet"]:
            continue
        rows.append({"MODEL": model, "SNID": str(snid), "SURVEY": str(survey),
                     **on_grid(f, piv, grid)})  # fmt: skip
    return pd.DataFrame(rows)


def survey_pivots(dataset: str | Path, surveys: list[str]) -> dict[str, dict[str, float]]:
    """log10 pivot wavelength of every band of every survey, from the survey cards.

    Parameters
    ----------
    dataset : str or Path
        Dataset folder; cards in ``A_CARDS`` (randomized surveys) are used before the built-in
        ones.
    surveys : list of str

    Returns
    -------
    dict
        Survey -> band -> log10 pivot [Angstrom]. Surveys without a card are left out.
    """
    from ..surveycard import load_cards

    extra: dict[str, Any] = {p.stem.upper(): p for p in (Path(dataset) / "A_CARDS").glob("*.yaml")}
    cards = load_cards(surveys, extra)
    out = {}
    for s, card in cards.items():
        piv = {}
        for b in card.info["bands"]:
            v, _, names = card.band_features(b, ["curve_summary"])
            piv[str(b)] = float(v[names.index("log10_pivot_A")])
        out[s] = piv
    return out


def survey_features(cfg: dict, cmap: BenchClassMap, force: bool = False) -> Path:
    """Compute (or reuse) the wavelength-grid features of every (object, survey) pair.

    Parameters
    ----------
    cfg : dict
        Run settings (``surveys`` section; ``train`` is the dataset).
    cmap : BenchClassMap
    force : bool
        Recompute even if the file exists.

    Returns
    -------
    Path
        ``<run_dir>/survey_features.parquet``.
    """
    from ..catalog import Catalog
    from .run_features import subsample

    sc = cfg.get("surveys") or {}
    path = Path(cfg["run_dir"]) / "survey_features.parquet"
    if path.exists() and not force:
        return path
    grid = wavelength_grid(*sc.get("grid", [3500, 25000, 8]))
    cat = Catalog.open(cfg["train"], columns=["SIM_REDSHIFT_CMB"])
    sub = subsample(cat, int(sc.get("per_class", 1000)), int(cfg["subsample"]["seed"]))
    ds = Path(cfg["train"])
    first = sorted(ds.glob("*/parquet/*_PHOT.parquet"))[0]
    names = pd.read_parquet(first, columns=["SURVEY"])["SURVEY"].unique().tolist()
    more = [p.stem.upper() for p in (ds / "A_CARDS").glob("*.yaml")]
    wanted = set(map(str, names)) | set(more) | set(sc.get("held_out", []))
    pivots = survey_pivots(ds, sorted(wanted | {sc.get("base", "LSST")}))
    jobs = []
    for model, t in sub.groupby("MODEL"):
        folder = Path(cat.paths[t["DATASET"].iloc[0]]) / f"{t['DATASET'].iloc[0]}_{model}"
        snids = set(t["SNID"].astype(str))
        for f in sorted((folder / "parquet").glob("*_PHOT.parquet")):
            jobs.append((str(f), str(model), snids, pivots, grid))
    with ProcessPoolExecutor(max_workers=int(cfg.get("workers", 8))) as ex:
        parts = [p for p in ex.map(_chunk, jobs, chunksize=1) if len(p)]
    df = pd.concat(parts, ignore_index=True)
    z = sub.assign(SNID=sub["SNID"].astype(str))[["MODEL", "SNID", "SIM_REDSHIFT_CMB"]]
    df = df.merge(z, on=["MODEL", "SNID"], how="left")
    df["GROUP"] = df["MODEL"].map(cmap.group_of("elynx")).fillna("")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    logger.info("T8 features: %d (object, survey) rows -> %s", len(df), path)
    return path


def elasticc_survey_features(cfg: dict, cmap: BenchClassMap, force: bool = False) -> Path:
    """Compute (or reuse) the wavelength-grid features of ELAsTiCC's objects of shared models.

    Only ELAsTiCC classes made with the same model as an elynx class are used (``shared`` in the
    class map), up to ``surveys.per_class`` objects each. Bands are placed at LSST's pivots
    (elynx's LSST card), as for elynx's own LSST rows.

    Parameters
    ----------
    cfg : dict
        Run settings (``tests.elasticc`` is the converted ELAsTiCC dataset; ``surveys`` section).
    cmap : BenchClassMap
    force : bool
        Recompute even if the file exists.

    Returns
    -------
    Path
        ``<run_dir>/survey_features_elasticc.parquet``: one row per object, with ``MODEL`` (the
        ELAsTiCC class), ``SHARED`` (the elynx model) and ``GROUP`` (its broad class).
    """
    from ..catalog import Catalog
    from .run_features import subsample

    sc = cfg.get("surveys") or {}
    path = Path(cfg["run_dir"]) / "survey_features_elasticc.parquet"
    if path.exists() and not force:
        return path
    grid = wavelength_grid(*sc.get("grid", [3500, 25000, 8]))
    shared = cmap.elasticc_to_elynx()
    ds = Path(cfg["tests"]["elasticc"])
    cat = Catalog.open(ds, columns=["SIM_REDSHIFT_CMB"], models=sorted(shared))
    sub = subsample(cat, int(sc.get("per_class", 1000)), int(cfg["subsample"]["seed"]))
    pivots = {"LSST": survey_pivots(cfg["train"], ["LSST"])["LSST"]}
    jobs = []
    for model, t in sub.groupby("MODEL"):
        folder = Path(cat.paths[t["DATASET"].iloc[0]]) / f"{t['DATASET'].iloc[0]}_{model}"
        snids = set(t["SNID"].astype(str))
        for f in sorted((folder / "parquet").glob("*_PHOT.parquet")):
            jobs.append((str(f), str(model), snids, pivots, grid))
    with ProcessPoolExecutor(max_workers=int(cfg.get("workers", 8))) as ex:
        parts = [p for p in ex.map(_chunk, jobs, chunksize=1) if len(p)]
    df = pd.concat(parts, ignore_index=True)
    z = sub.assign(SNID=sub["SNID"].astype(str))[["MODEL", "SNID", "SIM_REDSHIFT_CMB"]]
    df = df.merge(z, on=["MODEL", "SNID"], how="left")
    df["SHARED"] = df["MODEL"].map(shared).fillna("")
    df["GROUP"] = df["SHARED"].map(cmap.group_of("elynx")).fillna("")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    logger.info("T8 features of ELAsTiCC: %d objects -> %s", len(df), path)
    return path


def _fit(x, y, w, seed, jobs, rounds, regress=False) -> Any:
    from lightgbm import LGBMClassifier, LGBMRegressor

    kw = dict(
        n_estimators=rounds, max_depth=6, num_leaves=63, learning_rate=0.1, subsample=0.8,
        subsample_freq=1, colsample_bytree=0.8, n_jobs=jobs, random_state=seed, verbose=-1,
        deterministic=True, force_col_wise=True,
    )  # fmt: skip
    m = LGBMRegressor(**kw) if regress else LGBMClassifier(class_weight="balanced", **kw)
    return m.fit(x, y, sample_weight=w)


def run_surveys(cfg: dict, cmap: BenchClassMap | None = None) -> Path:
    """Run T8 and write its report to ``<run_dir>/T8``.

    Parameters
    ----------
    cfg : dict
        Run settings (``surveys`` section).
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    from .regress import metrics

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    sc = cfg.get("surveys") or {}
    held_out = [s.upper() for s in sc.get("held_out", [])]
    base = str(sc.get("base", "LSST")).upper()
    seeds = [int(s) for s in sc.get("seeds", [0, 1, 2])]
    frac, jobs = float(sc.get("test_fraction", 0.2)), int(sc.get("jobs", 16))
    rounds, do_z = int(sc.get("rounds", 300)), bool(sc.get("redshift", True))
    df = pd.read_parquet(survey_features(cfg, cmap))
    feats = [str(c) for c in df.columns if str(c).rsplit("_w", 1)[-1].isdigit() or c in OVERALL]
    rand = df["SURVEY"].str.startswith("MU")
    real = ~rand
    obj = df[["MODEL", "SNID"]].drop_duplicates().reset_index(drop=True)
    key = df["MODEL"] + "/" + df["SNID"]
    x = df[feats].to_numpy(float)
    rows, counts, confusion = [], [], []
    preds = Predictions(Path(cfg["run_dir"]) / "T8")
    steps = Steps("T8", len(seeds))
    for seed in seeds:
        steps(f"seed {seed}")
        test_obj = set((obj["MODEL"] + "/" + obj["SNID"])[split(obj["MODEL"], frac, seed)])
        is_test = key.isin(test_obj).to_numpy()
        for level in ("fine", "broad"):
            y = df["MODEL"] if level == "fine" else df["GROUP"]
            ok = (y != "").to_numpy()
            fixed: dict[str, Any] = {}
            sets = {
                "a": (df["SURVEY"] == base).to_numpy(),
                "c": rand.to_numpy(),
            }
            for held in held_out:
                at_x = (df["SURVEY"] == held).to_numpy()
                te = at_x & is_test & ok
                if te.sum() < 20:
                    continue
                if seed == seeds[0] and level == "fine":
                    counts.append({"survey": held, "test_objects": int(te.sum())})
                sx = dict(sets)
                sx["b"] = real.to_numpy() & ~at_x
                sx["d"] = sx["b"] | rand.to_numpy()
                sx["self"] = at_x
                for name, m in sx.items():
                    tr = m & ~is_test & ok
                    w = 1.0 / key[tr].map(key[tr].value_counts()).to_numpy(float)
                    cache = name in ("a", "c")
                    if cache and name in fixed:
                        clf, reg = fixed[name]
                    else:
                        clf = _fit(x[tr], y[tr].to_numpy(), w, seed, jobs, rounds)
                        reg = None
                        if do_z and level == "fine":
                            reg = _fit(x[tr], df["SIM_REDSHIFT_CMB"][tr].to_numpy(float), w,
                                       seed, jobs, rounds, regress=True)  # fmt: skip
                        if cache:
                            fixed[name] = (clf, reg)
                    yt = y[te].to_numpy()
                    r = {"seed": seed, "level": level, "held_out": held, "train": name,
                         "n_train_rows": int(tr.sum())}  # fmt: skip
                    yp = clf.predict(x[te])
                    r.update(scores(yt, yp))
                    if seed == seeds[0]:
                        lab = {"level": level, "held_out": held, "train": name}
                        confusion += confusion_rows(yt, yp, lab)
                        pmax = clf.predict_proba(x[te]).max(axis=1)
                        ids = df[te].assign(DATASET=Path(cfg["train"]).name)
                        preds.add(lab, ids, yt, yp, pmax)
                    if reg is not None:
                        zt = df["SIM_REDSHIFT_CMB"][te].to_numpy(float)
                        mz = metrics(zt, reg.predict(x[te]), "z")
                        r.update({f"z_{k}": v for k, v in mz.items() if k != "n"})
                    rows.append(r)
                logger.info("T8 seed %d %s %s done", seed, level, held)
    res = pd.DataFrame(rows)
    keys = ["level", "held_out", "train"]
    num = [c for c in res if c not in keys and c != "seed"]
    summ = res.groupby(keys)[num].mean().reset_index()
    rep = Report(Path(cfg["run_dir"]) / "T8", "T8: survey transfer within elynx", cfg)
    rep.section(
        "How to read this",
        "Balanced accuracy on a real survey that the model never saw in training (`held_out`), "
        "trained on: `a` LSST only, `b` the other real surveys, `c` the randomized surveys only, "
        "`d` b + c, `self` the held-out survey itself (the best case). Features are tied to "
        "wavelength, so any filter set can be read. Objects are split once per seed, so no object "
        "is in both training and test. Means over seeds; `z_nmad` and `z_outliers` are the "
        "redshift scores of a regressor trained the same way (fine level only).",
    )
    for level in ("fine", "broad"):
        t = summ[summ["level"] == level].pivot_table(
            index="held_out", columns="train", values="balanced_accuracy"
        )
        rep.section(f"Balanced accuracy, {level} labels")
        rep.table(t)
    if "z_nmad" in summ:
        t = summ[summ["level"] == "fine"].pivot_table(
            index="held_out", columns="train", values="z_nmad"
        )
        rep.section("Redshift scatter (NMAD of dz / (1 + z))")
        rep.table(t)
    rep.section("Test objects per held-out survey (first seed)")
    rep.table(pd.DataFrame(counts).set_index("survey"))
    rep.add_numbers("runs", rows)
    rep.add_numbers("test_counts", counts)
    rep.add_numbers("confusion", confusion)
    preds.write()
    path = rep.write()
    logger.info("T8 report: %s", path)
    return path
