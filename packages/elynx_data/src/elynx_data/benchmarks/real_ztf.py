"""T14 (issue #143): classifiers trained only on elynx, tested on real ZTF transients.

The real objects are the ZTF Bright Transient Survey (BTS; Fremling et al. 2020, Perley et al.
2020): transients with a peak at 19 mag or brighter, classified from spectra, with their ZTF
alert light curves from ALeRCE (``scripts/fetch_ztf_bts.py``). Each real class is matched to an
elynx broad class; classes elynx has no model for are dropped and listed.

Features are T8's (per-band features on a wavelength grid, so any filter set can be read), with
T8's LightGBM, on broad classes. Three training sets, each scored on two test sets:

=================  ==============================================================
training set       what it stands for
=================  ==============================================================
``ztf_sim``        elynx's own ZTF: a ZTF-triggered elynx sample with the BTS cut
                   (``real_ztf.sim_dataset``), training objects only
``real_wo_ztf``    the real surveys of the benchmark dataset except ZTF
``randomized``     the randomized surveys of the benchmark dataset only (T11's setting)
=================  ==============================================================

- ``sim``: the ZTF-triggered sample's test objects (the same cut), the simulation-only score;
- ``real``: the BTS objects.

The drop from ``sim`` to ``real`` is the simulation-to-reality gap that the simulation-only tests
(T3, T8, T10, T11) try to predict. So that the two scores compare like with like, only the broad
classes with at least ``min_real`` real objects are used, for training and for both test sets.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import scores, split
from .features import object_features
from .progress import Steps
from .report import Report
from .survey_transfer import (
    OVERALL,
    _fit,
    on_grid,
    survey_features,
    survey_pivots,
    wavelength_grid,
)

logger = logging.getLogger(__name__)

DEFAULTS: dict[str, Any] = {
    "data": None,  # default: $ELYNX_DATA_DIR/ztf_bts
    "sim_dataset": None,  # the ZTF-triggered elynx sample (configs/runs/ztf_bts_dev.yaml)
    "peak_mag": 19.0,  # the BTS cut, applied to both sides
    "window": [-100.0, 250.0],  # days around the BTS peak kept of each real light curve
    "min_real": 20,  # broad classes with fewer real objects are left out on every side
    "seeds": [0, 1, 2],
    "test_fraction": 0.2,
    "rounds": 300,
    "jobs": 16,
}

#: BTS (TNS) class -> an elynx model of the same kind; its broad class is the label. Classes not
#: listed (novae, LBVs, Ca-rich, "other") have no elynx model and are dropped.
BTS_TO_ELYNX = {
    "SN Ia": "SNIa-SALT3", "SN Ia-91T": "SNIa-91T-Nugent", "SN Ia-pec": "SNIa-SALT3",
    "SN Ia-SC": "SNIa-03fg", "SN Ia-CSM": "SNIa-CSM", "SN Ia-91bg": "SNIa-91bg-Nugent",
    "SN Iax": "SNIax",
    "SN II": "SNII-NMF", "SN IIP": "SNIIP-Nugent", "SN II-pec": "SNII-NMF",
    "SN IIn": "SNIIn-MOSFIT", "SN IIb": "SNIIb+HostXT_V19",
    "SN Ib": "SNIbc-Nugent", "SN Ic": "SNIbc-Nugent", "SN Ib/c": "SNIbc-Nugent",
    "SN Ib-pec": "SNIbc-Nugent", "SN Ic-pec": "SNIbc-Nugent", "SN Ic-BL": "SNIcBL-Nugent",
    "SN Ibn": "SNIbn-CSM", "SN Icn": "SNIcn-CSM",
    "SLSN-I": "SLSN-I", "SLSN-II": "SLSN-II-CSM",
    "TDE": "TDE", "TDE-He": "TDE", "TDE-H-He": "TDE", "TDE-featureless": "TDE",
    "ILRT": "ILRT", "LRN": "LRN",
}  # fmt: skip
ZTF_BANDS = {1: "g", 2: "r", 3: "i"}
ZP = 27.5  # FLUXCAL zero point


def to_fluxcal(lc: pd.DataFrame) -> pd.DataFrame:
    """ALeRCE alert photometry as elynx-style points.

    Positive detections become FLUXCAL with their error and the detection flag (4096); negative
    difference detections are dropped; non-detections become flux 0 with the error of their 5-sigma
    limit.

    Parameters
    ----------
    lc : DataFrame
        ``mjd, fid, magpsf, sigmapsf, diffmaglim, isdiffpos, detected`` (from the fetch script).

    Returns
    -------
    DataFrame
        ``MJD, BAND, FLUXCAL, FLUXCALERR, PHOTFLAG``.
    """
    det = lc["detected"].astype(bool).to_numpy()
    pos = pd.to_numeric(lc["isdiffpos"], errors="coerce").fillna(1).to_numpy() > 0
    keep = (~det | pos) & lc["fid"].isin(list(ZTF_BANDS)).to_numpy()
    lc, det = lc[keep], det[keep]
    flux = np.where(det, 10 ** (-0.4 * (lc["magpsf"].to_numpy(float) - ZP)), 0.0)
    err = np.where(
        det,
        flux * lc["sigmapsf"].to_numpy(float) * np.log(10) / 2.5,
        10 ** (-0.4 * (lc["diffmaglim"].to_numpy(float) - ZP)) / 5.0,
    )
    out = pd.DataFrame({
        "MJD": lc["mjd"].to_numpy(float), "BAND": lc["fid"].map(ZTF_BANDS).to_numpy(),
        "FLUXCAL": flux, "FLUXCALERR": err, "PHOTFLAG": np.where(det, 4096, 0),
    })  # fmt: skip
    return out[np.isfinite(out["FLUXCAL"]) & np.isfinite(out["FLUXCALERR"])]


def bts_features(
    rc: dict, pivots: dict[str, float], grid: np.ndarray, cmap: BenchClassMap
) -> tuple:
    """T8's features of every fetched BTS object, with its broad class.

    Parameters
    ----------
    rc : dict
        ``real_ztf`` settings.
    pivots : dict
        ZTF band -> log10 pivot wavelength.
    grid : ndarray
    cmap : BenchClassMap

    Returns
    -------
    tuple
        (features: one row per object with ``ZTFID``, ``TYPE``, ``GROUP``, ``REDSHIFT``;
        dropped: count per class left out, with the reason).
    """
    root = Path(rc["data"] or Path(os.environ.get("ELYNX_DATA_DIR", "data")) / "ztf_bts")
    cat = pd.read_csv(root / "catalog" / "bts_trans_19.csv")
    group = cmap.group_of("elynx")
    rows, dropped = [], []
    lo, hi = rc["window"]
    for _, o in cat.iterrows():
        typ = str(o["type"])
        model = BTS_TO_ELYNX.get(typ)
        g = group.get(model, "") if model else ""
        f = root / "lc" / f"{o['ZTFID']}.csv.gz"
        if not g:
            dropped.append({"TYPE": typ, "reason": "no elynx model"})
            continue
        if not f.exists():
            dropped.append({"TYPE": typ, "reason": "no light curve"})
            continue
        peak = float(o["peakt"]) + 57999.5  # BTS peakt is JD - 2458000
        p = to_fluxcal(pd.read_csv(f))
        p = p[(p["MJD"] >= peak + lo) & (p["MJD"] <= peak + hi)]
        feat = object_features(
            p["MJD"].to_numpy(), p["BAND"].to_numpy(str), p["FLUXCAL"].to_numpy(),
            p["FLUXCALERR"].to_numpy(), p["PHOTFLAG"].to_numpy(), bands=tuple(pivots),
        )  # fmt: skip
        if not feat["ndet"]:
            dropped.append({"TYPE": typ, "reason": "no detection in the window"})
            continue
        rows.append({"ZTFID": o["ZTFID"], "TYPE": typ, "GROUP": g,
                     "REDSHIFT": o["redshift"], **on_grid(feat, pivots, grid)})  # fmt: skip
    drop = pd.DataFrame(dropped, columns=["TYPE", "reason"])
    drop = drop.value_counts().rename("objects").reset_index() if len(drop) else drop
    return pd.DataFrame(rows), drop


def _alert_chunk(args: tuple) -> pd.DataFrame:
    """T8 features of the ZTF points in one PHOT file, alert-like (see :func:`sim_alert_features`).

    Parameters
    ----------
    args : tuple
        (PHOT parquet path, model name, ZTF pivots, grid).

    Returns
    -------
    DataFrame
    """
    path, model, pivots, grid = args
    cols = ["SNID", "SURVEY", "MJD", "BAND", "FLUXCAL", "FLUXCALERR", "PHOTFLAG"]
    phot = pd.read_parquet(path, columns=cols)
    phot = phot[phot["SURVEY"].astype(str) == "ZTF"]
    rows = []
    for snid, g in phot.groupby("SNID", sort=False):
        flag = g["PHOTFLAG"].to_numpy()
        det = (flag.astype(np.int64) & 4096) != 0
        flux = np.where(det, g["FLUXCAL"].to_numpy(float), 0.0)  # alerts: limits carry no flux
        err = g["FLUXCALERR"].to_numpy(float)
        f = object_features(g["MJD"].to_numpy(float), g["BAND"].astype(str).to_numpy(), flux,
                            err, flag, bands=tuple(pivots))  # fmt: skip
        if f["ndet"]:
            rows.append({"MODEL": model, "SNID": str(snid), "SURVEY": "ZTF",
                         **on_grid(f, pivots, grid)})  # fmt: skip
    return pd.DataFrame(rows)


def sim_alert_features(cfg: dict, rc: dict, cmap: BenchClassMap, pivots: dict,
                       grid: np.ndarray) -> pd.DataFrame:  # fmt: skip
    """T8's features of the ZTF-triggered elynx sample, made like alert data.

    Real alert light curves have no flux at non-detections, only a limit, so here the flux of
    every point that isn't a detection is set to 0 too (its error is kept), as for the BTS objects.
    Cached in ``<run_dir>/T14_sim/alert_features.parquet``.

    Parameters
    ----------
    cfg : dict
        Run settings (``run_dir``, ``workers``).
    rc : dict
        ``real_ztf`` settings (``sim_dataset``).
    cmap : BenchClassMap
    pivots : dict
        ZTF band -> log10 pivot wavelength.
    grid : ndarray

    Returns
    -------
    DataFrame
        One row per object with ``MODEL``, ``SNID``, ``GROUP`` and the features.
    """
    from concurrent.futures import ProcessPoolExecutor

    path = Path(cfg["run_dir"]) / "T14_sim" / "alert_features.parquet"
    if path.exists():
        return pd.read_parquet(path)
    ds = Path(rc["sim_dataset"])
    # class folders are named <dataset>_<model>
    jobs = [(str(f), f.parent.parent.name[len(ds.name) + 1 :], pivots, grid)
            for f in sorted(ds.glob(f"{ds.name}_*/parquet/*_PHOT.parquet"))]  # fmt: skip
    with ProcessPoolExecutor(max_workers=int(cfg.get("workers", 8))) as ex:
        parts = [p for p in ex.map(_alert_chunk, jobs, chunksize=1) if len(p)]
    df = pd.concat(parts, ignore_index=True)
    df["GROUP"] = df["MODEL"].map(cmap.group_of("elynx")).fillna("")
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path)
    return df


def bright(df: pd.DataFrame, peak_mag: float) -> np.ndarray:
    """The BTS cut on elynx rows: the brightest grid point at ``peak_mag`` or brighter.

    Parameters
    ----------
    df : DataFrame
        T8 feature rows (``peak_w<k>`` = log10 FLUXCAL).
    peak_mag : float

    Returns
    -------
    ndarray of bool
    """
    peak = df.filter(regex=r"^peak_w\d+$").max(axis=1).to_numpy(float)
    return np.nan_to_num(peak, nan=-np.inf) >= (ZP - peak_mag) / 2.5


def run_real_ztf(cfg: dict, cmap: BenchClassMap | None = None) -> Path:
    """Run T14 and write its report to ``<run_dir>/T14``.

    Parameters
    ----------
    cfg : dict
        Run settings: ``real_ztf`` (data folder, ``sim_dataset``, cut, seeds), ``surveys`` (the
        wavelength grid) and ``train`` (the benchmark dataset, for the other two training sets).
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    rc = {**DEFAULTS, **(cfg.get("real_ztf") or {})}
    if not rc["sim_dataset"]:
        raise ValueError("real_ztf.sim_dataset: the ZTF-triggered elynx sample is needed")
    sc = cfg.get("surveys") or {}
    grid = wavelength_grid(*sc.get("grid", [3500, 25000, 8]))
    pivots = survey_pivots(cfg["train"], ["ZTF"])["ZTF"]
    real, dropped = bts_features(rc, pivots, grid, cmap)
    counts = real["GROUP"].value_counts()
    keep = sorted(counts[counts >= int(rc["min_real"])].index)
    few = real[~real["GROUP"].isin(keep)]
    if len(few):
        extra = few["TYPE"].value_counts().rename("objects").reset_index()
        extra["reason"] = f"broad class has fewer than {rc['min_real']} real objects"
        dropped = pd.concat([dropped, extra[["TYPE", "reason", "objects"]]], ignore_index=True)
    real = real[real["GROUP"].isin(keep)].reset_index(drop=True)
    feats = [c for c in real.columns if str(c).rsplit("_w", 1)[-1].isdigit() or c in OVERALL]

    # the ZTF-triggered elynx sample, made like alert data (limits carry no flux)
    sim = sim_alert_features(cfg, rc, cmap, pivots, grid)
    sim = sim[sim["GROUP"].isin(keep)]
    sim = sim[bright(sim, float(rc["peak_mag"]))].reset_index(drop=True)
    bench = pd.read_parquet(survey_features(cfg, cmap))
    bench = bench[bench["GROUP"].isin(keep)].reset_index(drop=True)
    surv = bench["SURVEY"].astype(str).str.upper()
    rand = surv.str.startswith("MU").to_numpy()

    def weights(df: pd.DataFrame) -> np.ndarray:
        key = df["MODEL"].astype(str) + "/" + df["SNID"].astype(str)
        return 1.0 / key.map(key.value_counts()).to_numpy(float)

    x_real, y_real = real.reindex(columns=feats).to_numpy(float), real["GROUP"].to_numpy(str)
    seeds = [int(s) for s in rc["seeds"]]
    rows, recalls = [], []
    steps = Steps("T14", len(seeds))
    obj = sim[["MODEL", "SNID"]].astype(str).drop_duplicates().reset_index(drop=True)
    for seed in seeds:
        steps(f"seed {seed}")
        te = split(obj["MODEL"], float(rc["test_fraction"]), seed)
        test_keys = set((obj["MODEL"] + "/" + obj["SNID"])[te])
        is_test = (sim["MODEL"].astype(str) + "/" + sim["SNID"].astype(str)).isin(test_keys)
        train_sets = {
            "ztf_sim": sim[~is_test.to_numpy()],
            "real_wo_ztf": bench[~rand & (surv != "ZTF").to_numpy()],
            "randomized": bench[rand],
        }
        sim_test = sim[is_test.to_numpy()]
        for name, tr in train_sets.items():
            x_tr = tr.reindex(columns=feats).to_numpy(float)
            m = _fit(x_tr, tr["GROUP"].to_numpy(str), weights(tr), seed, int(rc["jobs"]),
                     int(rc["rounds"]))  # fmt: skip
            for side, xt, yt in (
                (
                    "sim",
                    sim_test.reindex(columns=feats).to_numpy(float),
                    sim_test["GROUP"].to_numpy(str),
                ),
                ("real", x_real, y_real),
            ):
                pred = m.predict(xt)
                rows.append({"seed": seed, "train": name, "test": side, "n_test": len(yt),
                             **scores(yt, pred)})  # fmt: skip
                for g in sorted(set(yt)):
                    sel = yt == g
                    recalls.append({"seed": seed, "train": name, "test": side, "group": g,
                                    "n": int(sel.sum()),
                                    "recall": float((pred[sel] == g).mean())})  # fmt: skip
        logger.info("T14 seed %d done", seed)
    return write_report(cfg, rows, recalls, dropped, real)


def write_report(cfg: dict, rows: list[dict], recalls: list[dict], dropped: pd.DataFrame,
                 real: pd.DataFrame) -> Path:  # fmt: skip
    """Write T14's report.

    Parameters
    ----------
    cfg : dict
        Run settings.
    rows : list of dict
        Scores per seed, training set and test set.
    recalls : list of dict
        Recall per broad class.
    dropped : DataFrame
        Real objects left out, by class and reason.
    real : DataFrame
        The real objects used.

    Returns
    -------
    Path
        The report file.
    """
    res, rec = pd.DataFrame(rows), pd.DataFrame(recalls)
    rep = Report(Path(cfg["run_dir"]) / "T14", "T14: trained on elynx, tested on real ZTF", cfg)
    rep.section(
        "How to read this",
        "Classifiers trained only on elynx (T8's wavelength-grid features, LightGBM, broad "
        "classes) are tested on real transients of the ZTF Bright Transient Survey (peak at 19 "
        "mag or brighter, classified from spectra; ZTF alert light curves from ALeRCE). "
        "Training sets: `ztf_sim` (a ZTF-triggered elynx sample with the same 19 mag cut), "
        "`real_wo_ztf` (the benchmark dataset's real surveys except ZTF) and `randomized` (its "
        "randomized surveys only). Each is scored on `sim` (the ZTF-triggered sample's test "
        "objects) and `real` (the BTS objects); `drop` = sim - real is the "
        "simulation-to-reality gap. Only the broad classes with at least `min_real` real "
        "objects are used, for training and both tests, so the two scores cover the same "
        "classes. Balanced accuracy is the mean recall over those classes. Means over the "
        "seeds.",
    )
    if len(res):
        num = [c for c in res if c not in ("seed", "train", "test")]
        mean = res.groupby(["train", "test"], sort=False)[num].mean().reset_index()
        wide = mean.pivot(index="train", columns="test", values="balanced_accuracy")
        wide = wide.reindex(columns=["sim", "real"])
        wide["drop"] = wide["sim"] - wide["real"]
        rep.section("Balanced accuracy, simulation and real data")
        rep.table(wide.reset_index().set_index("train"))
        rmean = rec.groupby(["train", "test", "group"], sort=False)[["n", "recall"]].mean()
        rwide = rmean["recall"].unstack("test").reset_index()
        rwide["n_real"] = rwide["group"].map(real["GROUP"].value_counts()).fillna(0).astype(int)
        rep.section("Recall per broad class")
        rep.table(rwide.set_index("train"))
        rep.add_numbers("scores", mean.to_dict("records"))
        rep.add_numbers("summary", wide.reset_index().to_dict("records"))
        rep.add_numbers("recall", rwide.to_dict("records"))
    counts = real["TYPE"].value_counts().rename("objects").reset_index()
    rep.section(
        "Real objects used", f"{len(real)} BTS objects with a light curve and an elynx class."
    )
    rep.table(counts.set_index("TYPE"))
    rep.add_numbers("real_counts", counts.to_dict("records"))
    if len(dropped):
        rep.section("Real objects left out")
        rep.table(dropped.set_index("TYPE"))
        rep.add_numbers("dropped", dropped.to_dict("records"))
    path = rep.write()
    logger.info("T14 report: %s", path)
    return path
