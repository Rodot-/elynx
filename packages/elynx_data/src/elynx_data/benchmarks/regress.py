"""T5 (issue #84): estimate redshift, peak time and brightness; train on elynx, test on ELAsTiCC.

Targets (the truth both simulations store):

- ``z``: the redshift (``SIM_REDSHIFT_CMB``);
- ``tpeak``: days from the first LSST detection to the true peak (``SIM_PEAKMJD``);
- ``peakmag_r``: the apparent LSST r magnitude at the true peak time (ELAsTiCC's
  ``SIM_PEAKMAG_r``; for elynx, the noiseless r flux at ``SIM_PEAKMJD`` from ``TRUEGRID``);
- ``x1``, ``c``: SALT2 stretch and colour, SNIa-SALT2 only (the one class where both sides use the
  same model).

Runs, as in T3: ``transfer`` (trained on elynx, tested on ELAsTiCC's held-out part), ``upper``
(trained and tested on ELAsTiCC) and ``mean`` (the training mean). Each class is compared only
inside the redshift range both sides cover. Metrics: bias (median of predicted - true), scatter
(NMAD = 1.4826 x median absolute deviation from the median) and, for redshift, the outlier fraction
(absolute dz / (1 + z) > 0.15); redshift errors are divided by 1 + z.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .classify import HOST_FEATURES, LC_FEATURES, elynx_parts, split
from .compare import derive
from .progress import Steps
from .report import Report

logger = logging.getLogger(__name__)

ZP = 27.5
TARGETS = ["z", "tpeak", "peakmag_r", "x1", "c"]
#: the photo-z is a redshift estimate itself; it is left out of the host features for ``z``
NO_HOST_Z = ["HOSTGAL_PHOTOZ", "HOSTGAL_PHOTOZ_ERR"]


def elynx_peakmag(
    dataset: str | Path, df: pd.DataFrame, survey: str = "LSST", band: str = "r"
) -> pd.Series:
    """Apparent magnitude at ``SIM_PEAKMJD`` from the noiseless grid (``TRUEGRID``).

    Parameters
    ----------
    dataset : str or Path
        The elynx dataset folder.
    df : DataFrame
        Feature rows with DATASET, MODEL, SNID and SIM_PEAKMJD.
    survey, band : str

    Returns
    -------
    Series
        Magnitude per row of ``df`` (NaN when the peak is outside the grid or the flux is not
        positive).
    """
    out = pd.Series(np.nan, index=df.index)
    root = Path(dataset)
    for (ds, model), t in df.groupby(["DATASET", "MODEL"]):
        want = dict(zip(t["SNID"].astype(str), t.index, strict=True))
        peak = t.set_index(t["SNID"].astype(str))["SIM_PEAKMJD"]
        for f in sorted((root / f"{ds}_{model}" / "parquet").glob("*_TRUEGRID.parquet")):
            g = pd.read_parquet(f)
            g = g[(g["SURVEY"] == survey) & (g["BAND"] == band)]
            g = g[g["SNID"].astype(str).isin(want)]
            for snid, m0, step, n, flux in zip(g["SNID"].astype(str), g["MJD_START"],
                                               g["MJD_STEP"], g["NGRID"], g["SIM_FLUXCAL_TRUE"],
                                               strict=True):  # fmt: skip
                k = (peak[snid] - m0) / step
                if 0 <= k <= n - 1:
                    fl = float(np.interp(k, np.arange(n), np.asarray(flux, float)))
                    if fl > 0:
                        out[want[snid]] = ZP - 2.5 * np.log10(fl)
    return out


def targets(df: pd.DataFrame, side: str, dataset: str | Path | None = None) -> pd.DataFrame:
    """The target columns (``z``, ``tpeak``, ``peakmag_r``, ``x1``, ``c``) for one side.

    Parameters
    ----------
    df : DataFrame
        A feature file.
    side : {"elynx", "elasticc"}
    dataset : str or Path, optional
        The elynx dataset folder (for ``peakmag_r``); without it elynx gets no peak magnitude.

    Returns
    -------
    DataFrame
        Same index as ``df``.
    """
    t = pd.DataFrame(index=df.index)
    t["z"] = df["SIM_REDSHIFT_CMB"]
    t["tpeak"] = df["SIM_PEAKMJD"] - df["t_first"]
    salt2 = df["SHARED"] == "SNIa-SALT2" if side == "elynx" else df["MODEL"] == "SNIa-SALT2"

    def col(name: str) -> pd.Series:
        return df[name] if name in df else pd.Series(np.nan, index=df.index)

    if side == "elasticc":
        t["peakmag_r"] = col("SIM_PEAKMAG_r")
        t["x1"] = col("SIM_SALT2x1").where(salt2)
        t["c"] = col("SIM_SALT2c").where(salt2)
    else:
        t["peakmag_r"] = elynx_peakmag(dataset, df) if dataset is not None else np.nan
        t["x1"] = col("SIM_x1").where(salt2)
        t["c"] = col("SIM_c").where(salt2)
    for k in ("peakmag_r", "x1", "c"):
        t[k] = pd.to_numeric(t[k], errors="coerce").where(lambda v: v.abs() < 90)
    return t


def common_range(za: pd.Series, ca: pd.Series, zb: pd.Series, cb: pd.Series) -> tuple:
    """Masks keeping each class inside the redshift range both sides cover.

    Parameters
    ----------
    za, zb : Series
        Redshifts of each side.
    ca, cb : Series
        Class of each row (the shared class).

    Returns
    -------
    tuple of ndarray
        Boolean masks for side a and side b.
    """
    ka, kb = np.zeros(len(za), bool), np.zeros(len(zb), bool)
    for c in set(ca) & set(cb):
        ma, mb = (ca == c).to_numpy(), (cb == c).to_numpy()
        lo = max(za[ma].min(), zb[mb].min())
        hi = min(za[ma].max(), zb[mb].max())
        ka |= ma & (za >= lo).to_numpy() & (za <= hi).to_numpy()
        kb |= mb & (zb >= lo).to_numpy() & (zb <= hi).to_numpy()
    return ka, kb


def metrics(true: np.ndarray, pred: np.ndarray, target: str) -> dict[str, float]:
    """Bias, NMAD and (for redshift) the outlier fraction.

    Parameters
    ----------
    true, pred : ndarray
    target : str
        Redshift errors (``"z"``) are divided by 1 + z.

    Returns
    -------
    dict
    """
    d = pred - true
    if target == "z":
        d = d / (1 + true)
    med = float(np.median(d))
    out = {"n": len(d), "bias": med, "nmad": float(1.4826 * np.median(np.abs(d - med)))}
    if target == "z":
        out["outliers"] = float(np.mean(np.abs(d) > 0.15))
    return out


def make_regressor(kind: str, seed: int, jobs: int, trees: int = 300) -> Any:
    """A random forest (``rf``) or LightGBM (``lgbm``; HistGradientBoosting if missing) regressor.

    Parameters
    ----------
    kind : {"rf", "lgbm"}
    seed, jobs, trees : int

    Returns
    -------
    estimator
    """
    if kind == "rf":
        from sklearn.ensemble import RandomForestRegressor

        return RandomForestRegressor(
            n_estimators=trees, min_samples_leaf=3, max_features=0.5, n_jobs=jobs,
            random_state=seed,
        )  # fmt: skip
    if kind == "lgbm":
        try:
            from lightgbm import LGBMRegressor

            return LGBMRegressor(
                n_estimators=500, max_depth=6, num_leaves=63, learning_rate=0.05, subsample=0.8,
                subsample_freq=1, colsample_bytree=0.8, n_jobs=jobs, random_state=seed,
                verbose=-1, deterministic=True, force_col_wise=True,
            )  # fmt: skip
        except ImportError:
            from sklearn.ensemble import HistGradientBoostingRegressor

            return HistGradientBoostingRegressor(max_iter=500, max_depth=6, random_state=seed)
    raise ValueError(f"unknown model {kind!r}")


def _binned(true, pred, target, by, edges, name):
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        m = (by >= lo) & (by < hi)
        if m.sum() >= 20:
            rows.append({"bin": name, "lo": float(lo), "hi": float(hi),
                         **metrics(true[m], pred[m], target)})  # fmt: skip
    return rows


def run_regress(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T5 and write its report to ``<run_dir>/T5``.

    Parameters
    ----------
    cfg : dict
        Run settings (``regress`` section; ``train`` is the elynx dataset, for peak magnitudes).
    paths : dict
        Feature files from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    rc = cfg.get("regress") or {}
    models = list(rc.get("models", ["rf", "lgbm"]))
    seeds = [int(s) for s in rc.get("seeds", [0, 1, 2])]
    frac, jobs = float(rc.get("test_fraction", 0.2)), int(rc.get("jobs", 16))
    trees = int(rc.get("trees", 300))
    a = derive(pd.read_parquet(paths["elynx"]))
    b = derive(pd.read_parquet(paths["elasticc"]))
    a = a[a["SHARED"].fillna("") != ""].reset_index(drop=True)
    b = b.assign(SHARED=b["MODEL"].map(cmap.elasticc_to_elynx()).fillna(""))
    b = b[b["SHARED"] != ""].reset_index(drop=True)
    ka, kb = common_range(a["SIM_REDSHIFT_CMB"], a["SHARED"], b["SIM_REDSHIFT_CMB"], b["SHARED"])
    a, b = a[ka].reset_index(drop=True), b[kb].reset_index(drop=True)
    ta, tb = targets(a, "elynx", cfg.get("train")), targets(b, "elasticc")
    snr_b = b[[c for c in b if c.startswith("snr_")]].max(axis=1).to_numpy()
    variants = {"lc": LC_FEATURES}
    if rc.get("host_features", True):
        variants["lc+host"] = LC_FEATURES + HOST_FEATURES
    rows, binned = [], []
    rep = Report(Path(cfg["run_dir"]) / "T5", "T5: regression of physical numbers", cfg)
    figs = []
    steps = Steps("T5", len(TARGETS) * len(variants) * len(seeds))
    for target in TARGETS:
        ya_all, yb_all = ta[target].to_numpy(float), tb[target].to_numpy(float)
        oka, okb = np.isfinite(ya_all), np.isfinite(yb_all)
        if oka.sum() < 50 or okb.sum() < 50:
            logger.info("T5 %s: too few objects (%d, %d); skipped", target, oka.sum(), okb.sum())
            continue
        for vname, cols in variants.items():
            if target == "z":
                cols = [c for c in cols if c not in NO_HOST_Z]
            cols = [c for c in cols if c in a and c in b]
            xa, xb = a.loc[oka, cols].to_numpy(float), b.loc[okb, cols].to_numpy(float)
            ya, yb = ya_all[oka], yb_all[okb]
            cla, clb = a.loc[oka, "SHARED"], b.loc[okb, "SHARED"].reset_index(drop=True)
            zb = b.loc[okb, "SIM_REDSHIFT_CMB"].to_numpy(float)
            sb = snr_b[okb]
            for seed in seeds:
                steps(f"{target} {vname} seed {seed}")
                tra, _ = elynx_parts(a.loc[oka], cla, frac, seed, cfg)
                teb = split(clb, frac, seed)
                runs = {"mean": (yb[teb], np.full(teb.sum(), np.mean(ya[tra])))}
                for kind in models:
                    m = make_regressor(kind, seed, jobs, trees).fit(xa[tra], ya[tra])
                    pt = m.predict(xb[teb])
                    mu = make_regressor(kind, seed, jobs, trees).fit(xb[~teb], yb[~teb])
                    pu = mu.predict(xb[teb])
                    runs[f"transfer_{kind}"] = (yb[teb], pt)
                    runs[f"upper_{kind}"] = (yb[teb], pu)
                    if seed == seeds[0]:
                        zq = np.quantile(zb[teb], np.linspace(0, 1, 6))
                        zq[-1] += 1e-9
                        sq = np.array([0, 5, 10, 20, 50, 1e9])
                        for rn, p in (("transfer", pt), ("upper", pu)):
                            for r in _binned(yb[teb], p, target, zb[teb], zq, "z") + _binned(
                                yb[teb], p, target, sb[teb], sq, "snr"
                            ):
                                binned.append({"target": target, "features": vname,
                                               "model": kind, "run": rn, **r})  # fmt: skip
                        if vname == "lc" and kind == models[-1]:
                            figs.append((target, yb[teb], pt, pu))
                for rn, (yt, yp) in runs.items():
                    rows.append({"target": target, "features": vname, "run": rn, "seed": seed,
                                 **metrics(yt, yp, target)})  # fmt: skip
            logger.info("T5 %s %s done", target, vname)
    res = pd.DataFrame(rows)
    keys = ["target", "features", "run"]
    summary = res.drop(columns="seed").groupby(keys).mean().reset_index()
    rep.section(
        "How to read this",
        "Bias: median of predicted - true; NMAD: the typical scatter (1.4826 x median absolute "
        "deviation); for redshift both use (predicted - true) / (1 + z), and `outliers` is the "
        "share with |dz| / (1 + z) > 0.15. `transfer_*`: trained on elynx, tested on ELAsTiCC's "
        "held-out objects; `upper_*`: trained and tested on ELAsTiCC; `mean`: always predicting "
        "the training mean. Means over seeds. Units: days (tpeak), magnitudes (peakmag_r). Each "
        "class is used only inside the redshift range both simulations cover; the host photo-z "
        "is left out when estimating redshift.",
    )
    rep.section("Results (mean over seeds)")
    rep.table(summary.set_index("target"))
    bdf = pd.DataFrame(binned)
    if not bdf.empty:
        rep.section("By true redshift and by peak S/N (first seed, light-curve features)")
        sel = bdf[bdf["features"] == "lc"]
        rep.table(sel.set_index("target").drop(columns="features"))
    for target, yt, pt, pu in figs:
        fig, axes = plt.subplots(1, 2, figsize=(9, 4.2), sharex=True, sharey=True)
        lo, hi = np.nanpercentile(yt, [0.5, 99.5])
        for ax, p, title in (
            (axes[0], pt, "trained on elynx"),
            (axes[1], pu, "trained on ELAsTiCC"),
        ):
            ax.hexbin(yt, p, gridsize=50, extent=(lo, hi, lo, hi), mincnt=1, bins="log",
                      cmap="Blues")  # fmt: skip
            ax.plot([lo, hi], [lo, hi], color="0.3", lw=1)
            ax.set_title(title)
            ax.set_xlabel(f"true {target}")
        axes[0].set_ylabel(f"predicted {target}")
        fig.tight_layout()
        rep.figure(
            fig, f"pred_{target}", f"{target}: predicted against true, ELAsTiCC test objects"
        )
        plt.close(fig)
    rep.add_numbers("runs", rows)
    rep.add_numbers("binned", binned)
    path = rep.write()
    logger.info("T5 report: %s", path)
    return path
