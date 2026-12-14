"""T1 (issue #40): compare elynx and ELAsTiCC distributions, class by class.

For each shared class (and each broad group) and each quantity in :data:`QUANTITIES`: counts,
the share of missing values, medians and 16-84% ranges on both sides, the Kolmogorov-Smirnov
statistic, and the Wasserstein distance divided by the pooled 16-84% range (``dist``). ``dist`` has
no units, so differences can be ranked across quantities: 0 means the same distribution, 1 a shift
by about the width of the pooled distribution. Rank by ``dist``, not by p-values: with thousands of
objects almost any difference is "significant".
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from .classes import BenchClassMap
from .report import Report

logger = logging.getLogger(__name__)

ZP = 27.5  # FLUXCAL zero point: mag = 27.5 - 2.5 log10(FLUXCAL)
BANDS = ("u", "g", "r", "i", "z", "y")

#: quantity -> plain-language label
QUANTITIES: dict[str, str] = {
    "SIM_REDSHIFT_CMB": "true redshift",
    **{f"peakmag_{b}": f"peak magnitude, {b}" for b in BANDS},
    **{f"rise_{b}": f"rise time to peak (d), {b}" for b in "gri"},
    **{f"decline_{b}": f"decline to half peak (d), {b}" for b in "gri"},
    "duration": "first to last detection (d)",
    "ndet": "detections",
    "samenight": "share of gaps < 0.5 d (same night)",
    "gap_night": "median gap between nights (d)",
    "g_r": "g - r at peak",
    "r_i": "r - i at peak",
    "i_z": "i - z at peak",
    "logsnr_r": "log10 peak S/N, r",
    "logsnr_i": "log10 peak S/N, i",
    "HOSTGAL_MAG_r": "host magnitude, r",
    "HOSTGAL_SNSEP": "host separation (arcsec)",
    "HOSTGAL_DDLR": "host distance in DLR units",
    "HOSTGAL_LOGMASS": "host log10 stellar mass",
}
MIN_N = 20  # fewer objects than this on a side: no statistics


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Add the derived quantities and turn SNANA's "no value" codes into NaN.

    Parameters
    ----------
    df : DataFrame
        A T0 feature file.

    Returns
    -------
    DataFrame
        A copy with ``peakmag_<b>``, ``logsnr_<b>`` and cleaned host columns.
    """
    df = df.copy()
    for b in BANDS:
        if f"peak_{b}" in df:
            df[f"peakmag_{b}"] = ZP - 2.5 * df[f"peak_{b}"]
        if f"snr_{b}" in df:
            snr = df[f"snr_{b}"].to_numpy(float)
            df[f"logsnr_{b}"] = np.where(snr > 0, np.log10(np.where(snr > 0, snr, 1.0)), np.nan)
    for c in ("HOSTGAL_MAG_r", "HOSTGAL_MAG_i"):
        if c in df:
            df[c] = df[c].where((df[c] > 0) & (df[c] < 90))
    for c in ("HOSTGAL_SNSEP", "HOSTGAL_DDLR", "HOSTGAL_LOGMASS"):
        if c in df:
            df[c] = df[c].where(df[c] >= 0)
    return df


def compare_samples(a: np.ndarray, b: np.ndarray) -> dict[str, float]:
    """Statistics comparing two samples (NaNs are dropped and counted).

    Parameters
    ----------
    a, b : ndarray
        elynx and ELAsTiCC values.

    Returns
    -------
    dict
        ``n_a``, ``n_b``, ``nan_a``, ``nan_b`` (shares missing), ``med_a``, ``med_b``,
        ``p16_a``, ``p84_a``, ``p16_b``, ``p84_b``, ``ks`` and ``dist`` (NaN when a side has
        fewer than :data:`MIN_N` values).
    """
    from scipy.stats import ks_2samp, wasserstein_distance

    a, b = np.asarray(a, float), np.asarray(b, float)
    out: dict[str, float] = {
        "nan_a": float(np.isnan(a).mean()) if len(a) else np.nan,
        "nan_b": float(np.isnan(b).mean()) if len(b) else np.nan,
    }
    a, b = a[np.isfinite(a)], b[np.isfinite(b)]
    out["n_a"], out["n_b"] = float(len(a)), float(len(b))
    for k in ("med_a", "med_b", "p16_a", "p84_a", "p16_b", "p84_b", "ks", "dist"):
        out[k] = np.nan
    for side, x in (("a", a), ("b", b)):
        if len(x):
            out[f"p16_{side}"], out[f"med_{side}"], out[f"p84_{side}"] = (
                float(v) for v in np.percentile(x, [16, 50, 84])
            )
    if len(a) >= MIN_N and len(b) >= MIN_N:
        out["ks"] = float(ks_2samp(a, b).statistic)
        lo, hi = np.percentile(np.r_[a, b], [16, 84])
        width = hi - lo
        if width <= 0:  # (nearly) constant quantity, e.g. a count: use the full range
            width = float(np.ptp(np.r_[a, b])) or 1.0
        out["dist"] = float(wasserstein_distance(a, b) / width)
    return out


def comparison_table(
    a: pd.DataFrame, b: pd.DataFrame, by_a: pd.Series, by_b: pd.Series
) -> pd.DataFrame:
    """Statistics for every class and quantity.

    Parameters
    ----------
    a, b : DataFrame
        elynx and ELAsTiCC rows (after :func:`derive`).
    by_a, by_b : Series
        The class (or group) of each row; empty strings are skipped.

    Returns
    -------
    DataFrame
        One row per (class, quantity) with the columns of :func:`compare_samples`.
    """
    rows = []
    for cls in sorted(set(by_a.unique()) & set(by_b.unique()) - {""}):
        xa, xb = a[by_a.to_numpy() == cls], b[by_b.to_numpy() == cls]
        for q in QUANTITIES:
            if q in xa and q in xb:
                rows.append({"class": cls, "quantity": q, **compare_samples(xa[q], xb[q])})
    return pd.DataFrame(rows)


def _hist_figure(xa: pd.DataFrame, xb: pd.DataFrame, title: str):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    qs = [q for q in QUANTITIES if q in xa and q in xb]
    ncol = 5
    nrow = -(-len(qs) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.2 * ncol, 2.4 * nrow))
    for ax, q in zip(axes.flat, qs, strict=False):
        va = xa[q].to_numpy(float)
        vb = xb[q].to_numpy(float)
        va, vb = va[np.isfinite(va)], vb[np.isfinite(vb)]
        both = np.r_[va, vb]
        if len(both) == 0:
            ax.set_visible(False)
            continue
        lo, hi = np.percentile(both, [1, 99])
        if hi <= lo:
            lo, hi = both.min() - 0.5, both.max() + 0.5
        bins = np.linspace(lo, hi, 31)
        ax.hist(va, bins=bins, density=True, histtype="step", lw=2, color="#2f6db5", label="elynx")
        ax.hist(
            vb, bins=bins, density=True, histtype="step", lw=2, color="#d9822b", label="ELAsTiCC"
        )
        ax.set_title(QUANTITIES[q], fontsize=9)
        ax.tick_params(labelsize=8)
        ax.set_yticks([])
    for ax in list(axes.flat)[len(qs) :]:
        ax.set_visible(False)
    axes.flat[0].legend(fontsize=8, frameon=False)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    return fig


def run_compare(cfg: dict, paths: dict[str, str], cmap: BenchClassMap | None = None) -> Path:
    """Run T1 and write its report to ``<run_dir>/T1``.

    Parameters
    ----------
    cfg : dict
        Run settings.
    paths : dict
        Feature files, from :func:`~elynx_data.benchmarks.run_features.run_features`.
    cmap : BenchClassMap, optional

    Returns
    -------
    Path
        The report file.
    """
    import matplotlib.pyplot as plt

    cmap = cmap or BenchClassMap.load(cfg.get("class_map"))
    a = derive(pd.read_parquet(paths["elynx"]))
    b = derive(pd.read_parquet(paths["elasticc"]))
    b_shared = b["MODEL"].map(cmap.elasticc_to_elynx()).fillna("")
    by_class = comparison_table(a, b, a["SHARED"], b_shared)
    by_group = comparison_table(a, b, a["GROUP"], b["GROUP"])
    rep = Report(Path(cfg["run_dir"]) / "T1", "T1: elynx vs ELAsTiCC distributions", cfg)
    rep.section(
        "How to read this",
        "For each class and quantity, `dist` is the Wasserstein distance between the elynx and "
        "ELAsTiCC values divided by the pooled 16-84% range: 0 means the same distribution, 1 a "
        "shift of about the width of the distribution. `ks` is the Kolmogorov-Smirnov statistic "
        "(largest gap between the cumulative distributions). `nan` columns are the shares of "
        "objects without the value (for example no half-peak point after the peak). Shared "
        "classes are made with the same model on both sides, so differences come from the "
        "survey, cadence, noise, hosts and selection. For narrow or whole-number quantities "
        "(the cadence measures, detections) a small shift can give a large `dist`: read those "
        "rows together with the medians.",
    )
    for title, tab in (("Shared classes", by_class), ("Groups", by_group)):
        if tab.empty:
            continue
        rep.section(f"{title}: the largest differences")
        top = tab.dropna(subset=["dist"]).sort_values("dist", ascending=False).head(25)
        rep.table(
            top.set_index("class")[
                ["quantity", "dist", "ks", "med_a", "med_b", "n_a", "n_b"]
            ].rename(columns={"med_a": "median elynx", "med_b": "median ELAsTiCC"})
        )
        rep.section(f"{title}: median distance per quantity (over classes)")
        rep.table(
            tab.groupby("quantity")["dist"]
            .median()
            .sort_values(ascending=False)
            .to_frame("median dist")
        )
    rep.section("Per shared class")
    for cls in sorted(by_class["class"].unique()) if not by_class.empty else []:
        rep.section(cls)
        t = by_class[by_class["class"] == cls].set_index("quantity")
        rep.table(t[["dist", "ks", "med_a", "med_b", "nan_a", "nan_b", "n_a", "n_b"]])
        fig = _hist_figure(
            a[a["SHARED"] == cls], b[b_shared.to_numpy() == cls], f"{cls}: elynx vs ELAsTiCC"
        )
        rep.figure(fig, f"class_{cls.replace('+', 'p')}", f"{cls}: distributions (same area)")
        plt.close(fig)
    rep.add_numbers("by_class", by_class.to_dict(orient="records"))
    rep.add_numbers("by_group", by_group.to_dict(orient="records"))
    path = rep.write()
    logger.info("T1 report: %s", path)
    return path
