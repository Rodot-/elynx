"""Make the example figures of the docs' Introduction page and the README (docs/_static/intro/).

Usage::

    python scripts/make_docs_figures.py $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev \
        [--out docs/_static/intro]

Needs a dataset with made-up surveys (sets A and B) and host images (``elynx add-host-images``
and ``elynx add-real-host-images --source legacysurveys``), like ELYNX_TRAIN_03_dev. Only reads the
dataset.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.figure import Figure

import elynx  # noqa: F401  (sets the cache folders before other packages load)
from elynx.io import expand_grid

REAL = [
    "LSST",
    "ZTF",
    "PS1",
    "DECAM",
    "ATLAS",
    "SKYMAPPER",
    "BLACKGEM",
    "ROMAN",
    "EUCLID",
    "JWST",
    "SWIFT",
]
BAND_COLORS = {
    "u": "#6a3d9a",
    "g": "#1f78b4",
    "r": "#33a02c",
    "i": "#e6ab02",
    "z": "#e31a1c",
    "y": "#8c510a",
}


def _color(band: str, k: int) -> str:
    return BAND_COLORS.get(band.lower()[-1:], f"C{k % 10}")


def light_curve(ds: Path, out: Path, cls: str = "SNIa-Hsiao") -> str:
    """One object seen by several real surveys and one made-up survey, with its noiseless curve."""
    pdir = ds / f"{ds.name}_{cls}" / "parquet"
    stem = sorted(pdir.glob("*_HEAD.parquet"))[0].name.replace("_HEAD.parquet", "")
    head = pd.read_parquet(pdir / f"{stem}_HEAD.parquet")
    ok = (head["NDET_LSST"] >= 8) & (head["NDET_ZTF"] >= 4) & (head["NDET_PS1"] >= 3)
    h = head[ok].sort_values("SIM_REDSHIFT_CMB").iloc[0]
    snid = str(h["SNID"])
    phot = pd.read_parquet(pdir / f"{stem}_PHOT.parquet", filters=[("SNID", "==", snid)])
    grid = expand_grid(
        pd.read_parquet(pdir / f"{stem}_TRUEGRID.parquet", filters=[("SNID", "==", snid)])
    )
    t0 = float(h["SIM_PEAKMJD"])
    made_up = phot[phot["SURVEY"].str.startswith("MU") & phot["MJD"].between(t0 - 30, t0 + 100)]
    sat = made_up.groupby("SURVEY")["PHOTFLAG"].apply(lambda f: ((f & 1024) > 0).any())
    made_up = made_up[
        made_up["SURVEY"].isin(sat[~sat].index)
    ]  # a made-up survey with no saturation
    mu = made_up.groupby("SURVEY").size().idxmax() if len(made_up) else None
    phot = phot[(phot["PHOTFLAG"] & 1024) == 0]
    panels = ["LSST", "ZTF", "PS1"] + ([mu] if mu else [])
    fig = Figure(figsize=(8, 1.9 * len(panels)))
    axes = fig.subplots(len(panels), 1, sharex=True)
    for ax, s in zip(axes, panels, strict=True):
        p = phot[(phot["SURVEY"] == s) & (phot["MJD"].between(t0 - 30, t0 + 100))]
        order = "ugrizyY"
        for k, b in enumerate(sorted(set(p["BAND"]), key=lambda x: (order.find(x[-1:]), x))):
            c = _color(b, k)
            g = grid[(grid["SURVEY"] == s) & (grid["BAND"] == b)]
            g = g[g["MJD"].between(t0 - 30, t0 + 100)]
            if len(g):
                ax.plot(g["MJD"] - t0, g["SIM_FLUXCAL_TRUE"], "-", color=c, lw=1, alpha=0.6)
            pb = p[p["BAND"] == b]
            ax.errorbar(
                pb["MJD"] - t0,
                pb["FLUXCAL"],
                pb["FLUXCALERR"],
                fmt="o",
                ms=3,
                color=c,
                label=b,
                elinewidth=0.8,
            )
        ax.axhline(0, color="k", lw=0.5)
        name = f"{s} (made-up)" if s.startswith("MU") else s
        ax.set_ylabel(f"{name}\nflux")
        ax.legend(fontsize=7, ncol=8, loc="upper right", frameon=False)
    axes[-1].set_xlabel("days from peak")
    fig.suptitle(
        f"One simulated {cls} (z = {h['SIM_REDSHIFT_CMB']:.3f}) seen by four surveys; "
        "points = observations, lines = noiseless flux",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "light_curve.png", dpi=110)
    return snid


def _pivot_um(curve: np.ndarray) -> float:
    w, t = curve[:, 0], curve[:, 1]
    return float(np.sqrt(np.trapezoid(w * t, w) / np.trapezoid(t / w, w)) / 1e4)


def _wave_color(um: float, lo: float, hi: float) -> tuple:
    """A colour for a wavelength: blue (``lo`` micron) to red (``hi``), on a log scale."""
    from matplotlib import colormaps

    x = 0.5 if hi <= lo else (np.log10(um) - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return colormaps["turbo"](0.08 + 0.84 * float(np.clip(x, 0, 1)))


def _filter_grid(cards: list, title: str, path: Path) -> None:
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    ncol = 2
    nrow = (len(cards) + ncol - 1) // ncol
    fig = Figure(figsize=(9, 1.55 * nrow + 0.6))
    axes = fig.subplots(nrow, ncol, sharex=True, sharey=True, squeeze=False)
    for ax, (name, card) in zip(axes.flat, cards, strict=False):
        curves = [
            np.asarray(card.curves[b], float) for b in card.bands if len(card.curves.get(b, []))
        ]
        piv = [_pivot_um(c) for c in curves]
        for c, pv in zip(curves, piv, strict=True):
            col = _wave_color(pv, min(piv), max(piv))
            ax.plot(c[:, 0] / 1e4, c[:, 1] / c[:, 1].max(), color=col, lw=1)
        ax.text(
            0.01,
            0.92,
            f"{name}  ({len(card.bands)} bands)",
            transform=ax.transAxes,
            fontsize=8,
            va="top",
        )
        ax.set_xscale("log")
        ax.set_ylim(0, 1.4)
    for ax in axes.flat[len(cards) :]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.xaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 1, 2, 3, 5]))
        ax.xaxis.set_major_formatter(ScalarFormatter())
        ax.xaxis.set_minor_formatter(NullFormatter())
        ax.set_xlabel("wavelength [micron]")
    for ax in axes[:, 0]:
        ax.set_ylabel("throughput", fontsize=8)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)


def filters(ds: Path, out: Path) -> None:
    """Filter curves, one panel per survey: the real surveys, and eight made-up ones."""
    from elynx_data.surveycard import SurveyCard

    real = [(s, SurveyCard.load(s)) for s in REAL]
    _filter_grid(
        real,
        "Filter curves of the real surveys (each band scaled to a peak of 1)",
        out / "filters_real.png",
    )
    mu = ["MUA001", "MUA002", "MUA003", "MUA004", "MUB001", "MUB002", "MUB003", "MUB004"]
    made_up = [(s, SurveyCard.load(ds / "A_CARDS" / f"{s}.yaml")) for s in mu]
    _filter_grid(
        made_up,
        "Filter curves of eight of the 80 made-up surveys (MUA: set A, smooth shapes; "
        "MUB: set B, lopsided and real-like)",
        out / "filters_madeup.png",
    )


def joint(
    ds: Path, out: Path, cls: str, snid: str, surveys: list[str], name: str, days: float = 400
) -> None:
    """One object's photometry from two surveys on one time axis (joint photometry)."""
    from elynx_data.surveycard import SurveyCard

    pdir = ds / f"{ds.name}_{cls}" / "parquet"
    for hf in sorted(pdir.glob("*_HEAD.parquet")):
        head = pd.read_parquet(hf)
        if (head["SNID"].astype(str) == snid).any():
            break
    h = head[head["SNID"].astype(str) == snid].iloc[0]
    stem = hf.name.replace("_HEAD.parquet", "")
    phot = pd.read_parquet(pdir / f"{stem}_PHOT.parquet", filters=[("SNID", "==", snid)])
    grid = expand_grid(
        pd.read_parquet(pdir / f"{stem}_TRUEGRID.parquet", filters=[("SNID", "==", snid)])
    )
    phot = phot[phot["SURVEY"].isin(surveys) & ((phot["PHOTFLAG"] & 1024) == 0)]
    det = phot[(phot["PHOTFLAG"] & 4096) > 0]
    t0 = float(h["SIM_PEAKMJD"])
    lo = min(det["MJD"].min() - 30, t0 - 30)
    hi = min(max(det["MJD"].max() + 30, t0 + 60), t0 + days)
    phot = phot[phot["MJD"].between(lo, hi)]
    markers = ["o", "s", "^", "D"]
    piv = {
        (s, b): _pivot_um(np.asarray(SurveyCard.load(s).curves[b], float))
        for s in surveys
        for b in set(phot.loc[phot["SURVEY"] == s, "BAND"])
    }
    plo, phi = min(piv.values()), max(piv.values())
    fig = Figure(figsize=(9, 4))
    ax = fig.subplots()
    for m, s in zip(markers, surveys, strict=False):
        p = phot[phot["SURVEY"] == s]
        for b in sorted(set(p["BAND"]), key=lambda b: piv[(s, b)]):
            col = _wave_color(piv[(s, b)], plo, phi)
            g = grid[(grid["SURVEY"] == s) & (grid["BAND"] == b) & grid["MJD"].between(lo, hi)]
            ax.plot(g["MJD"] - t0, g["SIM_FLUXCAL_TRUE"], "-", color=col, lw=0.8, alpha=0.5)
            pb = p[p["BAND"] == b]
            ax.errorbar(
                pb["MJD"] - t0,
                pb["FLUXCAL"],
                pb["FLUXCALERR"],
                fmt=m,
                ms=3.5,
                color=col,
                mfc="none" if m != "o" else col,
                elinewidth=0.7,
                label=f"{s} {b}",
            )
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xlabel("days from peak (observer frame)")
    ax.set_ylabel("flux (FLUXCAL, same zero point for every survey)")
    ax.legend(
        fontsize=7,
        frameon=False,
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        ncol=1 if len(ax.get_legend_handles_labels()[1]) <= 14 else 2,
    )
    ax.set_title(
        f"One simulated {cls} at z = {h['SIM_REDSHIFT_CMB']:.2f}, seen by "
        f"{' and '.join(surveys)} together (marker = survey, colour = wavelength; "
        "lines = noiseless flux)",
        fontsize=8,
    )
    fig.tight_layout()
    fig.savefig(out / f"joint_{name}.png", dpi=110)


def hosts(ds: Path, out: Path, n: int = 4) -> None:
    """Host galaxies: the HST picture, as LSST and Euclid would see it, and the real image."""
    from elynx_data.host_images import HostImages

    himg = HostImages(ds)
    hosts_t = pd.read_parquet(ds / "HOSTIMG" / "hosts.parquet")
    obj = pd.read_parquet(ds / "HOSTIMG" / "objects.parquet")
    good = hosts_t[(hosts_t["MATCH"] == "exact") & (hosts_t["HST_R50"].between(0.8, 2.0))]
    obj = obj[obj["HOST_INDEX"].isin(good.index) & (obj["SCALE"] > 0.7)]
    pick = obj.drop_duplicates("HOST_INDEX").sample(n, random_state=3)
    rows = himg.rows(pick["SNID"].to_numpy())
    gen = __import__("torch").Generator().manual_seed(0)
    lsst = himg.draw(rows, "LSST", bands=["r"], centre="host", generator=gen)
    euclid = himg.draw(rows, "EUCLID", bands=["VIS"], centre="host", generator=gen)
    real = himg.draw_real(rows, "legacysurveys", bands=["r"], centre="host")
    hst = np.load(ds / "HOSTIMG" / "stamps_hst.npy", mmap_mode="r")
    cols = [
        ("HST (COSMOS)", None),
        ("LSST r (simulated)", lsst),
        ("Euclid VIS (simulated)", euclid),
        ("Legacy Surveys r (real)", real),
    ]
    fig = Figure(figsize=(7.2, 1.9 * n))
    axes = fig.subplots(n, len(cols))
    for i in range(n):
        for j, (title, d) in enumerate(cols):
            ax = axes[i, j]
            if d is None:  # the HST cutout sits in a padded square (peak = 1): crop to it
                img = np.asarray(hst[int(pick["HOST_INDEX"].iloc[i])], np.float32)
                r_, c_ = np.nonzero(np.abs(img) > 0.01)
                img = img[r_.min() : r_.max() + 1, c_.min() : c_.max() + 1]
            else:
                img = d["image"][i, 0].cpu().numpy()
            lo, hi = np.median(img), np.percentile(img, 99.7)
            ax.imshow(
                np.arcsinh((img - lo) / max(hi - lo, 1e-9) * 10), origin="lower", cmap="gray_r"
            )
            ax.set_xticks([])
            ax.set_yticks([])
            if i == 0:
                ax.set_title(title, fontsize=8)
    fig.suptitle("Host galaxies of four objects (north up, east right)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "hosts.png", dpi=110)


def classes(ds: Path, out: Path) -> None:
    """Objects per class in the dataset."""
    obj = pd.read_parquet(ds / "HOSTIMG" / "objects.parquet")
    cnt = obj["CLASS"].value_counts().sort_values()
    fig = Figure(figsize=(8, 7))
    ax = fig.subplots()
    ax.barh(cnt.index, cnt.to_numpy(), color="C0")
    ax.set_xscale("log")
    ax.set_xlabel("objects (log scale)")
    ax.tick_params(axis="y", labelsize=7)
    ax.set_title(
        f"{ds.name}: {len(obj):,} objects in {len(cnt)} classes, sized by expected observed rates",
        fontsize=9,
    )
    fig.tight_layout()
    fig.savefig(out / "classes.png", dpi=110)


def overview(ds: Path, out: Path, snid: str = "270010340") -> None:
    """One figure for the README: joint light curve, host images, filter curves, redshifts."""
    import torch
    from elynx_data.host_images import HostImages
    from elynx_data.surveycard import SurveyCard
    from matplotlib.gridspec import GridSpec

    fig = Figure(figsize=(12, 7.4), facecolor="white")
    gs = GridSpec(2, 5, figure=fig, height_ratios=[1.0, 1.0], hspace=0.42, wspace=0.55)

    # (a) one SN Ia seen by LSST and ZTF together
    cls, surveys = "SNIa-SALT3", ["LSST", "ZTF"]
    pdir = ds / f"{ds.name}_{cls}" / "parquet"
    for hf in sorted(pdir.glob("*_HEAD.parquet")):
        head = pd.read_parquet(hf)
        if (head["SNID"].astype(str) == snid).any():
            break
    h = head[head["SNID"].astype(str) == snid].iloc[0]
    stem = hf.name.replace("_HEAD.parquet", "")
    phot = pd.read_parquet(pdir / f"{stem}_PHOT.parquet", filters=[("SNID", "==", snid)])
    grid = expand_grid(
        pd.read_parquet(pdir / f"{stem}_TRUEGRID.parquet", filters=[("SNID", "==", snid)])
    )
    phot = phot[phot["SURVEY"].isin(surveys) & ((phot["PHOTFLAG"] & 1024) == 0)]
    t0 = float(h["SIM_PEAKMJD"])
    lo, hi = t0 - 30, t0 + 120
    phot = phot[phot["MJD"].between(lo, hi)]
    piv = {
        (s, b): _pivot_um(np.asarray(SurveyCard.load(s).curves[b], float))
        for s in surveys
        for b in set(phot.loc[phot["SURVEY"] == s, "BAND"])
    }
    plo, phi = 0.35, 1.0
    ax = fig.add_subplot(gs[0, :3])
    for m, s in zip(["o", "s"], surveys, strict=True):
        p = phot[phot["SURVEY"] == s]
        for b in sorted(set(p["BAND"]), key=lambda b: piv[(s, b)]):
            col = _wave_color(piv[(s, b)], plo, phi)
            g = grid[(grid["SURVEY"] == s) & (grid["BAND"] == b) & grid["MJD"].between(lo, hi)]
            ax.plot(g["MJD"] - t0, g["SIM_FLUXCAL_TRUE"], "-", color=col, lw=1.0, alpha=0.6)
            pb = p[p["BAND"] == b]
            ax.errorbar(
                pb["MJD"] - t0,
                pb["FLUXCAL"],
                pb["FLUXCALERR"],
                fmt=m,
                ms=4,
                color=col,
                mfc=col if m == "o" else "white",
                elinewidth=0.7,
                label=f"{s} {b}",
            )
    ax.axhline(0, color="0.6", lw=0.6)
    ax.set_xlabel("days from peak")
    ax.set_ylabel("flux (one zero point for all surveys)")
    ax.legend(fontsize=7, frameon=False, ncol=2, loc="upper right")
    ax.set_title(
        f"Joint light curves: one SN Ia (z = {h['SIM_REDSHIFT_CMB']:.2f}) seen by "
        "LSST (circles) and ZTF (squares);\nlines = stored noiseless flux",
        fontsize=9,
        loc="left",
    )

    # (b) the same object's host galaxy, simulated for several surveys and real
    himg = HostImages(ds)
    rows = himg.rows(np.array([int(snid)]))
    gen = torch.Generator().manual_seed(0)
    stamps = [
        ("LSST r (sim.)", himg.draw(rows, "LSST", bands=["r"], centre="host", generator=gen)),
        (
            "Euclid VIS (sim.)",
            himg.draw(rows, "EUCLID", bands=["VIS"], centre="host", generator=gen),
        ),
        (
            "Roman F158 (sim.)",
            himg.draw(rows, "ROMAN", bands=["F158"], centre="host", generator=gen),
        ),
        (
            "Legacy Surveys r (real)",
            himg.draw_real(rows, "legacysurveys", bands=["r"], centre="host"),
        ),
    ]
    sub = gs[0, 3:].subgridspec(2, 2, wspace=0.05, hspace=0.25)
    for k, (title, d) in enumerate(stamps):
        a = fig.add_subplot(sub[k // 2, k % 2])
        img = d["image"][0, 0].cpu().numpy()
        lo_, hi_ = np.median(img), np.percentile(img, 99.7)
        a.imshow(
            np.arcsinh((img - lo_) / max(hi_ - lo_, 1e-9) * 10), origin="lower", cmap="gray_r"
        )
        a.set_xticks([])
        a.set_yticks([])
        a.set_title(title, fontsize=8)
        if k == 0:
            a.text(0.0, 1.32, "Its host galaxy", transform=a.transAxes, fontsize=9)

    # (c) filter curves: real surveys and two made-up ones, one row each
    ax = fig.add_subplot(gs[1, :3])
    rows_c = [
        (s, SurveyCard.load(s))
        for s in ["SWIFT", "LSST", "ZTF", "PS1", "BLACKGEM", "ROMAN", "EUCLID", "JWST"]
    ]
    rows_c += [
        (f"{s} (made-up)", SurveyCard.load(ds / "A_CARDS" / f"{s}.yaml"))
        for s in ["MUA001", "MUB002"]
    ]
    for y, (_name, card) in enumerate(reversed(rows_c)):
        for b in card.bands:
            c = np.asarray(card.curves.get(b, []), float)
            if not len(c):
                continue
            col = _wave_color(_pivot_um(c), 0.2, 4.0)
            t = c[:, 1] / c[:, 1].max() * 0.8
            ax.fill_between(c[:, 0] / 1e4, y, y + t, color=col, alpha=0.35, lw=0)
            ax.plot(c[:, 0] / 1e4, y + t, color=col, lw=0.8)
    ax.set_yticks(np.arange(len(rows_c)) + 0.3, [n for n, _ in reversed(rows_c)], fontsize=8)
    ax.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    ax.xaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 1, 2, 3, 5]))
    ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.set_xlim(0.15, 5.5)
    ax.set_xlabel("wavelength [micron]")
    ax.tick_params(axis="y", length=0)
    for sp in ("left", "right", "top"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Filter curves of real and made-up surveys", fontsize=9, loc="left")

    # (d) redshifts of a few classes
    ax = fig.add_subplot(gs[1, 3:])
    pick = [
        ("SNII-NMF", "SN II", "#257de0"),
        ("SNIa-SALT3", "SN Ia", "#f47230"),
        ("TDE", "TDE", "#00b894"),
        ("SLSN-I", "SLSN-I", "#f2a600"),
    ]
    bins = np.linspace(0, 3.5, 36)
    for c, label, col in pick:
        z = pd.concat(
            pd.read_parquet(f, columns=["SIM_REDSHIFT_CMB"])
            for f in (ds / f"{ds.name}_{c}" / "parquet").glob("*_HEAD.parquet")
        )["SIM_REDSHIFT_CMB"].to_numpy()
        hist, _ = np.histogram(z, bins)
        ax.step(bins[:-1], hist / hist.max(), where="post", color=col, lw=2, label=label)
    ax.set_xlabel("redshift")
    ax.set_ylabel("objects (scaled to peak 1)")
    ax.set_ylim(0, 1.15)
    ax.legend(fontsize=8, frameon=False)
    for sp in ("right", "top"):
        ax.spines[sp].set_visible(False)
    ax.set_title("Redshifts follow each class's rate", fontsize=9, loc="left")

    fig.savefig(out / "overview.png", dpi=130, bbox_inches="tight", facecolor="white")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/_static/intro"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print("light curve: SNID", light_curve(a.dataset, a.out))
    filters(a.dataset, a.out)
    joint(a.dataset, a.out, "SNIa-SALT3", "270010340", ["LSST", "ZTF"], "lsst_ztf", days=150)
    joint(a.dataset, a.out, "SLSN-I", "80001134", ["ROMAN", "JWST"], "roman_jwst")
    hosts(a.dataset, a.out)
    classes(a.dataset, a.out)
    overview(a.dataset, a.out)
    print("written to", a.out)


if __name__ == "__main__":
    main()
