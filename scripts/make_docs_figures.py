"""Make the example figures of the docs' Introduction page (docs/_static/intro/).

Usage::

    python scripts/make_docs_figures.py $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03 [--out docs/_static/intro]

Needs a dataset with made-up surveys (sets A and B) and host images (``elynx add-host-images``
and ``elynx add-real-host-images --source legacysurveys``), like ELYNX_TRAIN_03. Only reads the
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

REAL = ["LSST", "ZTF", "PS1", "DECAM", "ROMAN", "EUCLID", "JWST", "SWIFT"]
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


def filters(ds: Path, out: Path) -> None:
    """Filter curves of the real surveys and of a few made-up surveys (sets A and B)."""
    from elynx_data.surveycard import SurveyCard

    fig = Figure(figsize=(9, 5.2))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    for k, s in enumerate(REAL):
        card = SurveyCard.load(s)
        for b in card.bands:
            c = card.curves.get(b)
            if c is None or not len(c):
                continue
            w, t = np.asarray(c)[:, 0], np.asarray(c)[:, 1]
            ax1.plot(
                w / 1e4,
                t / t.max(),
                color=f"C{k}",
                lw=0.9,
                label=s if b == card.bands[0] else None,
            )
    ax1.set_ylabel("throughput\n(each band scaled to 1)")
    ax1.set_title("Real surveys", fontsize=9)
    ax1.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    for k, s in enumerate(["MUA001", "MUA002", "MUB001", "MUB002", "MUB003"]):
        card = SurveyCard.load(ds / "A_CARDS" / f"{s}.yaml")
        for b in card.bands:
            c = np.asarray(card.curves[b])
            ax2.plot(
                c[:, 0] / 1e4,
                c[:, 1] / c[:, 1].max(),
                color=f"C{k}",
                lw=0.9,
                label=s if b == card.bands[0] else None,
            )
    ax2.set_title(
        "Five of the 80 made-up surveys (MUA: set A, smooth shapes; MUB: set B, lopsided "
        "and real-like)",
        fontsize=9,
    )
    ax2.set_ylabel("throughput\n(each band scaled to 1)")
    ax2.set_xlabel("wavelength [micron]")
    ax2.set_xscale("log")
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    ax2.xaxis.set_major_locator(FixedLocator([0.2, 0.3, 0.5, 1, 2, 3, 5]))
    ax2.xaxis.set_major_formatter(ScalarFormatter())
    ax2.xaxis.set_minor_formatter(NullFormatter())
    ax2.legend(fontsize=7, frameon=False, loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    fig.savefig(out / "filters.png", dpi=110)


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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dataset", type=Path)
    ap.add_argument("--out", type=Path, default=Path("docs/_static/intro"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    print("light curve: SNID", light_curve(a.dataset, a.out))
    filters(a.dataset, a.out)
    hosts(a.dataset, a.out)
    classes(a.dataset, a.out)
    print("written to", a.out)


if __name__ == "__main__":
    main()
