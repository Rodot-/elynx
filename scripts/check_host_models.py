"""Compare the hosts each class gets, with and without per-class host models (docs/hosts.md).

Usage:
    python scripts/check_host_models.py NEW_DATASET [OLD_DATASET] [--out figure.png]
                                        [--classes A B ...]

Prints, for each class: the number of objects, median log stellar mass, median log sSFR, the
fraction of hosts below log sSFR = -11.5 (passive), median metallicity, the median offset in host
half-light radii, and the hostless fraction. With --out, also draws the hosts in mass and sSFR for
both datasets, one panel per class.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from elynx.hosts import mannucci_metallicity

COLS = [
    "SIM_TYPE_NAME",
    "HOSTGAL_LOGMASS",
    "HOSTGAL_LOGSFR",
    "HOSTGAL_DDLR",
    "HOSTGAL_SNSEP",
    "SIM_HOSTLESS",
    "SIM_HOST_LOGMASS",
    "SIM_HOST_LOGSSFR",
    "SIM_HOST_LOGOH",
    "SIM_HOST_RE_PLACE",
]


def read_heads(root: Path, classes: list[str] | None) -> pd.DataFrame:
    """All HEAD tables of a dataset, with the host columns that exist."""
    parts = []
    for f in sorted(root.glob("*/parquet/*_HEAD.parquet")):
        import pyarrow.parquet as pq

        names = pq.read_schema(f).names
        df = pq.read_table(f, columns=[c for c in COLS if c in names]).to_pandas()
        if classes and df["SIM_TYPE_NAME"].iloc[0] not in classes:
            continue
        parts.append(df)
    if not parts:
        raise SystemExit(f"No HEAD tables in {root}")
    h = pd.concat(parts, ignore_index=True)
    if "SIM_HOST_LOGMASS" not in h:  # old datasets: the reported host is the true host
        ok = h["HOSTGAL_LOGMASS"] > -100
        h["SIM_HOST_LOGMASS"] = h["HOSTGAL_LOGMASS"].where(ok)
        h["SIM_HOST_LOGSSFR"] = (h["HOSTGAL_LOGSFR"] - h["HOSTGAL_LOGMASS"]).where(ok)
        h["SIM_HOST_LOGOH"] = mannucci_metallicity(h["SIM_HOST_LOGMASS"], h["HOSTGAL_LOGSFR"])
        h["SIM_HOSTLESS"] = 0
    for c in ("SIM_HOST_LOGMASS", "SIM_HOST_LOGSSFR", "SIM_HOST_LOGOH"):
        h[c] = h[c].where(h[c] > -100)
    return h


def summary(h: pd.DataFrame) -> pd.DataFrame:
    """One row per class."""
    rows = []
    for name, g in h.groupby("SIM_TYPE_NAME"):
        kept = g[g["SIM_HOSTLESS"] == 0]
        if "SIM_HOST_RE_PLACE" in g:  # offset in the radius it was drawn with
            off = kept["HOSTGAL_SNSEP"] / kept["SIM_HOST_RE_PLACE"]
        else:
            off = kept["HOSTGAL_DDLR"]
        rows.append(
            {
                "class": name,
                "n": len(g),
                "logM": g["SIM_HOST_LOGMASS"].median(),
                "logsSFR": g["SIM_HOST_LOGSSFR"].median(),
                "passive": (g["SIM_HOST_LOGSSFR"] < -11.5).mean(),
                "12+log(O/H)": g["SIM_HOST_LOGOH"].median(),
                "offset/r_e": off[off > 0].median(),
                "hostless": g["SIM_HOSTLESS"].mean(),
            }
        )
    return pd.DataFrame(rows).set_index("class").round(3)


def figure(new: pd.DataFrame, old: pd.DataFrame | None, out: Path) -> None:
    """Hosts in log mass and log sSFR, one panel per class."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    names = sorted(new["SIM_TYPE_NAME"].unique())
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(
        nrow, ncol, figsize=(3.2 * ncol, 2.8 * nrow), sharex=True, sharey=True
    )
    for ax, name in zip(np.ravel(axes), names, strict=False):
        if old is not None:
            o = old[old["SIM_TYPE_NAME"] == name]
            ax.scatter(o["SIM_HOST_LOGMASS"], o["SIM_HOST_LOGSSFR"], s=3, c="0.75", label="before")
        g = new[new["SIM_TYPE_NAME"] == name]
        ax.scatter(g["SIM_HOST_LOGMASS"], g["SIM_HOST_LOGSSFR"], s=4, c="C0", label="host model")
        ax.axhline(-11.5, color="0.4", lw=0.7, ls="--")
        ax.set_title(name, fontsize=9)
    for ax in np.ravel(axes)[len(names) :]:
        ax.axis("off")
    for ax in np.ravel(axes)[::ncol]:
        ax.set_ylabel("log sSFR [1/yr]")
    for ax in np.ravel(axes)[-ncol:]:
        ax.set_xlabel("log stellar mass")
    np.ravel(axes)[0].legend(fontsize=7, markerscale=3)
    np.ravel(axes)[0].set_xlim(7, 12)
    np.ravel(axes)[0].set_ylim(-13, -7)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    print(f"wrote {out}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("new", type=Path)
    p.add_argument("old", type=Path, nargs="?")
    p.add_argument("--out", type=Path)
    p.add_argument("--classes", nargs="*")
    a = p.parse_args()
    new = read_heads(a.new, a.classes)
    names = sorted(new["SIM_TYPE_NAME"].unique())
    old = read_heads(a.old, names) if a.old else None
    pd.set_option("display.width", 160)
    print("With host models:")
    print(summary(new).to_string())
    if old is not None:
        print("\nBefore:")
        print(summary(old).to_string())
    if a.out:
        figure(new, old, a.out)


if __name__ == "__main__":
    main()
