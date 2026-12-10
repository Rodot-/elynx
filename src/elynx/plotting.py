"""Quick-look plotting of generated light curves."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from matplotlib.figure import Figure  # no pyplot: importing this module leaves the backend alone

SURVEY_ORDER = ["LSST", "ZTF", "PS1", "ROMAN"]


def load_object(
    model_dir: str | Path, snid: str | None = None
) -> tuple[pd.Series, pd.DataFrame, pd.DataFrame | None]:
    """Read one object of a model folder (Parquet files).

    Parameters
    ----------
    model_dir : str or Path
        Model folder of a dataset.
    snid : str, optional
        Default: the first object.

    Returns
    -------
    head : pandas.Series
    phot : pandas.DataFrame
    grid : pandas.DataFrame or None
        The TRUEGRID rows in long format.
    """
    pdir = Path(model_dir) / "parquet"
    for head_file in sorted(pdir.glob("*_HEAD.parquet")):
        head = pd.read_parquet(head_file)
        if snid is None:
            snid = str(head["SNID"].iloc[0])
        if (head["SNID"].astype(str) == str(snid)).any():
            stem = head_file.name.replace("_HEAD.parquet", "")
            phot = pd.read_parquet(
                pdir / f"{stem}_PHOT.parquet", filters=[("SNID", "==", str(snid))]
            )
            gfile = pdir / f"{stem}_TRUEGRID.parquet"
            grid = (
                pd.read_parquet(gfile, filters=[("SNID", "==", str(snid))])
                if gfile.exists()
                else None
            )
            if grid is not None:
                from elynx.io import expand_grid

                grid = expand_grid(grid)
            return head[head["SNID"].astype(str) == str(snid)].iloc[0], phot, grid
    raise KeyError(f"SNID {snid} not found in {model_dir}")


def plot_object(
    model_dir: str | Path, snid: str | None = None, out: str | Path | None = None
) -> Path:
    """Plot an object's light curve in every survey, with the noiseless curve (``elynx plot``).

    Parameters
    ----------
    model_dir : str or Path
        Model folder of a dataset.
    snid : str, optional
        Default: the first object.
    out : str or Path, optional
        PNG file to write (default: ``<model_dir>/plots/<SNID>.png``).

    Returns
    -------
    Path
        The file written.
    """
    h, phot, grid = load_object(model_dir, snid)
    surveys = [
        s
        for s in SURVEY_ORDER
        if s in set(phot["SURVEY"]) | (set(grid["SURVEY"]) if grid is not None else set())
    ]
    fig = Figure(figsize=(9, 2.6 * len(surveys)))
    axes = fig.subplots(len(surveys), 1, sharex=True, squeeze=False)
    for ax, s in zip(axes[:, 0], surveys, strict=True):
        p = phot[phot["SURVEY"] == s]
        bands = sorted(
            set(p["BAND"])
            | (set(grid.loc[grid["SURVEY"] == s, "BAND"]) if grid is not None else set())
        )
        for k, b in enumerate(bands):
            col = f"C{k}"
            if grid is not None:
                g = grid[(grid["SURVEY"] == s) & (grid["BAND"] == b)]
                ax.plot(g["MJD"], g["SIM_FLUXCAL_TRUE"], "-", color=col, lw=1, alpha=0.7)
            pb = p[p["BAND"] == b]
            det = (pb["PHOTFLAG"] & 4096) > 0
            ax.errorbar(
                pb["MJD"],
                pb["FLUXCAL"],
                pb["FLUXCALERR"],
                fmt="o",
                ms=3,
                color=col,
                mfc="none",
                label=b,
            )
            ax.plot(pb.loc[det, "MJD"], pb.loc[det, "FLUXCAL"], "o", ms=3, color=col)
        ax.axhline(0, color="k", lw=0.5)
        ax.set_ylabel(f"{s}\nFLUXCAL")
        ax.legend(fontsize=7, ncol=6, loc="upper right")
    axes[-1, 0].set_xlabel("MJD (reference survey time axis)")
    fig.suptitle(
        f"{h['SIM_TYPE_NAME']}  SNID {h['SNID']}  z={h['SIM_REDSHIFT_CMB']:.3f}  (filled "
        f"= detection, line = true flux)"
    )
    fig.tight_layout()
    out = Path(out) if out else Path(model_dir) / "plots" / f"{h['SNID']}.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=110)
    return out
