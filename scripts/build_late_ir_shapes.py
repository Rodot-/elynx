"""Build the late-phase infrared shapes from public JWST NIRSpec spectra (issue #124).

Each shape is the median, over the epochs listed below, of a supernova's f_nu spectrum divided by
its value at 2.0 micron, in bins of 0.025 micron from 2.0 to 5.1 micron (rest frame; these SNe are
at z < 0.003). ``sed_extension.late_shape`` uses them past 2 micron at late phases.

Data (MAST, public; fetch with astroquery into ``<data>/jwst_sn_spectra/<SN>/``):

- SN Ia: SN 2021aefx, NIRSpec prism, +273 and +390 days after explosion (Kwok et al. 2023,
  ApJL 944, L3; programme 2072).
- Type II: SN 2022acko (+369 d, programme 2122), SN 2023ixf (+253, +374 d, programme 4575) and
  SN 2024ggi (+286, +386 d, programme 6716); G235M + G395M.

Usage::

    python scripts/build_late_ir_shapes.py <data>/jwst_sn_spectra \\
        src/elynx/models/late_ir_shapes.csv
"""

from __future__ import annotations

import glob
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits

#: Explosion dates (MJD) from the discovery papers.
EXPLOSION = {"SN_2021aefx": 59529.3, "SN_2022acko": 59919.0, "SN_2023ixf": 60082.7,
             "SN_2024ggi": 60411.0}  # fmt: skip
#: Which supernovae make which shape, and the epoch range used (days after explosion).
SHAPES = {"Ia": ["SN_2021aefx"], "II": ["SN_2022acko", "SN_2023ixf", "SN_2024ggi"]}
PHASES = (240.0, 400.0)
NORM = (1.95, 2.05)  # micron: the window whose median sets each spectrum's scale
EDGES = np.arange(2.0, 5.1 + 1e-9, 0.025)


def epochs(folder: Path) -> dict[tuple[str, int], tuple[np.ndarray, np.ndarray]]:
    """Every (SN, day) spectrum, gratings joined, sorted by wavelength.

    Parameters
    ----------
    folder : Path
        The ``jwst_sn_spectra`` folder.

    Returns
    -------
    dict
        (SN, days after explosion) -> (wavelength [micron], f_nu [Jy]).
    """
    out: dict[tuple[str, int], tuple[np.ndarray, np.ndarray]] = {}
    for f in sorted(glob.glob(f"{folder}/*/mastDownload/JWST/*/*x1d.fits")):
        sn = Path(f).relative_to(folder).parts[0]
        with fits.open(f) as h:
            day = round(float(h[0].header["EXPSTART"]) - EXPLOSION[sn])
            d = h["EXTRACT1D"].data
            w, fl = np.asarray(d["WAVELENGTH"], float), np.asarray(d["FLUX"], float)
        w0, f0 = out.get((sn, day), (np.array([]), np.array([])))
        out[(sn, day)] = (np.concatenate([w0, w]), np.concatenate([f0, fl]))
    for k, (w, fl) in out.items():
        o = np.argsort(w)
        good = np.isfinite(fl[o]) & (fl[o] > 0)
        out[k] = (w[o][good], fl[o][good])
    return out


def binned(w: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Median of f in each bin of :data:`EDGES` (NaN where empty), scaled to 1 at 2.0 micron.

    Parameters
    ----------
    w, f : ndarray
        Wavelength [micron] and f_nu.

    Returns
    -------
    ndarray
        One value per bin.
    """
    scale = np.median(f[(w >= NORM[0]) & (w <= NORM[1])])
    idx = np.digitize(w, EDGES) - 1
    out = np.full(len(EDGES) - 1, np.nan)
    for i in range(len(out)):
        sel = idx == i
        if sel.sum() >= 2:
            out[i] = np.median(f[sel]) / scale
    return out


def main(folder: str, out_file: str) -> None:
    """Write the shapes as a CSV (wavelength in Angstrom, one column per shape).

    Parameters
    ----------
    folder : str
        The ``jwst_sn_spectra`` folder.
    out_file : str
        The CSV to write.
    """
    ep = epochs(Path(folder))
    mid = 0.5 * (EDGES[1:] + EDGES[:-1])
    cols = {}
    for name, sne in SHAPES.items():
        rows = [binned(w, f) for (sn, day), (w, f) in sorted(ep.items())
                if sn in sne and PHASES[0] <= day <= PHASES[1]]  # fmt: skip
        used = [f"{sn}+{day}" for (sn, day) in sorted(ep) if sn in sne
                and PHASES[0] <= day <= PHASES[1]]  # fmt: skip
        shape = np.nanmedian(np.vstack(rows), axis=0)
        # fill the few empty bins (detector gaps) by interpolation
        ok = np.isfinite(shape)
        cols[name] = np.interp(mid, mid[ok], shape[ok])
        print(f"{name}: {', '.join(used)}")
    with open(out_file, "w") as fh:
        fh.write("# Late-phase (250-400 d) rest f_nu shapes, 1 at 2.0 micron (elynx #124).\n")
        fh.write("# Built by scripts/build_late_ir_shapes.py from public JWST NIRSpec spectra:\n")
        fh.write("# Ia = SN 2021aefx (+273, +390 d); II = SN 2022acko (+369), SN 2023ixf (+253,\n")
        fh.write("# +374), SN 2024ggi (+286, +386 d). Days after explosion.\n")
        fh.write("wave," + ",".join(cols) + "\n")
        for i, w in enumerate(mid):
            fh.write(f"{w * 1e4:.0f}," + ",".join(f"{cols[c][i]:.5g}" for c in cols) + "\n")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
