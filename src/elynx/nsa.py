"""The NASA-Sloan Atlas (NSA v1.0.1; Blanton et al. 2011): nearby galaxies (issue #67).

Used twice:

* as the comparison sample ("galaxies in general") for the GHOST host grids
  (``scripts/build_ghost_grids.py``), and
* as nearby host galaxies (``hosts: {nearby: nsa}``; ``scripts/build_nsa_hosts.py``), since
  COSMOS2020 covers too little sky to hold bright galaxies below z of about 0.1.

The NSA's main sample is the SDSS spectroscopic sample, complete to Petrosian r = 17.77
(extinction-corrected). Fluxes are in nanomaggies (``PETRO_FLUX``, FNugriz); 1 nanomaggy is
3.631 uJy.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import DATA_DIR

#: SDSS spectroscopic limit of the NSA's main sample (Petrosian r, extinction-corrected).
R_LIMIT = 17.77

#: SDSS filters of the NSA fluxes (SVO IDs), in the order of FNugriz columns 2..6.
SDSS_SVO = {
    "u": "SLOAN/SDSS.u",
    "g": "SLOAN/SDSS.g",
    "r": "SLOAN/SDSS.r",
    "i": "SLOAN/SDSS.i",
    "z": "SLOAN/SDSS.z",
}

#: Added to NSAID to make host-library ids that can't clash with COSMOS2020 ids (< 2 million).
ID_OFFSET = 100_000_000

#: NSA file, as written by ``scripts/fetch_ghost.py``.
NSA_FILE = "nsa/nsa_v1_0_1.fits"


def nsa_path() -> Path:
    """Where the NSA file is stored.

    Returns
    -------
    pathlib.Path
        ``$ELYNX_DATA_DIR/nsa/nsa_v1_0_1.fits``.
    """
    return DATA_DIR / NSA_FILE


def load_nsa(
    path: str | Path | None = None, zmin: float = 0.0, zmax: float = 0.15, sys_err: float = 0.05
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    """Read the NSA galaxies in a redshift range, with their ugriz fluxes.

    Parameters
    ----------
    path : str, pathlib.Path or None, default None
        NSA file; None: :func:`nsa_path`.
    zmin, zmax : float, default 0 and 0.15
        Redshift range (``ZDIST``, corrected for peculiar velocities), exclusive.
    sys_err : float, default 0.05
        Fractional error added to every band.

    Returns
    -------
    table : pandas.DataFrame
        ``nsaid``, ``ra``, ``dec``, ``z``, ``r_petro`` (extinction-corrected Petrosian r),
        ``logmass`` (log10 of ``ELPETRO_MASS`` for h = 0.7, solar masses), ``b300``
        (``ELPETRO_B300``), ``th50`` (``ELPETRO_TH50_R``, arcsec), ``ba`` and ``phi``.
    flux, err : numpy.ndarray
        Extinction-corrected Petrosian ugriz fluxes and errors [uJy], shape (n, 5).
    """
    from astropy.io import fits

    with fits.open(path or nsa_path(), memmap=True) as h:
        d = h[1].data
        zd = np.asarray(d["ZDIST"], float)
        keep = (zd > zmin) & (zd < zmax)

        def col(name: str, dtype: type = float) -> np.ndarray:
            return np.asarray(d[name], dtype)[keep]

        nmgy = col("PETRO_FLUX")[:, 2:7]
        ivar = col("PETRO_FLUX_IVAR")[:, 2:7]
        ext = col("EXTINCTION")[:, 2:7]
        mass = col("ELPETRO_MASS")
        table = pd.DataFrame(
            {
                "nsaid": col("NSAID", np.int64),
                "ra": col("RA"),
                "dec": col("DEC"),
                "z": zd[keep],
                "logmass": np.where(
                    mass > 0, np.log10(np.clip(mass, 1e-30, None)) - 2 * np.log10(0.7), np.nan
                ),
                "b300": col("ELPETRO_B300"),
                "th50": col("ELPETRO_TH50_R"),
                "ba": col("ELPETRO_BA"),
                "phi": col("ELPETRO_PHI"),
            }
        )
    flux = nmgy * 3.631 * 10 ** (0.4 * ext)
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.where(ivar > 0, 3.631 * 10 ** (0.4 * ext) / np.sqrt(ivar), np.nan)
        table["r_petro"] = 22.5 - 2.5 * np.log10(np.clip(nmgy[:, 2], 1e-9, None)) - ext[:, 2]
    err = np.sqrt(err**2 + (sys_err * np.abs(flux)) ** 2)
    return table, flux, err


def vmax_weights(
    coef: np.ndarray,
    z: np.ndarray,
    rband_mats: np.ndarray,
    grid: np.ndarray,
    cosmo: object,
    zmin: float,
    zmax: float,
    r_limit: float = R_LIMIT,
) -> np.ndarray:
    """1 / V_max of each galaxy: how many such galaxies there are per unit volume.

    V_max is the comoving volume between ``zmin`` and the redshift where the galaxy (same
    spectrum, moved in distance) would fade to ``r_limit``, capped at ``zmax``.

    Parameters
    ----------
    coef : numpy.ndarray
        Template weights, shape (n, 13).
    z : numpy.ndarray
        Redshifts, shape (n,).
    rband_mats : numpy.ndarray
        r-band flux of each template on ``grid``, shape (len(grid), 13).
    grid : numpy.ndarray
        Redshift grid.
    cosmo : astropy.cosmology.FLRW
        Cosmology.
    zmin, zmax : float
        Redshift range of the sample.
    r_limit : float, default R_LIMIT
        Magnitude limit.

    Returns
    -------
    numpy.ndarray
        1 / V_max [Mpc^-3 over the whole sky]; NaN when V_max is 0.
    """
    sel = (grid >= zmin) & (grid <= zmax)
    zz = grid[sel]
    dl = cosmo.luminosity_distance(zz).value  # type: ignore[attr-defined]
    dl0 = cosmo.luminosity_distance(z).value  # type: ignore[attr-defined]
    f = (
        (coef @ rband_mats[sel].T)
        * ((dl0[:, None] / dl[None, :]) ** 2)
        * ((1 + zz)[None, :] / (1 + z)[:, None])
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 23.9 - 2.5 * np.log10(f)
    seen = m < r_limit
    last = np.where(seen.any(axis=1), seen.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1), -1)
    zlim = np.where(last >= 0, zz[np.clip(last, 0, None)], zmin)
    cv = cosmo.comoving_volume  # type: ignore[attr-defined]
    v = cv(np.clip(zlim, zmin, zmax)).value - cv(zmin).value
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, 1.0 / v, np.nan)


#: Metadata key of the nearby host library (``scripts/build_nsa_hosts.py``).
META_KEY = b"elynx_nsa_hosts"


def library_info(path: str | Path) -> dict:
    """Settings stored with the NSA host library.

    Parameters
    ----------
    path : str or pathlib.Path
        ``nsa_hostlib.parquet``.

    Returns
    -------
    dict
        ``area_deg2`` (NSA sky area), ``cosmos_area_deg2``, ``r_limit``, ``zmax_use`` (below
        this redshift the NSA is used) and how the columns were made.
    """
    import json

    import pyarrow.parquet as pq

    raw = (pq.read_schema(path).metadata or {}).get(META_KEY)
    if not raw:
        raise ValueError(f"{path} has no {META_KEY.decode()} metadata")
    return dict(json.loads(raw))
