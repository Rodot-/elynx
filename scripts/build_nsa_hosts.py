#!/usr/bin/env python
"""Build the nearby host library from the NASA-Sloan Atlas (issue #67).

COSMOS2020 covers about 2 square degrees, too little sky to hold bright galaxies below
z of about 0.1. The NSA (SDSS spectroscopic sample, Petrosian r < 17.77) has them. This script
turns NSA galaxies into host-library rows with the same columns as
``cosmos2020_hostlib.parquet``, so ``hosts: {nearby: nsa}`` can use both:

1. Each galaxy's griz fluxes are fitted at its redshift with the 13 templates of the host
   spectra. The u band is left out: NSA u - g colours come out about 0.3 mag bluer than
   COSMOS2020's for the same galaxies' g - r.
2. Stellar mass and star-formation rate are put on the COSMOS2020 scale: each NSA galaxy gets
   the mean log(M / L_r) and log sSFR of the 50 COSMOS2020 galaxies (z 0.02-0.5) most like it
   in rest-frame g - r, r - i, i - z and M_r (all from the same templates).
3. Magnitudes in the library's bands (CFHT u, HSC grizy, UltraVISTA YJHKs) come from the
   fitted spectrum at the galaxy's redshift (Milky Way dust removed); sizes are NSA's
   half-light radii (``ELPETRO_TH50_R``).
4. Sky areas: NSA galaxies are kept where the NSA is complete (1 deg^2 cells holding at least
   20 of them: the SDSS spectroscopic area); both catalogues' areas are measured from where
   their galaxies are, so the library can count each galaxy per unit area.

Writes ``$ELYNX_DATA_DIR/hosts/nsa_hostlib.parquet`` and ``nsa_seds.parquet`` (template
weights, read by :func:`elynx.hostsed.load_fit`). Needs the NSA (``scripts/fetch_ghost.py
--only nsa``) and the COSMOS2020 host spectra (``scripts/fit_host_seds.py``).

Usage::

    python scripts/build_nsa_hosts.py
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd

import elynx  # noqa: F401  (import before sncosmo)
from elynx import DATA_DIR, ghost, hostsed, nsa
from elynx.hosts import COSMOS_PIXEL_SCALE, LIBRARY

#: Rest-frame and fitted bands (the NSA u band is not used).
GRIZ = {b: f"SLOAN/SDSS.{b}" for b in "griz"}
#: Library magnitude columns made from the fitted spectra.
MAG_BANDS = [
    "cfht_u",
    "hsc_g",
    "hsc_r",
    "hsc_i",
    "hsc_z",
    "hsc_y",
    "uvista_y",
    "uvista_j",
    "uvista_h",
    "uvista_ks",
]
#: Absolute magnitude of the Sun in SDSS r (AB), for L_r.
M_SUN_R = 4.65


def features(rf: pd.DataFrame) -> np.ndarray:
    """What the nearest COSMOS2020 neighbours are found by: g - r, r - i, i - z and M_r.

    Parameters
    ----------
    rf : pandas.DataFrame
        ``M_g``, ``M_r``, ``M_i``, ``M_z``.

    Returns
    -------
    numpy.ndarray
        Shape (n, 4); M_r is scaled as (M_r + 20) / 5.
    """
    return np.column_stack(
        [rf.M_g - rf.M_r, rf.M_r - rf.M_i, rf.M_i - rf.M_z, (rf.M_r + 20.0) / 5.0]
    )


def footprint(
    ra: np.ndarray, dec: np.ndarray, cell: float, min_count: int
) -> tuple[np.ndarray, float]:
    """Where a catalogue is complete: equal-area cells holding at least ``min_count`` galaxies.

    Parameters
    ----------
    ra, dec : numpy.ndarray
        Positions [deg].
    cell : float
        Cell side [deg] (cells of cell x cell square degrees).
    min_count : int
        Fewest galaxies for a cell to count.

    Returns
    -------
    inside : numpy.ndarray
        Whether each galaxy is in a counted cell.
    area : float
        Area of the counted cells [deg^2].
    """
    i = np.floor(np.asarray(ra) / cell).astype(np.int64)
    j = np.floor(np.sin(np.radians(dec)) * np.degrees(1.0) / cell).astype(np.int64)
    _, inv, cnt = np.unique(i * 10_000_000 + j, return_inverse=True, return_counts=True)
    full = cnt >= min_count
    return full[inv], float(full.sum() * cell * cell)


def band_mags(coef: np.ndarray, z: np.ndarray, filters: dict, zstep: float) -> np.ndarray:
    """AB magnitudes of fitted spectra through observed-frame filters.

    Parameters
    ----------
    coef : numpy.ndarray
        Template weights, shape (n, 13).
    z : numpy.ndarray
        Redshifts.
    filters : dict
        Filter curves.
    zstep : float
        Step of the redshift grid (linear interpolation in between).

    Returns
    -------
    numpy.ndarray
        Shape (n, n_bands); NaN where the flux is not positive.
    """
    grid = np.arange(0.0, z.max() + 2 * zstep, zstep)
    mats = np.stack([hostsed.band_matrix(zz, filters) for zz in grid])
    j = np.clip((z / zstep).astype(int), 0, len(grid) - 2)
    frac = ((z - grid[j]) / zstep)[:, None, None]
    amat = (1 - frac) * mats[j] + frac * mats[j + 1]
    flux = np.einsum("nbt,nt->nb", amat, np.nan_to_num(coef))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(flux > 0, 23.9 - 2.5 * np.log10(flux), np.nan)


def main() -> None:
    """Build the library and write both files.

    Returns
    -------
    None
    """
    from astropy.cosmology import FlatLambdaCDM
    from scipy.spatial import cKDTree

    ap = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--zmin", type=float, default=0.001)
    ap.add_argument("--zmax", type=float, default=0.15, help="NSA galaxies below this")
    ap.add_argument(
        "--zmax-use",
        type=float,
        default=0.12,
        help="transients below this redshift use NSA hosts (stored; hosts.nearby_zmax overrides)",
    )
    ap.add_argument("--neighbours", type=int, default=50)
    ap.add_argument(
        "--min-density",
        type=int,
        default=20,
        help="NSA galaxies per 1 deg^2 cell for the cell to count as covered (default 20)",
    )
    ap.add_argument("--train-zmax", type=float, default=0.5)
    ap.add_argument("--nsa", default=str(nsa.nsa_path()))
    a = ap.parse_args()
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.315)  # elynx's default cosmology
    t0 = time.time()
    hdir = DATA_DIR / "hosts"

    # 1. NSA galaxies, fitted in griz
    tab, flux, err = nsa.load_nsa(a.nsa, a.zmin, a.zmax)
    keep = (tab.r_petro < nsa.R_LIMIT) & (tab.th50 > 0) & np.isfinite(tab.ra)
    tab = tab[keep].reset_index(drop=True)
    flux, err = flux[keep.to_numpy()][:, 1:], err[keep.to_numpy()][:, 1:]
    z = tab.z.to_numpy()
    coef, chi2, nb, _, _ = ghost.fit_fluxes(flux, err, z, hostsed.svo_filters(GRIZ, "SDSS"))
    rf = ghost.restframe_from_weights(coef, z, z, cosmo, GRIZ)
    x = features(rf)
    good = np.isfinite(x).all(axis=1)
    print(f"NSA: {good.sum()}/{len(tab)} galaxies fitted ({time.time() - t0:.0f}s)", flush=True)

    # 2. mass and SFR from the nearest COSMOS2020 galaxies
    lib = pd.read_parquet(
        DATA_DIR / LIBRARY, columns=["id", "lp_zpdf", "lp_mass_med", "lp_sfr_med"]
    )
    lib = lib[(lib.lp_zpdf > 0.02) & (lib.lp_zpdf < a.train_zmax) & np.isfinite(lib.lp_sfr_med)]
    fit = hostsed.load_fit().reindex(lib.id.to_numpy())
    ok = np.isfinite(fit.chi2.to_numpy()) & (fit.chi2.to_numpy() / fit.nbands.to_numpy() < 5)
    lib, fit = lib[ok].reset_index(drop=True), fit[ok]
    zc = lib.lp_zpdf.to_numpy()
    rc = ghost.restframe_from_weights(
        fit[[f"c{k:02d}" for k in range(hostsed.N_TEMPLATES)]].to_numpy(float), zc, zc, cosmo, GRIZ
    )
    xc = features(rc)
    okc = np.isfinite(xc).all(axis=1)
    xc, rc, lib = xc[okc], rc[okc], lib[okc]
    y_ml = lib.lp_mass_med.to_numpy() + 0.4 * (rc.M_r.to_numpy() - M_SUN_R)
    y_ss = lib.lp_sfr_med.to_numpy() - lib.lp_mass_med.to_numpy()
    _, nn = cKDTree(xc).query(x[good], k=a.neighbours)
    logm = np.full(len(tab), np.nan)
    lssfr = np.full(len(tab), np.nan)
    logm[good] = y_ml[nn].mean(axis=1) - 0.4 * (rf.M_r.to_numpy()[good] - M_SUN_R)
    lssfr[good] = y_ss[nn].mean(axis=1)
    print(f"masses and SFRs from {len(xc)} COSMOS2020 galaxies ({time.time() - t0:.0f}s)")

    # 3. magnitudes in the library's bands
    filt = hostsed.load_filters(MAG_BANDS)
    mags = band_mags(coef, z, filt, ghost.ZSTEP)
    out = pd.DataFrame(
        {
            "id": nsa.ID_OFFSET + tab.nsaid.to_numpy(np.int64),
            "ra": tab.ra.to_numpy(),
            "dec": tab.dec.to_numpy(),
            "flux_radius": tab.th50.to_numpy() / COSMOS_PIXEL_SCALE,
            "lp_zpdf": z,
            "lp_zpdf_l68": z,
            "lp_zpdf_u68": z,
            "lp_mass_med": logm,
            "lp_sfr_med": logm + lssfr,
            "lp_type": 0,
        }
    )
    for k, b in enumerate(MAG_BANDS):
        out[f"{b}_mag_auto"] = mags[:, k]
    out["nsa_logmass"] = tab.logmass.to_numpy()
    sel = good & np.isfinite(out.hsc_i_mag_auto.to_numpy()) & np.isfinite(logm)
    out = out[sel].reset_index(drop=True)

    # 4. sky areas: the NSA where it is complete to r = 17.77 (the SDSS spectroscopic area)
    inside, a_nsa = footprint(out.ra.to_numpy(), out.dec.to_numpy(), 1.0, a.min_density)
    out = out[inside].reset_index(drop=True)
    cos = pd.read_parquet(DATA_DIR / LIBRARY, columns=["ra", "dec"])
    a_cos = footprint(cos.ra.to_numpy(), cos.dec.to_numpy(), 0.01, 1)[1]
    print(f"areas: NSA {a_nsa:.0f} deg^2 ({len(out)} galaxies), COSMOS2020 {a_cos:.3f} deg^2")

    meta = {
        "description": "NSA v1.0.1 galaxies as host-library rows (issue #67), "
        "made by scripts/build_nsa_hosts.py",
        "created": time.strftime("%Y-%m-%d"),
        "n": int(len(out)),
        "zmin": a.zmin,
        "zmax": a.zmax,
        "zmax_use": a.zmax_use,
        "r_limit": nsa.R_LIMIT,
        "area_deg2": a_nsa,
        "min_density_per_deg2": a.min_density,
        "cosmos_area_deg2": a_cos,
        "fit_bands": list(GRIZ),
        "mass_sfr": f"mean of the {a.neighbours} nearest COSMOS2020 galaxies "
        f"(z 0.02-{a.train_zmax}) in rest g-r, r-i, i-z, (M_r+20)/5: log(M/L_r) and log sSFR",
        "id": f"NSAID + {nsa.ID_OFFSET}",
        "flux_radius": "ELPETRO_TH50_R / 0.15 (COSMOS2020 pixels)",
    }
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), nsa.META_KEY: json.dumps(meta).encode()}
    )
    pq.write_table(table, hdir / "nsa_hostlib.parquet")

    seds = pd.DataFrame({"id": nsa.ID_OFFSET + tab.nsaid.to_numpy(np.int64), "z": z})
    for k in range(hostsed.N_TEMPLATES):
        seds[f"c{k:02d}"] = coef[:, k]
    seds["chi2"], seds["nbands"] = chi2, nb
    seds = seds[sel].reset_index(drop=True)[inside].reset_index(drop=True)
    st = pa.Table.from_pandas(seds, preserve_index=False)
    smeta = {
        "template_set": hostsed.TEMPLATE_SET,
        "bands": [f"sdss_{b}" for b in GRIZ],
        "mode": "nsa",
        "units": "weights multiply elynx.hostsed.template_fnu to give observed f_nu in uJy",
    }
    st = st.replace_schema_metadata(
        {**(st.schema.metadata or {}), b"elynx_hostsed": json.dumps(smeta).encode()}
    )
    pq.write_table(st, hdir / hostsed.NSA_FIT_FILE)
    print(f"wrote {len(out)} galaxies to {hdir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
