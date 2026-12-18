#!/usr/bin/env python
"""Build the GHOST host weight grids (issue #67): ``src/elynx/ghost_grids.json``.

For each class group (SN Ia, SN II, SN Ib/c) the grid says how much more often a galaxy of a
given rest-frame absolute r magnitude ``M_r`` and ``g - r`` colour hosts that class than
galaxies in general:

* **Hosts:** GHOST (Gagliano et al. 2021) hosts with a transient redshift below ``--zmax``
  (default 0.1), fitted with the 13 host-spectrum templates at that redshift
  (:func:`elynx.ghost.fit_ghost`).
* **Galaxies in general:** the NASA-Sloan Atlas (NSA v1.0.1, SDSS DR17), fitted the same way
  from its SDSS ugriz Petrosian fluxes at its distance redshift ``ZDIST``.  The NSA is
  flux-limited (SDSS spectroscopy, r < 17.77), so each galaxy counts 1 / V_max: the volume in
  which it would still be brighter than that limit, within ``--field-zmin`` .. ``--field-zmax``.

Inputs: ``$ELYNX_DATA_DIR/ghost/GHOST.csv`` and ``$ELYNX_DATA_DIR/nsa/nsa_v1_0_1.fits``.
Also writes a table of the fitted hosts and field galaxies to ``$ELYNX_DATA_DIR/ghost/`` for
the checks.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import elynx  # noqa: F401  (import before sncosmo)
from elynx import DATA_DIR, ghost, hostsed
from elynx.hosts import MWDust

#: SDSS spectroscopic limit of the NSA's main sample (Petrosian r, extinction-corrected).
R_LIMIT = 17.77

#: SDSS filters of the NSA fluxes (SVO IDs), in the order of the NSA's FNugriz columns 2..6.
SDSS_SVO = {
    "u": "SLOAN/SDSS.u",
    "g": "SLOAN/SDSS.g",
    "r": "SLOAN/SDSS.r",
    "i": "SLOAN/SDSS.i",
    "z": "SLOAN/SDSS.z",
}


def fit_fluxes(flux, err, z, filters, zstep=ghost.ZSTEP):
    """Template weights for fluxes [uJy] at known redshifts (as :func:`elynx.ghost.fit_ghost`)."""
    from scipy.optimize import nnls

    grid = np.arange(0.0, z.max() + 2 * zstep, zstep)
    mats = np.stack([hostsed.band_matrix(zz, filters) for zz in grid])
    coef = np.full((len(z), hostsed.N_TEMPLATES), np.nan)
    for i in range(len(z)):
        j = min(int(z[i] / zstep), len(grid) - 2)
        frac = (z[i] - grid[j]) / zstep
        amat = (1 - frac) * mats[j] + frac * mats[j + 1]
        ok = np.isfinite(flux[i]) & np.isfinite(err[i]) & (err[i] > 0)
        if ok.sum() < 3:
            continue
        s = np.abs(amat[ok]).max(axis=0)
        s[s == 0] = 1.0
        try:
            c, _ = nnls(amat[ok] / s / err[i, ok, None], flux[i, ok] / err[i, ok], maxiter=5000)
        except RuntimeError:
            continue
        coef[i] = c / s
    return coef, grid, mats


def vmax_weights(coef, z, rband_mats, grid, cosmo, zmin, zmax, r_limit=R_LIMIT):
    """1 / V_max of each galaxy: the comoving volume between zmin and the redshift where it
    would fade to ``r_limit`` (capped at zmax)."""
    zz = grid[(grid >= zmin) & (grid <= zmax)]
    dl = cosmo.luminosity_distance(zz).value
    dl0 = cosmo.luminosity_distance(z).value
    rm = rband_mats[(grid >= zmin) & (grid <= zmax)]  # (nz, nt): template r flux at each z'
    # r flux the galaxy would have at each z' (same spectrum, moved in distance)
    f = (
        (coef @ rm.T)
        * ((dl0[:, None] / dl[None, :]) ** 2)
        * ((1 + zz)[None, :] / (1 + z)[:, None])
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        m = 23.9 - 2.5 * np.log10(f)
    seen = m < r_limit
    # last redshift at which it is still seen (the grid is increasing in z)
    last = np.where(seen.any(axis=1), seen.shape[1] - 1 - np.argmax(seen[:, ::-1], axis=1), -1)
    zlim = np.where(last >= 0, zz[np.clip(last, 0, None)], zmin)
    v = cosmo.comoving_volume(np.clip(zlim, zmin, zmax)).value - cosmo.comoving_volume(zmin).value
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(v > 0, 1.0 / v, np.nan)


def main() -> None:
    from astropy.cosmology import FlatLambdaCDM
    from astropy.io import fits

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--zmax", type=float, default=0.1, help="GHOST hosts below this redshift")
    ap.add_argument("--field-zmin", type=float, default=0.005)
    ap.add_argument("--field-zmax", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=1.0, help="smoothing, in grid bins")
    ap.add_argument("--out", default=str(ghost.GRID_FILE))
    ap.add_argument("--nsa", default=str(DATA_DIR / "nsa" / "nsa_v1_0_1.fits"))
    a = ap.parse_args()
    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.315)  # elynx's default cosmology
    t0 = time.time()

    # hosts
    g = ghost.load_ghost(zmax=a.zmax)
    ebv = MWDust({}).ebv(g["ra"].to_numpy(), g["dec"].to_numpy())
    fit = ghost.fit_ghost(g, ebv)
    w = fit[[f"c{k:02d}" for k in range(hostsed.N_TEMPLATES)]].to_numpy()
    g = pd.concat(
        [g, fit[["chi2", "nbands"]], ghost.restframe_from_weights(w, g.z, g.z, cosmo)], axis=1
    )
    print(
        f"GHOST: {np.isfinite(g.M_r).sum()}/{len(g)} hosts fitted ({time.time() - t0:.0f}s)",
        flush=True,
    )

    # field galaxies (NSA)
    with fits.open(a.nsa, memmap=True) as h:
        d = h[1].data
        zd = np.asarray(d["ZDIST"], float)
        keep = (zd > a.field_zmin) & (zd < a.field_zmax)
        zd = zd[keep]
        nmgy = np.asarray(d["PETRO_FLUX"], float)[keep][:, 2:7]
        ivar = np.asarray(d["PETRO_FLUX_IVAR"], float)[keep][:, 2:7]
        ext = np.asarray(d["EXTINCTION"], float)[keep][:, 2:7]
        nsaid = np.asarray(d["NSAID"], np.int64)[keep]
    flux = nmgy * 3.631 * 10 ** (0.4 * ext)  # nanomaggies -> uJy, dereddened
    with np.errstate(divide="ignore", invalid="ignore"):
        err = np.where(ivar > 0, 3.631 * 10 ** (0.4 * ext) / np.sqrt(ivar), np.nan)
    err = np.sqrt(err**2 + (ghost.SYS_ERR * np.abs(flux)) ** 2)
    filters = hostsed.svo_filters(SDSS_SVO, "SDSS")
    coef, grid, mats = fit_fluxes(flux, err, zd, filters)
    rf = ghost.restframe_from_weights(coef, zd, zd, cosmo)
    r_petro = 22.5 - 2.5 * np.log10(np.clip(nmgy[:, 2], 1e-9, None)) - ext[:, 2]
    rf["z"], rf["nsaid"], rf["r"] = zd, nsaid, r_petro
    rf["inv_vmax"] = vmax_weights(coef, zd, mats[:, 2, :], grid, cosmo, a.field_zmin, a.field_zmax)
    field = rf[np.isfinite(rf.M_r) & np.isfinite(rf.inv_vmax) & (r_petro < R_LIMIT)]
    print(f"NSA: {len(field)}/{len(rf)} galaxies used ({time.time() - t0:.0f}s)", flush=True)

    grids = {}
    for grp in ghost.CLASS_GROUPS:
        s = g[(g.group == grp) & np.isfinite(g.M_r)]
        grids[f"ghost_{grp}"] = ghost.build_grid(
            s.M_r.to_numpy(),
            s.g_r.to_numpy(),
            field.M_r.to_numpy(),
            field.g_r.to_numpy(),
            field.inv_vmax.to_numpy(),
            sigma=a.sigma,
        )
        print(f"  ghost_{grp}: {len(s)} hosts", flush=True)
    meta = {
        "description": "GHOST host weight grids (issue #67): hosts / galaxies in general, "
        "in rest-frame absolute r magnitude (M_r, rows) and g - r (columns); "
        "made by scripts/build_ghost_grids.py",
        "hosts": f"GHOST (Gagliano et al. 2021), z < {a.zmax}",
        "field": f"NSA v1.0.1, {a.field_zmin} < ZDIST < {a.field_zmax}, r < {R_LIMIT}, 1/Vmax",
        "n_hosts": {
            grp: int(((g.group == grp) & np.isfinite(g.M_r)).sum()) for grp in ghost.CLASS_GROUPS
        },
        "n_field": int(len(field)),
        "sigma_bins": a.sigma,
        "mr_edges": ghost.MR_EDGES.round(6).tolist(),
        "gr_edges": ghost.GR_EDGES.round(6).tolist(),
        "grids": {k: np.round(v, 5).tolist() for k, v in grids.items()},
    }
    Path(a.out).write_text(json.dumps(meta, indent=1) + "\n")
    out_dir = DATA_DIR / "ghost"
    g.to_parquet(out_dir / "ghost_hosts_restframe.parquet")
    field.to_parquet(out_dir / "nsa_field_restframe.parquet")
    print(f"wrote {a.out} and the tables in {out_dir} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
