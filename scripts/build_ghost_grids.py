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
from elynx import DATA_DIR, ghost, hostsed, nsa
from elynx.hosts import MWDust


def main() -> None:
    from astropy.cosmology import FlatLambdaCDM

    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--zmax", type=float, default=0.1, help="GHOST hosts below this redshift")
    ap.add_argument("--field-zmin", type=float, default=0.005)
    ap.add_argument("--field-zmax", type=float, default=0.1)
    ap.add_argument("--sigma", type=float, default=1.0, help="smoothing, in grid bins")
    ap.add_argument(
        "--min-row-count",
        type=int,
        default=200,
        help="field galaxies an M_r row needs to be used as measured (fainter rows follow light)",
    )
    ap.add_argument("--out", default=str(ghost.GRID_FILE))
    ap.add_argument("--nsa", default=str(nsa.nsa_path()))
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
    tab, flux, err = nsa.load_nsa(a.nsa, a.field_zmin, a.field_zmax)
    zd = tab["z"].to_numpy()
    filters = hostsed.svo_filters(nsa.SDSS_SVO, "SDSS")
    coef, _, _, grid, mats = ghost.fit_fluxes(flux, err, zd, filters)
    rf = ghost.restframe_from_weights(coef, zd, zd, cosmo)
    r_petro = tab["r_petro"].to_numpy()
    rf["z"], rf["nsaid"], rf["r"] = zd, tab["nsaid"].to_numpy(), r_petro
    rf["inv_vmax"] = nsa.vmax_weights(
        coef, zd, mats[:, 2, :], grid, cosmo, a.field_zmin, a.field_zmax
    )
    field = rf[np.isfinite(rf.M_r) & np.isfinite(rf.inv_vmax) & (r_petro < nsa.R_LIMIT)]
    print(f"NSA: {len(field)}/{len(rf)} galaxies used ({time.time() - t0:.0f}s)", flush=True)

    # faintest M_r row with enough field galaxies; fainter rows follow the galaxy's light
    counts = np.histogram(field.M_r.to_numpy(), ghost.MR_EDGES)[0]
    peak = int(np.argmax(counts))
    k = peak
    while k + 1 < len(counts) and counts[k + 1] >= a.min_row_count:
        k += 1
    faint_mr = float(0.5 * (ghost.MR_EDGES[k] + ghost.MR_EDGES[k + 1]))
    print(f"field well measured down to M_r = {faint_mr} ({counts[k]} galaxies in that row)")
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
            faint_mr=faint_mr,
        )
        print(f"  ghost_{grp}: {len(s)} hosts", flush=True)
    meta = {
        "description": "GHOST host weight grids (issue #67): hosts / galaxies in general, "
        "in rest-frame absolute r magnitude (M_r, rows) and g - r (columns); "
        "made by scripts/build_ghost_grids.py",
        "hosts": f"GHOST (Gagliano et al. 2021), z < {a.zmax}",
        "field": f"NSA v1.0.1, {a.field_zmin} < ZDIST < {a.field_zmax}, r < {nsa.R_LIMIT}, 1/Vmax",
        "n_hosts": {
            grp: int(((g.group == grp) & np.isfinite(g.M_r)).sum()) for grp in ghost.CLASS_GROUPS
        },
        "n_field": int(len(field)),
        "sigma_bins": a.sigma,
        "faint_mr": faint_mr,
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
