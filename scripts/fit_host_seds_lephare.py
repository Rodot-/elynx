#!/usr/bin/env python
"""Rebuild every COSMOS2020 host's LePhare BC03 best fit and scale it to its photometry (#115).

For each host-library galaxy with LePhare values (``hosts/cosmos2020_lephare.parquet``, from
``fetch_lephare_bc03.py``), :func:`elynx.hostsed_lephare.rest_fnu` rebuilds its best-fit spectrum
(``lp_model``, ``lp_age``, ``lp_dust``, ``lp_attenuation``). Only the brightness is fitted: one
scale per galaxy, by weighted least squares against the same photometry, Milky Way correction
and error floor as ``fit_host_seds.py`` (``--bands all``), at the catalogue redshift.

Output: ``$ELYNX_DATA_DIR/hosts/cosmos2020_lephare_seds.parquet`` with ``id``, ``z``,
``model``, ``age``, ``ebv``, ``law``, ``scale``, ``chi2``, ``nbands`` and ``logmass`` (the
stellar mass this scale gives, to compare with ``lp_mass_best``), and a per-band residual table
next to it, with the EAZY fit's residuals (``cosmos2020_seds_residuals.csv``) for comparison.
"""

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit_host_seds import data_dir, mw_coeffs, photometry  # noqa: E402

import elynx  # noqa: E402, F401  (import before sncosmo)
from elynx import hostsed  # noqa: E402
from elynx import hostsed_lephare as hl  # noqa: E402

_FILTERS: dict = {}


def _init(bands: list[str]) -> None:
    """Load the filter curves once per worker."""
    _FILTERS.update(hostsed.load_filters(bands))


def band_fluxes(model: int, age: float, ebv: float, law: int, z: float) -> np.ndarray:
    """Mean observed f_nu per band of the unscaled spectrum (photon-counting), with the IGM.

    Parameters
    ----------
    model, age, ebv, law : float
        LePhare best-fit values.
    z : float
        Redshift.

    Returns
    -------
    numpy.ndarray
        One value per band, in the units of :func:`elynx.hostsed_lephare.rest_fnu`.
    """
    tw, fnu = hl.rest_fnu(model, age, ebv, law)
    out = np.empty(len(_FILTERS))
    lya = 1216.0 * (1.0 + z)
    for k, (w, t) in enumerate(_FILTERS.values()):
        f = np.interp(w / (1.0 + z), tw, fnu, left=0.0, right=0.0)
        if w[0] < lya:
            f = f * hostsed.igm_transmission(w, z)
        kern = t / w
        out[k] = np.trapezoid(f * kern, w) / np.trapezoid(kern, w)
    return out


def _chunk_fluxes(args: tuple) -> np.ndarray:
    """Unscaled band fluxes for a chunk of galaxies (NaN rows where a value is missing)."""
    par, z = args
    out = np.full((len(z), len(_FILTERS)), np.nan)
    for i in range(len(z)):
        if np.all(np.isfinite(par[i])) and np.isfinite(z[i]):
            out[i] = band_fluxes(int(par[i, 0]), par[i, 1], par[i, 2], int(par[i, 3]), z[i])
    return out


def fit_scales(m: np.ndarray, flux: np.ndarray, err: np.ndarray) -> tuple:
    """One non-negative scale per galaxy by weighted least squares (vectorized).

    Parameters
    ----------
    m : numpy.ndarray
        Unscaled model band fluxes, shape (n, n_bands).
    flux, err : numpy.ndarray
        Measured fluxes and errors, same shape (NaN: missing).

    Returns
    -------
    scale, chi2 : numpy.ndarray
    nb : numpy.ndarray
        Bands used per galaxy.
    """
    ok = np.isfinite(flux) & np.isfinite(err) & np.isfinite(m)
    w = np.where(ok, 1.0 / np.where(ok, err, 1.0) ** 2, 0.0)
    mm, ff = np.where(ok, m, 0.0), np.where(ok, flux, 0.0)
    den = np.sum(w * mm**2, axis=1)
    nb = ok.sum(axis=1)
    good = (den > 0) & (nb >= 3)
    scale = np.full(len(m), np.nan)
    scale[good] = np.clip(np.sum(w * mm * ff, axis=1)[good] / den[good], 0.0, None)
    chi2 = np.where(good, np.sum(w * (scale[:, None] * mm - ff) ** 2, axis=1), np.nan)
    return scale, chi2, nb


def main() -> None:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--sys-err", type=float, default=0.05, help="fractional error added per band")
    ap.add_argument("--hostsdir", default=str(data_dir() / "hosts"))
    ap.add_argument("--limit", type=int, default=0, help="fit only the first N galaxies (tests)")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument(
        "--zp-iterations",
        type=int,
        default=30,
        help="most passes of per-band zero-point corrections (0: none; default 30)",
    )
    ap.add_argument("--zp-tol", type=float, default=0.002, help="stop below this change [mag]")
    a = ap.parse_args()

    hdir = Path(a.hostsdir)
    bands = list(hostsed.COSMOS2020_FILTERS)
    libs = [hdir / f"cosmos2020_hostlib{s}.parquet" for s in ("", "_highz")]
    hosts = pd.concat(
        [pd.read_parquet(f, columns=["id", "lp_zpdf"]) for f in libs if f.exists()],
        ignore_index=True,
    )
    lp = pd.read_parquet(hdir / "cosmos2020_lephare.parquet").set_index("id")
    if a.limit:
        hosts = hosts.iloc[: a.limit].reset_index(drop=True)
    lp = lp.reindex(hosts["id"])
    par = lp[["lp_model", "lp_age", "lp_dust", "lp_attenuation"]].to_numpy(float)
    z = hosts["lp_zpdf"].to_numpy(float)

    filters = hostsed.load_filters(bands)
    flux, err, ebv = photometry(hosts, hdir / "cosmos2020_photometry.parquet", bands, "all")
    mw = 10 ** (0.4 * ebv[:, None] * mw_coeffs(filters)[None, :])
    flux, err = flux * mw, err * mw
    err = np.sqrt(err**2 + (a.sys_err * np.abs(flux)) ** 2)

    t0 = time.time()
    # sort by template so each worker reuses its cached spectra
    order = np.lexsort((par[:, 2], par[:, 1], par[:, 0]))
    chunks = np.array_split(order, max(1, len(order) // 2000))
    with Pool(a.jobs, initializer=_init, initargs=(bands,)) as pool:
        parts = pool.map(_chunk_fluxes, [(par[c], z[c]) for c in chunks])
    m = np.full_like(flux, np.nan)
    for c, part in zip(chunks, parts, strict=True):
        m[c] = part
    print(f"band fluxes of {len(z)} galaxies: {time.time() - t0:.0f}s", flush=True)

    # per-band zero-point corrections, as fit_host_seds.py: COSMOS2020's own LePhare offsets
    # are not published with the catalogue. Anchored so the HSC bands average zero (the flux
    # scale of HOSTGAL_MAG_*); no smooth part is taken out, since only the brightness is free.
    hsc = [k for k, b in enumerate(bands) if b.startswith("hsc_")]
    zp, it, converged = np.ones(len(bands)), 0, a.zp_iterations == 0
    for it in range(a.zp_iterations + 1):
        scale, chi2, nb = fit_scales(m, flux * zp, err * zp)
        if it == a.zp_iterations or converged:
            break
        model = scale[:, None] * m
        ratio = np.full(len(bands), 1.0)
        for k in range(len(bands)):
            f, e = flux[:, k] * zp[k], err[:, k] * zp[k]
            g = np.isfinite(model[:, k]) & np.isfinite(f) & (f > 10 * e) & (model[:, k] > 0)
            if g.sum() >= 30:
                ratio[k] = float(np.median(model[g, k] / f[g]))
        dm = -2.5 * np.log10(zp * ratio)
        dm -= dm[hsc].mean()
        new = 10 ** (-0.4 * dm)
        change = float(np.max(np.abs(2.5 * np.log10(new / zp))))
        zp, converged = new, change < a.zp_tol
    print(f"zero points: {it} passes" + ("" if converged else " (NOT converged)"), flush=True)
    flux, err = flux * zp, err * zp
    model = scale[:, None] * m
    print(f"fitted {np.isfinite(chi2).sum()}/{len(z)} galaxies in {time.time() - t0:.0f}s")

    # stellar mass implied by the scale: scale = M_formed (1 + z) (10 pc / D_L)^2
    from astropy.cosmology import FlatLambdaCDM

    dl = FlatLambdaCDM(H0=70, Om0=0.3).luminosity_distance(np.clip(z, 1e-4, None)).to_value("pc")
    mstar = np.array(
        [hl.stellar_mass(int(p[0]), p[1]) if np.all(np.isfinite(p)) else np.nan for p in par]
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        logmass = np.log10(scale / (1 + z) * (dl / 10.0) ** 2 * mstar)

    out = pd.DataFrame(
        {"id": hosts["id"].to_numpy(), "z": z, "model": par[:, 0], "age": par[:, 1],
         "ebv": par[:, 2], "law": par[:, 3], "scale": scale, "chi2": chi2, "nbands": nb,
         "logmass": logmass, "lp_mass_best": lp["lp_mass_best"].to_numpy(float)}
    )  # fmt: skip
    import pyarrow as pa
    import pyarrow.parquet as pq

    meta = {
        "templates": "LePhare BC03COMB (COSMOS2020), lephare-data",
        "bands": bands,
        "sys_err": a.sys_err,
        "zero_point_passes": it,
        "zero_point_corrections_mag": {
            b: float(-2.5 * np.log10(v)) for b, v in zip(bands, zp, strict=True)
        },
        "units": "scale multiplies elynx.hostsed_lephare.rest_fnu to give observed f_nu in uJy",
    }
    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), b"elynx_hostsed": json.dumps(meta).encode()}
    )
    name = "cosmos2020_lephare_seds" + ("_test" if a.limit else "")
    pq.write_table(table, hdir / f"{name}.parquet")

    eazy = {}
    ep = hdir / "cosmos2020_seds_residuals.csv"
    if ep.exists():
        eazy = pd.read_csv(ep).set_index("band").to_dict("index")
    rows = []
    for k, b in enumerate(bands):
        good = np.isfinite(model[:, k]) & np.isfinite(flux[:, k]) & (flux[:, k] > 10 * err[:, k])
        r = -2.5 * np.log10(np.clip(model[good, k], 1e-30, None) / flux[good, k])
        med = float(np.median(r)) if good.any() else np.nan
        rows.append(
            {"band": b, "zp_correction_mag": float(-2.5 * np.log10(zp[k])),
             "n": int(good.sum()), "median_dmag": med,
             "raw_median_dmag": med + float(-2.5 * np.log10(zp[k])),
             "nmad_dmag": float(1.4826 * np.median(np.abs(r - med))) if good.any() else np.nan,
             "eazy_median_dmag": eazy.get(b, {}).get("median_dmag", np.nan),
             "eazy_nmad_dmag": eazy.get(b, {}).get("nmad_dmag", np.nan)}
        )  # fmt: skip
    res = pd.DataFrame(rows)
    res.to_csv(hdir / f"{name}_residuals.csv", index=False)
    print(res.round(3).to_string(index=False))
    dm = logmass - out["lp_mass_best"].to_numpy()
    q = np.round(np.nanpercentile(dm, [16, 84]), 3)
    print(f"log M* - lp_mass_best: median {np.nanmedian(dm):.3f}, 16-84% {q}")
    print(f"median chi2/band {np.nanmedian(chi2 / np.maximum(nb, 1)):.2f}")
    print(f"Wrote {hdir / name}.parquet")


if __name__ == "__main__":
    main()
