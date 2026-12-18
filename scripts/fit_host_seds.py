#!/usr/bin/env python
"""Fit every COSMOS2020 host galaxy with EAZY's 13 templates, giving its spectrum (issue #78).

Each galaxy is fitted at its catalogue redshift (``lp_zpdf``) by non-negative least squares:
13 weights such that the templates, redshifted and dimmed by the intergalactic medium, match
its photometry through each band's filter curve.  :func:`elynx.hostsed.host_sed` turns the
weights back into a spectrum.

Photometry (``--bands``):

* ``all`` (default): up to 37 bands from ``cosmos2020_photometry.parquet``
  (``fetch_cosmos2020_photometry.py``).  The 2" aperture fluxes are scaled to total with
  ``total_off2``.
* ``stored``: only the 10 magnitudes stored in the host library (``mag_auto``), with an
  assumed 0.05 mag error each.

Fluxes are corrected for Milky Way dust (``ebv_mw``, Fitzpatrick 1999, R_V = 3.1, at each
filter's pivot wavelength), and a fractional error (``--sys-err``) is added in quadrature to
every band, as photo-z codes do for template mismatch.

Zero-point corrections (issue #117): the templates never match every band exactly, so, as
photo-z codes do, each band's zero point is corrected by the median ratio of fitted to measured
flux (galaxies at S/N > 10 in it) and the fit is repeated until no correction changes by more
than ``--zp-tol`` (at most ``--zp-iterations`` passes; 0 turns the corrections off).  Each pass
keeps only the band-to-band part: a smooth curve in log wavelength (``--zp-smooth-degree``) is
taken out, because the templates can follow any smooth change and that part would drift
without settling.  The corrections are anchored so the HSC bands average zero, keeping the
spectra on the flux scale of the host library's ``HOSTGAL_MAG_*``.

Output: ``$ELYNX_DATA_DIR/hosts/cosmos2020_seds.parquet`` (``cosmos2020_seds_stored.parquet``
for ``--bands stored``): ``id``, ``z``, the 13 weights ``c00``..``c12``, ``chi2``,
``nbands``.  A per-band table of fit residuals is written next to it.
"""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import nnls

import elynx  # noqa: F401  (import before sncosmo)
from elynx import hostsed

#: E(B-V) of the Milky Way in the COSMOS field when ``ebv_mw`` is missing (Schlegel et al. 1998).
EBV_DEFAULT = 0.018


def data_dir() -> Path:
    """elynx's data folder: $ELYNX_DATA_DIR, else the project's data/ (as elynx itself does)."""
    return Path(os.environ.get("ELYNX_DATA_DIR", Path(__file__).resolve().parents[1] / "data"))


def pivot(w: np.ndarray, t: np.ndarray) -> float:
    """Pivot wavelength of a photon-counting filter."""
    return float(np.sqrt(np.trapezoid(t * w, w) / np.trapezoid(t / w, w)))


def mw_coeffs(filters: dict) -> np.ndarray:
    """A_band / E(B-V) for each filter (Fitzpatrick 1999, R_V = 3.1, at the pivot)."""
    import extinction

    piv = np.array([pivot(w, t) for w, t in filters.values()])
    return extinction.fitzpatrick99(piv, 3.1, 3.1)


def photometry(hosts: pd.DataFrame, phot_path: Path, bands: list[str], mode: str):
    """Fluxes and errors [uJy], shape (n_gal, n_bands), NaN where missing; and E(B-V)."""
    n = len(hosts)
    flux = np.full((n, len(bands)), np.nan)
    err = np.full((n, len(bands)), np.nan)
    if mode == "stored":
        for k, b in enumerate(bands):
            m = hosts[f"{b}_mag_auto"].to_numpy(float)
            ok = np.isfinite(m) & (m > 0) & (m < 40)
            flux[ok, k] = 10 ** (-0.4 * (m[ok] - 23.9))
            err[ok, k] = 0.05 * 0.4 * np.log(10) * flux[ok, k]
        ebv = np.full(n, np.nan)
        if phot_path.exists():
            p = pd.read_parquet(phot_path, columns=["id", "ebv_mw"]).set_index("id")
            ebv = p["ebv_mw"].reindex(hosts["id"]).to_numpy(float)
        return flux, err, np.where(np.isfinite(ebv), ebv, EBV_DEFAULT)
    p = pd.read_parquet(phot_path).set_index("id").reindex(hosts["id"])
    off = p["total_off2"].to_numpy(float)
    scale = np.where(np.isfinite(off) & (np.abs(off) < 5), 10 ** (-0.4 * off), np.nan)
    for k, b in enumerate(bands):
        if f"{b}_flux_aper2" in p:
            f = p[f"{b}_flux_aper2"].to_numpy(float) * scale
            e = p[f"{b}_fluxerr_aper2"].to_numpy(float) * scale
        else:
            f = p[f"{b}_flux"].to_numpy(float)
            e = p[f"{b}_fluxerr"].to_numpy(float)
        ok = np.isfinite(f) & np.isfinite(e) & (e > 0) & (np.abs(f) < 1e7)
        flux[ok, k] = f[ok]
        err[ok, k] = e[ok]
    ebv = p["ebv_mw"].to_numpy(float)
    return flux, err, np.where(np.isfinite(ebv), ebv, EBV_DEFAULT)


def fit_all(flux, err, z, zgrid, mats, zstep):
    """Non-negative fit of every galaxy at its redshift; returns weights, chi2, bands, model."""
    n = len(z)
    coef = np.full((n, hostsed.N_TEMPLATES), np.nan)
    chi2 = np.full(n, np.nan)
    nb = np.zeros(n, int)
    model = np.full_like(flux, np.nan)
    n_fail = 0
    for i in range(n):
        j = min(int(z[i] / zstep), len(zgrid) - 2)
        frac = (z[i] - zgrid[j]) / zstep
        amat = (1 - frac) * mats[j] + frac * mats[j + 1]
        ok = np.isfinite(flux[i]) & np.isfinite(err[i])
        nb[i] = ok.sum()
        if nb[i] < 3:
            continue
        # scale the templates to order unity for a well-conditioned fit
        s = np.abs(amat[ok]).max(axis=0)
        s[s == 0] = 1.0
        lhs, rhs = amat[ok] / s / err[i, ok, None], flux[i, ok] / err[i, ok]
        try:
            c, _ = nnls(lhs, rhs)
        except RuntimeError:  # rare: the solver needs more iterations
            try:
                c, _ = nnls(lhs, rhs, maxiter=5000)
            except RuntimeError:
                n_fail += 1
                continue
        coef[i] = c / s
        model[i] = amat @ coef[i]
        chi2[i] = float(np.sum(((model[i, ok] - flux[i, ok]) / err[i, ok]) ** 2))
    return coef, chi2, nb, model, n_fail


def band_ratios(model, flux, err):
    """Median model/data flux per band, for galaxies detected at S/N > 10 in it."""
    out = np.full(flux.shape[1], np.nan)
    for k in range(flux.shape[1]):
        good = np.isfinite(model[:, k]) & np.isfinite(flux[:, k]) & (flux[:, k] > 10 * err[:, k])
        if good.sum() > 100:
            out[k] = float(np.median(model[good, k] / flux[good, k]))
    return out


def zero_points(
    zp: np.ndarray, logpiv: np.ndarray, bands: list[str], degree: int = 3
) -> np.ndarray:
    """Keep only the band-to-band part of the corrections, anchored to the HSC bands.

    A smooth curve (a polynomial of ``degree`` in log wavelength) is taken out of the
    corrections: the 13 templates can bend the spectrum to follow any smooth change, so a
    smooth part is never pinned down and drifts from pass to pass instead of settling.  The
    constant is then set so the HSC bands average zero, which keeps the spectra on the flux
    scale of the host library's ``HOSTGAL_MAG_*`` (HSC magnitudes).
    """
    dm = -2.5 * np.log10(zp)
    dm = dm - np.polyval(np.polyfit(logpiv, dm, degree), logpiv)
    hsc = [k for k, b in enumerate(bands) if b.startswith("hsc_")]
    dm = dm - (dm[hsc].mean() if hsc else np.median(dm))
    return 10 ** (-0.4 * dm)


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    ap.add_argument("--bands", choices=["all", "stored"], default="all")
    ap.add_argument("--sys-err", type=float, default=0.05, help="fractional error added per band")
    ap.add_argument("--zstep", type=float, default=0.005, help="redshift grid step of the fit")
    ap.add_argument("--hostsdir", default=str(data_dir() / "hosts"))
    ap.add_argument("--limit", type=int, default=0, help="fit only the first N galaxies (tests)")
    ap.add_argument(
        "--zp-iterations",
        type=int,
        default=30,
        help="most passes of per-band zero-point corrections (0: none; default 30)",
    )
    ap.add_argument(
        "--zp-tol",
        type=float,
        default=0.002,
        help="stop when no correction changes by more than this many mag (default 0.002)",
    )
    ap.add_argument(
        "--zp-smooth-degree",
        type=int,
        default=3,
        help="degree of the smooth curve (in log wavelength) taken out of the corrections",
    )
    ap.add_argument(
        "--append",
        action="store_true",
        help="fit only galaxies missing from the existing fit file, with its zero-point "
        "corrections, and add them to it (existing rows are kept as they are)",
    )
    a = ap.parse_args()

    hdir = Path(a.hostsdir)
    bands = list(hostsed.COSMOS2020_FILTERS) if a.bands == "all" else list(hostsed.STORED_BANDS)
    cols = ["id", "lp_zpdf"] + ([f"{b}_mag_auto" for b in bands] if a.bands == "stored" else [])
    libs = [hdir / f"cosmos2020_hostlib{s}.parquet" for s in ("", "_highz")]
    hosts = pd.concat(
        [pd.read_parquet(f, columns=cols) for f in libs if f.exists()], ignore_index=True
    )
    if a.limit:
        hosts = hosts.iloc[: a.limit].reset_index(drop=True)
    suffix = "" if a.bands == "all" else "_stored"
    path = hdir / f"cosmos2020_seds{suffix}.parquet"
    old, old_meta = None, None
    if a.append:
        old = pd.read_parquet(path)
        old_meta = hostsed.fit_info(str(path))
        if old_meta.get("bands") != bands:
            raise SystemExit(f"--append: {path} was fitted with other bands")
        hosts = hosts[~hosts["id"].isin(old["id"])].reset_index(drop=True)
        print(f"--append: {len(hosts)} galaxies not yet fitted", flush=True)
        if hosts.empty:
            return
        a.zp_iterations = 0
    z = hosts["lp_zpdf"].to_numpy(float)

    filters = hostsed.load_filters(bands)
    flux, err, ebv = photometry(hosts, hdir / "cosmos2020_photometry.parquet", bands, a.bands)
    mw = 10 ** (0.4 * ebv[:, None] * mw_coeffs(filters)[None, :])
    flux, err = flux * mw, err * mw
    err = np.sqrt(err**2 + (a.sys_err * np.abs(flux)) ** 2)

    t0 = time.time()
    zgrid = np.arange(0.0, z.max() + 2 * a.zstep, a.zstep)
    mats = np.stack([hostsed.band_matrix(zz, filters) for zz in zgrid])  # (nz, nb, nt)
    print(f"band fluxes on {len(zgrid)} redshifts: {time.time() - t0:.0f}s", flush=True)

    # per-band zero-point corrections (as photo-z codes do), repeated until they settle
    logpiv = np.log10([pivot(w, t) for w, t in filters.values()])
    zp, converged = np.ones(len(bands)), a.zp_iterations == 0
    if old_meta is not None:  # keep the existing fit's corrections
        dm = old_meta.get("zero_point_corrections_mag") or {}
        zp = np.array([10 ** (-0.4 * dm.get(b, 0.0)) for b in bands])
    for it in range(a.zp_iterations + 1):
        coef, chi2, nb, model, n_fail = fit_all(flux * zp, err * zp, z, zgrid, mats, a.zstep)
        if it == a.zp_iterations or converged:
            break
        ratio = band_ratios(model, flux * zp, err * zp)
        new = zero_points(
            zp * np.where(np.isfinite(ratio), ratio, 1.0), logpiv, bands, a.zp_smooth_degree
        )
        change = float(np.max(np.abs(2.5 * np.log10(new / zp))))
        zp, converged = new, change < a.zp_tol
        print(
            f"  zero points after pass {it + 1} (largest change {change:.4f} mag): "
            + ", ".join(f"{b} {-2.5 * np.log10(v):+.3f}" for b, v in zip(bands, zp, strict=True)),
            flush=True,
        )
    if a.zp_iterations and not converged:
        print(f"  WARNING: zero points still changing after {a.zp_iterations} passes", flush=True)
    print(
        f"fitted {np.isfinite(chi2).sum()}/{len(z)} galaxies ({n_fail} did not converge)",
        flush=True,
    )
    flux, err = flux * zp, err * zp

    out = pd.DataFrame({"id": hosts["id"].to_numpy(), "z": z})
    for k in range(hostsed.N_TEMPLATES):
        out[f"c{k:02d}"] = coef[:, k]
    out["chi2"] = chi2
    out["nbands"] = nb
    meta = {
        "template_set": hostsed.TEMPLATE_SET,
        "bands": bands,
        "mode": a.bands,
        "sys_err": a.sys_err,
        "zstep": a.zstep,
        "zero_point_passes": it,
        "zero_point_smooth_degree": a.zp_smooth_degree,
        "zero_point_corrections_mag": {
            b: float(-2.5 * np.log10(v)) for b, v in zip(bands, zp, strict=True)
        },
        "units": "weights multiply elynx.hostsed.template_fnu to give observed f_nu in uJy",
    }
    if old is not None and old_meta is not None:
        out = pd.concat([old, out[old.columns]], ignore_index=True)
        added = {"n": int(len(hosts)), "date": time.strftime("%Y-%m-%d")}
        meta = {**old_meta, "appended": [*old_meta.get("appended", []), added]}
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(out, preserve_index=False)
    table = table.replace_schema_metadata(
        {**(table.schema.metadata or {}), b"elynx_hostsed": json.dumps(meta).encode()}
    )
    pq.write_table(table, path)
    if old is not None:
        print(f"Added {len(hosts)} galaxies to {path} (residuals file not rewritten)")
        return

    # residuals per band, for galaxies detected at S/N > 10 in that band
    rows = []
    for k, b in enumerate(bands):
        good = np.isfinite(model[:, k]) & np.isfinite(flux[:, k]) & (flux[:, k] > 10 * err[:, k])
        r = -2.5 * np.log10(np.clip(model[good, k], 1e-30, None) / flux[good, k])
        rows.append(
            {
                "band": b,
                "zp_correction_mag": float(-2.5 * np.log10(zp[k])),
                "n": int(good.sum()),
                "median_dmag": float(np.median(r)) if good.any() else np.nan,
                "nmad_dmag": float(1.4826 * np.median(np.abs(r - np.median(r))))
                if good.any()
                else np.nan,
            }
        )
    res = pd.DataFrame(rows)
    res.to_csv(hdir / f"cosmos2020_seds{suffix}_residuals.csv", index=False)
    print(res.to_string(index=False))
    print(f"Wrote {path}")


if __name__ == "__main__":
    main()
