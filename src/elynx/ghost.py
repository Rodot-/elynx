"""Hosts matched to the GHOST catalogue (issue #67): rest-frame brightness and colour.

GHOST (Gagliano et al. 2021) lists the Pan-STARRS1 photometry of the host galaxies of about
16,000 classified supernovae.  To compare those hosts with our own galaxies, both are measured
the same way: each galaxy's spectrum is built from EAZY's 13 templates (the ones used for the
host spectra, :mod:`elynx.hostsed`) and passed through rest-frame SDSS g and r filters, giving
its absolute r magnitude ``M_r`` and rest-frame ``g - r`` colour.

* GHOST hosts: the templates are fitted to the PS1 grizy Kron magnitudes at the transient's
  redshift (:func:`fit_ghost`).
* COSMOS2020 galaxies: their stored template weights (``cosmos2020_seds.parquet``) are used
  directly (:func:`restframe_from_weights`).

Magnitudes are AB; ``M = m - DM(z) + 2.5 log10(1 + z)``, with ``m`` the observed flux at the
redshifted band, so no separate K-correction is needed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import hostsed

#: PS1 filters of the GHOST photometry (SVO IDs).
PS1_SVO = {
    "g": "PAN-STARRS/PS1.g",
    "r": "PAN-STARRS/PS1.r",
    "i": "PAN-STARRS/PS1.i",
    "z": "PAN-STARRS/PS1.z",
    "y": "PAN-STARRS/PS1.y",
}

#: Rest-frame filters for M_r and g - r (SVO IDs).
REST_SVO = {"g": "SLOAN/SDSS.g", "r": "SLOAN/SDSS.r"}

#: GHOST class labels grouped into the three groups with grids.
CLASS_GROUPS = {
    "snia": ("SN Ia", "Ia"),
    "snii": ("SN II", "SN IIP", "SN IIn", "SN IIb", "II", "II P", "IIn", "IIb"),
    "snibc": ("SN Ib/c", "SN Ib", "SN Ic", "Ib", "Ic", "Ib/c"),
}

#: Fractional error added to every PS1 band (template mismatch), as for the COSMOS fits.
SYS_ERR = 0.05

#: Redshift step of the precomputed template band fluxes.
ZSTEP = 0.002


def ghost_path() -> Path:
    """Where the GHOST table is stored: ``$ELYNX_DATA_DIR/ghost/GHOST.csv``.

    Returns
    -------
    pathlib.Path
    """
    from elynx import DATA_DIR

    return DATA_DIR / "ghost" / "GHOST.csv"


def class_group(label: str) -> str | None:
    """The group (``snia``, ``snii``, ``snibc``) of a GHOST class label.

    Parameters
    ----------
    label : str
        GHOST ``TransientClass``.

    Returns
    -------
    str or None
        None for classes outside the three groups (including uncertain ones such as ``Ia?``).
    """
    for g, labels in CLASS_GROUPS.items():
        if label in labels:
            return g
    return None


def load_ghost(path: str | Path | None = None, zmax: float | None = None) -> pd.DataFrame:
    """GHOST hosts in the three class groups that have a transient redshift.

    Parameters
    ----------
    path : str or pathlib.Path or None, default None
        GHOST table; None: :func:`ghost_path`.
    zmax : float or None, default None
        Keep only transients below this redshift.

    Returns
    -------
    pandas.DataFrame
        ``name``, ``group``, ``z``, ``ra``, ``dec``, PS1 ``mag_<b>`` and ``err_<b>`` (NaN where
        missing).
    """
    cols = ["TransientName", "TransientClass", "TransientRedshift", "raMean", "decMean"]
    cols += [f"{b}KronMag" for b in PS1_SVO] + [f"{b}KronMagErr" for b in PS1_SVO]
    d = pd.read_csv(path or ghost_path(), usecols=cols, low_memory=False)
    out = pd.DataFrame(
        {
            "name": d["TransientName"].astype(str),
            "group": d["TransientClass"].astype(str).map(class_group),
            "z": pd.to_numeric(d["TransientRedshift"], errors="coerce"),
            "ra": pd.to_numeric(d["raMean"], errors="coerce"),
            "dec": pd.to_numeric(d["decMean"], errors="coerce"),
        }
    )
    for b in PS1_SVO:
        m = pd.to_numeric(d[f"{b}KronMag"], errors="coerce")
        e = pd.to_numeric(d[f"{b}KronMagErr"], errors="coerce")
        ok = (m > 0) & (m < 30) & (e > 0) & (e < 1)
        out[f"mag_{b}"] = m.where(ok)
        out[f"err_{b}"] = e.where(ok)
    keep = out["group"].notna() & (out["z"] > 0) & np.isfinite(out["ra"])
    if zmax is not None:
        keep &= out["z"] < zmax
    return out[keep].reset_index(drop=True)


def _rest_matrix(z_template: float, rest: dict) -> np.ndarray:
    """Each template's mean f_nu through the rest-frame filters (shape (n_bands, N_TEMPLATES))."""
    twave, fnu = hostsed.template_fnu(z_template)
    out = np.empty((len(rest), hostsed.N_TEMPLATES))
    for k, (w, t) in enumerate(rest.values()):
        f = np.array([np.interp(w, twave, row) for row in fnu])
        kern = t / w
        out[k] = np.trapezoid(f * kern, w, axis=1) / np.trapezoid(kern, w)
    return out


def restframe_from_weights(
    weights: np.ndarray,
    z: np.ndarray,
    z_template: np.ndarray,
    cosmology,
    rest_bands: dict[str, str] | None = None,
) -> pd.DataFrame:
    """Rest-frame absolute magnitudes (by default ``M_g``, ``M_r``) and ``g - r`` of galaxies.

    From their 13 template weights.

    Parameters
    ----------
    weights : numpy.ndarray
        Shape (n, 13), in the units of :func:`elynx.hostsed.host_sed` (microjansky).
    z : numpy.ndarray
        Each galaxy's redshift (sets its distance), shape (n,).
    z_template : numpy.ndarray
        Redshift at which its templates were taken (the fit's), shape (n,).
    cosmology : astropy.cosmology.FLRW
        For the distance modulus.
    rest_bands : dict of str to str or None, default None
        Rest-frame filters (band name to SVO ID); None: SDSS g and r (``REST_SVO``).

    Returns
    -------
    pandas.DataFrame
        ``M_<band>`` for each band, and ``g_r`` when both g and r are included; NaN where the
        weights are missing or the flux is not positive.
    """
    weights = np.asarray(weights, float)
    z = np.asarray(z, float)
    zt = np.asarray(z_template, float)
    rest = hostsed.svo_filters(rest_bands or REST_SVO, "SDSS")
    grid = np.arange(0.0, np.nanmax(zt) + 2 * ZSTEP, ZSTEP)
    mats = np.stack([_rest_matrix(zz, rest) for zz in grid])  # (nz, 2, nt)
    j = np.clip((zt / ZSTEP).astype(int), 0, len(grid) - 2)
    frac = ((zt - grid[j]) / ZSTEP)[:, None, None]
    amat = (1 - frac) * mats[j] + frac * mats[j + 1]
    flux = np.einsum("nbt,nt->nb", amat, weights)  # observed f_nu [uJy] at the redshifted band
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.where(flux > 0, 23.9 - 2.5 * np.log10(flux), np.nan)
    dm = np.asarray(cosmology.distmod(np.clip(z, 1e-5, None)).value)
    absm = m - dm[:, None] + 2.5 * np.log10(1 + z)[:, None]
    out = pd.DataFrame({f"M_{b}": absm[:, k] for k, b in enumerate(rest)})
    if "M_g" in out and "M_r" in out:
        out["g_r"] = out["M_g"] - out["M_r"]
    return out


def fit_fluxes(
    flux: np.ndarray,
    err: np.ndarray,
    z: np.ndarray,
    filters: dict,
    zstep: float = ZSTEP,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit fluxes at known redshifts with the 13 templates (non-negative least squares).

    Parameters
    ----------
    flux, err : numpy.ndarray
        Fluxes and errors [uJy], shape (n, n_bands); NaN where missing.
    z : numpy.ndarray
        Redshifts, shape (n,).
    filters : dict
        Filter curves, in the order of the flux columns (:func:`elynx.hostsed.svo_filters`).
    zstep : float, default ZSTEP
        Redshift step of the precomputed band fluxes (interpolated linearly in between).

    Returns
    -------
    coef : numpy.ndarray
        Template weights, shape (n, 13); NaN when fewer than 3 bands or the fit failed.
    chi2 : numpy.ndarray
        Chi-squared of each fit.
    nbands : numpy.ndarray
        Bands used.
    grid : numpy.ndarray
        The redshift grid.
    mats : numpy.ndarray
        Band flux of each template on the grid, shape (len(grid), n_bands, 13).
    """
    from scipy.optimize import nnls

    z = np.asarray(z, float)
    grid = np.arange(0.0, np.nanmax(z) + 2 * zstep, zstep)
    mats = np.stack([hostsed.band_matrix(zz, filters) for zz in grid])
    n = len(z)
    coef = np.full((n, hostsed.N_TEMPLATES), np.nan)
    chi2 = np.full(n, np.nan)
    nb = np.zeros(n, int)
    for i in range(n):
        j = min(int(z[i] / zstep), len(grid) - 2)
        frac = (z[i] - grid[j]) / zstep
        amat = (1 - frac) * mats[j] + frac * mats[j + 1]
        ok = np.isfinite(flux[i]) & np.isfinite(err[i]) & (err[i] > 0)
        nb[i] = ok.sum()
        if nb[i] < 3:
            continue
        s = np.abs(amat[ok]).max(axis=0)
        s[s == 0] = 1.0
        try:
            c, _ = nnls(amat[ok] / s / err[i, ok, None], flux[i, ok] / err[i, ok], maxiter=5000)
        except RuntimeError:
            continue
        coef[i] = c / s
        chi2[i] = float(np.sum(((amat[ok] @ coef[i] - flux[i, ok]) / err[i, ok]) ** 2))
    return coef, chi2, nb, grid, mats


def fit_ghost(hosts: pd.DataFrame, ebv: np.ndarray, sys_err: float = SYS_ERR) -> pd.DataFrame:
    """Fit GHOST hosts' PS1 photometry with the 13 templates at the transient's redshift.

    Parameters
    ----------
    hosts : pandas.DataFrame
        From :func:`load_ghost`.
    ebv : numpy.ndarray
        Milky Way E(B-V) at each host, shape (n,).
    sys_err : float, default 0.05
        Fractional error added to every band.

    Returns
    -------
    pandas.DataFrame
        ``c00`` .. ``c12`` (weights, NaN when fewer than 3 bands), ``chi2`` and ``nbands``.
    """
    filters = hostsed.svo_filters(PS1_SVO, "PS1")
    piv = np.array(
        [np.sqrt(np.trapezoid(t * w, w) / np.trapezoid(t / w, w)) for w, t in filters.values()]
    )
    import extinction

    a_ebv = extinction.fitzpatrick99(piv, 3.1, 3.1)
    mag = hosts[[f"mag_{b}" for b in PS1_SVO]].to_numpy(float) - np.asarray(ebv)[:, None] * a_ebv
    merr = hosts[[f"err_{b}" for b in PS1_SVO]].to_numpy(float)
    flux = 10 ** (-0.4 * (mag - 23.9))
    err = np.sqrt((0.4 * np.log(10) * merr * flux) ** 2 + (sys_err * flux) ** 2)
    coef, chi2, nb = fit_fluxes(flux, err, hosts["z"].to_numpy(float), filters)[:3]
    out = pd.DataFrame(coef, columns=[f"c{k:02d}" for k in range(hostsed.N_TEMPLATES)])
    out["chi2"] = chi2
    out["nbands"] = nb
    return out


# ---------------------------------------------------------------------------------------------
# Weight grids
# ---------------------------------------------------------------------------------------------

#: Bin edges of the grids: absolute r magnitude and rest-frame g - r.
MR_EDGES = np.arange(-24.0, -11.99, 0.5)
GR_EDGES = np.arange(-0.3, 1.21, 0.1)

#: Packaged grids (made by ``scripts/build_ghost_grids.py``).
GRID_FILE = Path(__file__).with_name("ghost_grids.json")


def _smooth(h: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian smoothing of a 2-D histogram, in bins (edges treated as empty)."""
    from scipy.ndimage import gaussian_filter

    return gaussian_filter(h, sigma, mode="constant") if sigma > 0 else h


def build_grid(
    host_mr: np.ndarray,
    host_gr: np.ndarray,
    field_mr: np.ndarray,
    field_gr: np.ndarray,
    field_weight: np.ndarray | None = None,
    sigma: float = 1.0,
    min_field: float = 1e-4,
    max_weight: float = 100.0,
    faint_mr: float | None = None,
) -> np.ndarray:
    """A weight grid: how much more often a galaxy hosts the class than galaxies in general.

    Parameters
    ----------
    host_mr, host_gr : numpy.ndarray
        ``M_r`` and ``g - r`` of the observed hosts.
    field_mr, field_gr : numpy.ndarray
        The same for a sample of galaxies in general.
    field_weight : numpy.ndarray or None, default None
        Weight of each field galaxy (1 / V_max for a flux-limited sample); None: all 1.
    sigma : float, default 1.0
        Smoothing of both histograms, in bins.
    min_field : float, default 1e-4
        Cells where the field share is below this get the weight of the nearest cell above it.
    max_weight : float, default 100.0
        Upper limit, relative to the field-weighted mean (which is set to 1).
    faint_mr : float or None, default None
        Faintest ``M_r`` where the field sample is well measured. Fainter rows take that row's
        weight times the galaxy's light relative to it (10^(-0.4 dM)): a galaxy's chance of
        hosting a supernova follows its size, and too few field galaxies are seen there to say
        more. None: no change.

    Returns
    -------
    numpy.ndarray
        Shape (len(MR_EDGES) - 1, len(GR_EDGES) - 1).
    """
    from scipy.ndimage import distance_transform_edt

    def hist(x, y, w=None):
        ok = np.isfinite(x) & np.isfinite(y)
        h, _, _ = np.histogram2d(
            np.clip(x[ok], MR_EDGES[0], MR_EDGES[-1] - 1e-6),
            np.clip(y[ok], GR_EDGES[0], GR_EDGES[-1] - 1e-6),
            [MR_EDGES, GR_EDGES],
            weights=None if w is None else w[ok],
        )
        return h / h.sum()

    fw = None if field_weight is None else np.asarray(field_weight, float)
    host = _smooth(hist(np.asarray(host_mr), np.asarray(host_gr)), sigma)
    field = _smooth(hist(np.asarray(field_mr), np.asarray(field_gr), fw), sigma)
    good = field >= min_field
    ratio = np.where(good, host / np.where(good, field, 1.0), np.nan)
    # cells with too few field galaxies take the nearest well-measured cell's weight
    idx = distance_transform_edt(~good, return_distances=False, return_indices=True)
    ratio = ratio[tuple(idx)]
    if faint_mr is not None:
        centres = 0.5 * (MR_EDGES[:-1] + MR_EDGES[1:])
        k = int(np.clip(np.searchsorted(MR_EDGES, faint_mr, "right") - 1, 0, len(centres) - 1))
        fainter = np.arange(len(centres)) > k
        ratio[fainter] = ratio[k] * 10 ** (-0.4 * (centres[fainter] - centres[k]))[:, None]
    ratio /= float(np.sum(ratio * field))  # field-weighted mean = 1
    return np.clip(ratio, 0.0, max_weight)


def grid_weight(grid: np.ndarray, mr: np.ndarray, gr: np.ndarray) -> np.ndarray:
    """Look up a weight grid at galaxies' ``M_r`` and ``g - r``.

    Colours outside the grid take the edge column. Galaxies fainter than the grid take the
    faintest row times their light relative to it (10^(-0.4 dM)), as :func:`build_grid` does
    below ``faint_mr``; brighter ones take the brightest row.

    Parameters
    ----------
    grid : numpy.ndarray
        From :func:`build_grid`.
    mr, gr : numpy.ndarray
        The galaxies' ``M_r`` and ``g - r``.

    Returns
    -------
    numpy.ndarray
        Weights; 0 where ``M_r`` or ``g - r`` is missing.
    """
    mr, gr = np.asarray(mr, float), np.asarray(gr, float)
    ok = np.isfinite(mr) & np.isfinite(gr)
    i = np.clip(
        np.searchsorted(MR_EDGES, np.where(ok, mr, 0.0), "right") - 1, 0, grid.shape[0] - 1
    )
    j = np.clip(
        np.searchsorted(GR_EDGES, np.where(ok, gr, 0.0), "right") - 1, 0, grid.shape[1] - 1
    )
    last = 0.5 * (MR_EDGES[-2] + MR_EDGES[-1])
    fade = np.where(ok & (mr > MR_EDGES[-1]), 10 ** (-0.4 * (np.where(ok, mr, last) - last)), 1.0)
    return np.where(ok, grid[i, j] * fade, 0.0)


def load_grids(path: str | Path | None = None) -> dict[str, np.ndarray]:
    """The packaged GHOST weight grids, by name (``ghost_snia``, ``ghost_snii``, ``ghost_snibc``).

    Parameters
    ----------
    path : str or pathlib.Path or None, default None
        Grid file; None: :data:`GRID_FILE`.

    Returns
    -------
    dict of str to numpy.ndarray
    """
    import json

    d = json.loads(Path(path or GRID_FILE).read_text())
    if d["mr_edges"] != MR_EDGES.round(6).tolist() or d["gr_edges"] != GR_EDGES.round(6).tolist():
        raise ValueError(f"{path or GRID_FILE}: bin edges differ from elynx.ghost's")
    return {k: np.asarray(v, float) for k, v in d["grids"].items()}
