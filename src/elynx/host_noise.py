"""Noise from the host galaxy's light under the transient (issue #31).

With ``host_noise: true`` in a run file, the host's light inside each visit's PSF adds Poisson
noise to the transient's flux, as ``HOSTLIB_MSKOPT: 2`` did in ELAsTiCC (there for LSST only;
here for every survey, user decision on PR #76):

- the host is a round exponential disk with its catalogue half-light radius r_e (the one
  ``HOSTGAL_DDLR`` is measured in, so r_e = ``HOSTGAL_SNSEP`` / ``HOSTGAL_DDLR``);
- its surface brightness at the transient's offset r is F / (2 pi h^2) exp(-r / h), with
  h = r_e / 1.678, where F is the host's flux in the band: its COSMOS2020 u..Ks magnitudes
  (shifted to the transient's distance as ``HOSTGAL_MAG_*`` are) interpolated in log wavelength
  at the band's mean wavelength (until host spectra exist, issue #78);
- the light inside the PSF is that brightness times the PSF's effective area (``psf_footprint``,
  in pixels, times the pixel scale squared), at most F;
- converted to electrons with the visit's zero point; its square root is added in quadrature to
  the flux error, and a Gaussian of that width (own random numbers) to the flux.

The host light inside the PSF is stored per point as ``SIM_HOSTGAL_PSFFLUXCAL``.
"""

from __future__ import annotations

import numpy as np

from elynx.host_images import HOST_SED_BANDS


def band_wavelengths(passbands, filters) -> dict:
    """Transmission-weighted mean wavelength [Angstrom] of each band.

    Parameters
    ----------
    passbands : PassbandGroup
    filters : iterable of str

    Returns
    -------
    dict
    """
    out = {}
    for f in filters:
        pb = passbands[f]
        tab = np.asarray(pb.transmission_table, float)
        w, t = tab[:, 0], tab[:, 1]
        out[f] = float(np.sum(w * t) / np.sum(t)) if np.sum(t) > 0 else float(np.mean(w))
    return out


def host_band_mag(sed_mags: np.ndarray, wave: float) -> float:
    """Host AB magnitude at ``wave`` from its u..Ks magnitudes (log-wavelength interpolation).

    Parameters
    ----------
    sed_mags : numpy.ndarray
        Magnitudes in the bands of ``HOST_SED_BANDS`` (NaN or <= 0 where missing).
    wave : float
        Angstrom.

    Returns
    -------
    float
        NaN if the host has no magnitudes.
    """
    lam = np.log(np.fromiter(HOST_SED_BANDS.values(), float))
    m = np.asarray(sed_mags, float)
    ok = np.isfinite(m) & (m > 0) & (m < 50)
    if not ok.any():
        return float("nan")
    return float(np.interp(np.log(wave), lam[ok], m[ok]))


def host_psf_flux_njy(
    mag: float, r: float, r_e: float, psf_area_arcsec2: np.ndarray
) -> np.ndarray:
    """Host flux [nJy] inside the PSF at offset ``r`` from an exponential disk.

    Parameters
    ----------
    mag : float
        Host AB magnitude in the band.
    r, r_e : float
        Offset and half-light radius [arcsec].
    psf_area_arcsec2 : numpy.ndarray
        Effective PSF area of each visit.

    Returns
    -------
    numpy.ndarray
    """
    area = np.asarray(psf_area_arcsec2, float)
    if not (np.isfinite(mag) and r_e > 0):
        return np.zeros_like(area)
    total = 10 ** (-0.4 * (mag - 31.4))
    h = r_e / 1.678
    sb = total / (2 * np.pi * h * h) * np.exp(-r / h)
    return np.minimum(np.nan_to_num(sb * area), total)


def pixel_scale_per_row(s, idx: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Pixel scale [arcsec] of each visit: a ``pixel_scale`` column, the survey value, or meta.

    Parameters
    ----------
    s : SurveySetup
    idx : numpy.ndarray
    filt : numpy.ndarray of str

    Returns
    -------
    numpy.ndarray
        NaN where the survey gives none.
    """
    ot = s.obstable
    try:
        if "pixel_scale" in ot._table.columns:
            return np.asarray(ot._table["pixel_scale"].to_numpy(float)[idx], float)
    except AttributeError:
        pass
    v = getattr(ot, "survey_values", {}).get("pixel_scale")
    if v is None:
        v = s.meta.get("pixel_scale")
    if v is None:
        return np.full(len(idx), np.nan)
    if isinstance(v, dict):
        return np.array([float(v.get(str(f), np.nan)) for f in filt])
    return np.full(len(idx), float(v))


def psf_area_arcsec2(s, idx: np.ndarray, filt: np.ndarray) -> np.ndarray:
    """Effective PSF area [arcsec^2] of each visit (NaN if unknown).

    Parameters
    ----------
    s : SurveySetup
    idx : numpy.ndarray
    filt : numpy.ndarray of str

    Returns
    -------
    numpy.ndarray
    """
    if s.name.upper().startswith("ROMAN"):
        npix = s.obstable.get_value_per_row("N_Eff_Pix", indices=idx)
    else:
        npix = s.obstable.get_value_per_row("psf_footprint", indices=idx, default=np.nan)
    return np.asarray(npix, float) * pixel_scale_per_row(s, idx, filt) ** 2


def host_info(head: dict, library) -> dict | None:
    """What host noise needs for one object, from its HEAD values and the host library.

    Parameters
    ----------
    head : dict
        ``HOSTGAL_OBJID``, ``HOSTGAL_SNSEP``, ``HOSTGAL_DDLR`` and ``HOSTGAL_MAG_r``.
    library : elynx.hosts.HostLibrary

    Returns
    -------
    dict or None
        ``sed`` (u..Ks magnitudes at the transient's distance), ``r`` and ``r_e`` [arcsec];
        None for hostless objects.
    """
    objid = int(head.get("HOSTGAL_OBJID", -9))
    ddlr, sep = float(head.get("HOSTGAL_DDLR", -9)), float(head.get("HOSTGAL_SNSEP", -9))
    mag_r = float(head.get("HOSTGAL_MAG_r", -999))
    if objid < 0 or ddlr <= 0 or sep < 0 or not (0 < mag_r < 50):
        return None
    row = library.row_by_id(objid)
    if row is None:
        return None
    lib = np.array([row[c] for c in HOST_SED_BANDS], float)
    dm = mag_r - float(row["hsc_r_mag_auto"])  # HOSTGAL_MAG_* = library + distance shift
    return {"sed": lib + dm, "r": sep, "r_e": sep / ddlr}


def apply_host_noise(
    s, host: dict, flux: np.ndarray, err: np.ndarray, filt, idx, zeropt: np.ndarray, rng
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Add the host's Poisson noise to one survey's points.

    Parameters
    ----------
    s : SurveySetup
    host : dict
        From :func:`host_info`.
    flux, err : numpy.ndarray
        Noisy flux and error [nJy].
    filt, idx : numpy.ndarray
        Band and observation row of each point.
    zeropt : numpy.ndarray
        AB magnitude of one electron, per point.
    rng : numpy.random.Generator
        Own random numbers for this noise.

    Returns
    -------
    flux, err, host_psf_flux : numpy.ndarray
        New flux and error [nJy] and the host light inside the PSF [nJy].
    """
    filt = np.asarray(filt).astype(str)
    area = psf_area_arcsec2(s, idx, filt)
    waves = band_wavelengths(s.passbands, np.unique(filt))
    hflux = np.zeros(len(flux))
    for b in np.unique(filt):
        m = filt == b
        hflux[m] = host_psf_flux_njy(
            host_band_mag(host["sed"], waves[b]), host["r"], host["r_e"], area[m]
        )
    njy_per_e = 10 ** (-0.4 * (np.asarray(zeropt, float) - 31.4))
    sigma = np.sqrt(np.clip(hflux / njy_per_e, 0.0, None)) * njy_per_e
    sigma = np.nan_to_num(sigma)
    return flux + rng.normal(0.0, 1.0, len(flux)) * sigma, np.sqrt(err**2 + sigma**2), hflux
