"""Noise from the host galaxy's light under the transient (issue #31).

With ``host_noise: true`` in a run file, the host's light inside each visit's PSF adds Poisson
noise to the transient's flux, as ``HOSTLIB_MSKOPT: 2`` did in ELAsTiCC (there for LSST only;
here for every survey, user decision on PR #76):

- the host is a round exponential disk with its catalogue half-light radius r_e (the one
  ``HOSTGAL_DDLR`` is measured in, so r_e = ``HOSTGAL_SNSEP`` / ``HOSTGAL_DDLR``);
- its surface brightness at the transient's offset r is F / (2 pi h^2) exp(-r / h), with
  h = r_e / 1.678, where F is the host's flux in the band: its COSMOS2020 u..Ks magnitudes
  (shifted to the transient's distance as ``HOSTGAL_MAG_*`` are) interpolated in log wavelength
  at the band's mean wavelength; or, when the run makes host spectra (``hosts: {sed: true}``,
  issues #78 and #116), the host's spectrum passed through the band's filter curve;
- the light inside the PSF is that brightness times the PSF's effective area (``psf_footprint``,
  in pixels, times the pixel scale squared), at most F;
- converted to electrons with the visit's zero point; its square root is added in quadrature to
  the flux error, and a Gaussian of that width (own random numbers) to the flux.

The host light inside the PSF is stored per point as ``SIM_HOSTGAL_PSFFLUXCAL``.
"""

from __future__ import annotations

import numpy as np

from elynx.host_images import HOST_SED_BANDS

#: Wavelengths [Angstrom] the host spectrum is evaluated on for host noise: 912 A to 6 um,
#: 4000 points evenly spaced in log wavelength (0.05% apart).
SPECTRUM_GRID = np.geomspace(912.0, 60000.0, 4000)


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


def host_band_mag_sed(spectrum: np.ndarray, passband) -> float:
    """Host AB magnitude in a band from its spectrum, through the band's filter curve.

    The photon-weighted mean f_nu over the band: integral of f_nu T / lambda over integral of
    T / lambda.

    Parameters
    ----------
    spectrum : numpy.ndarray
        Observed f_nu [microjansky] on :data:`SPECTRUM_GRID` (:func:`host_info`).
    passband : lightcurvelynx Passband
        The band (its ``transmission_table``: wavelength [Angstrom], transmission).

    Returns
    -------
    float
        NaN if the band reaches outside :data:`SPECTRUM_GRID` or the flux is not positive.
    """
    tab = np.asarray(passband.transmission_table, float)
    w, t = tab[:, 0], np.clip(tab[:, 1], 0.0, None)
    use = t > 0
    if not use.any() or w[use].min() < SPECTRUM_GRID[0] or w[use].max() > SPECTRUM_GRID[-1]:
        return float("nan")
    w, t = w[use], t[use]
    fnu = np.interp(np.log(w), np.log(SPECTRUM_GRID), spectrum)
    k = t / w
    f = float(np.trapezoid(fnu * k, w) / np.trapezoid(k, w))  # microjansky
    return 23.9 - 2.5 * np.log10(f) if f > 0 else float("nan")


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


def host_info(head: dict, library, use_spectrum: bool = False) -> dict | None:
    """What host noise needs for one object, from its HEAD values and the host library.

    Parameters
    ----------
    head : dict
        ``HOSTGAL_OBJID``, ``HOSTGAL_SNSEP``, ``HOSTGAL_DDLR`` and ``HOSTGAL_MAG_r``; with
        ``use_spectrum`` also ``SIM_HOSTSED_C00``..``C12``, ``SIM_HOSTSED_ZTEMPL`` and
        ``SIM_REDSHIFT_CMB``.
    library : elynx.hosts.HostLibrary
    use_spectrum : bool, default False
        Take the host's band fluxes from its spectrum (runs with ``hosts: {sed: true}``).

    Returns
    -------
    dict or None
        ``sed`` (u..Ks magnitudes at the transient's distance), ``r`` and ``r_e`` [arcsec],
        and with ``use_spectrum`` ``spectrum`` (observed f_nu [microjansky] on
        :data:`SPECTRUM_GRID`; None if the host has no fitted spectrum); None for hostless
        objects.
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
    out = {"sed": lib + dm, "r": sep, "r_e": sep / ddlr}
    if use_spectrum:
        from elynx import hostsed

        zt = float(head.get(hostsed.ZTEMPLATE_COLUMN, -999))
        w = np.array([float(head.get(c, -999)) for c in hostsed.WEIGHT_COLUMNS])
        out["spectrum"] = (
            hostsed.host_sed(w, float(head[hostsed.REDSHIFT_COLUMN]), SPECTRUM_GRID, z_template=zt)
            if zt > -900 and np.all(w > -900)
            else None
        )
    return out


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
    spec = host.get("spectrum")
    for b in np.unique(filt):
        m = filt == b
        mag = host_band_mag_sed(spec, s.passbands[b]) if spec is not None else float("nan")
        if not np.isfinite(mag):  # no spectrum, or the band is outside it
            mag = host_band_mag(host["sed"], waves[b])
        hflux[m] = host_psf_flux_njy(mag, host["r"], host["r_e"], area[m])
    njy_per_e = 10 ** (-0.4 * (np.asarray(zeropt, float) - 31.4))
    sigma = np.sqrt(np.clip(hflux / njy_per_e, 0.0, None)) * njy_per_e
    sigma = np.nan_to_num(sigma)
    return flux + rng.normal(0.0, 1.0, len(flux)) * sigma, np.sqrt(err**2 + sigma**2), hflux
