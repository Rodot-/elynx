"""Which hosts get a spectroscopic redshift (issue #37).

Two models, chosen with ``hosts.specz.model``:

* ``simple`` (the default): a host brighter than ``mag_limit`` (r band) gets a spec-z with
  chance ``efficiency``, anywhere on the sky.
* ``tides``: the host-redshift programme of TiDES, the 4MOST Time-Domain Extragalactic Survey
  (Frohmaier et al. 2025, Sec. 3.5). A host gets a spec-z when

  - the object is in the 4MOST footprint (``dec_max``, ``b_min``);
  - its LSST light curve passes the TiDES selection: detected above ``nsigma`` in at least
    ``nbands`` of g, r, i, z over at least ``nnights`` nights; brightened and then faded in at
    least ``nrise_fall`` of those bands; and then undetected for at least ``faded_days``
    while LSST kept observing;
  - the host is no fainter than ``mag_max`` in r;
  - and a success draw passes, with chance ``1 / (1 + exp((r - m50) / tau))``.

TiDES assumes every host that reaches its signal-to-noise limit gets a redshift and gives no
success curve for hosts; the default ``m50`` and ``tau`` here are elynx's choice (PR #134), from
4MOST reaching r = 22.5 galaxies in one hour and TiDES stacking visits. ELAsTiCC's own 4MOST
efficiency files are not public (issue #135).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

#: Defaults of ``hosts.specz`` for ``model: tides``.
TIDES_DEFAULTS: dict = {
    "survey": "LSST",
    "bands": ["g", "r", "i", "z"],
    "nsigma": 5.0,
    "nbands": 3,
    "nnights": 2,
    "nrise_fall": 2,
    "faded_days": 50.0,
    "mag_max": 24.0,
    "m50": 23.5,
    "tau": 0.3,
    "dec_max": 5.0,
    "b_min": 15.0,
}

#: PHOTFLAG bit of a detection (as in ``simulate.PHOTFLAG_DETECT``).
_DETECT = 4096


def tides_settings(cfg: dict | None) -> dict:
    """``hosts.specz`` settings with the TiDES defaults filled in."""
    out = dict(TIDES_DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if k in TIDES_DEFAULTS})
    return out


def galactic_latitude(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Galactic latitude in degrees of ICRS positions in degrees."""
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra=np.asarray(ra, float), dec=np.asarray(dec, float), unit="deg", frame="icrs")
    return np.asarray(c.galactic.b.deg)


def in_footprint(
    ra: np.ndarray, dec: np.ndarray, dec_max: float = 5.0, b_min: float = 15.0
) -> np.ndarray:
    """True where a position is in the 4MOST extragalactic footprint used here."""
    dec = np.asarray(dec, float)
    return (dec < dec_max) & (np.abs(galactic_latitude(ra, dec)) > b_min)


def host_success(mag_r: np.ndarray, m50: float = 23.5, tau: float = 0.3) -> np.ndarray:
    """Chance that a targeted host yields a redshift.

    The sigmoid of Frohmaier et al. 2025 (Eq. 2) with a maximum efficiency of 1.
    """
    x = np.clip((np.asarray(mag_r, float) - m50) / tau, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(x))


def tides_host_selected(phot: pd.DataFrame, settings: dict | None = None) -> bool:
    """Whether one object's light curve passes the TiDES-Hosts selection.

    Parameters
    ----------
    phot : pandas.DataFrame
        The object's photometry, with ``SURVEY``, ``BAND``, ``MJD``, ``FLUXCAL``, ``FLUXCALERR``
        and ``PHOTFLAG`` columns (any surveys; only ``settings["survey"]`` is used).
    settings : dict, optional
        ``hosts.specz`` settings; missing ones take :data:`TIDES_DEFAULTS`.

    Returns
    -------
    bool
        True when the object was detected well enough, rose and faded in enough bands, and
        then stayed undetected for ``faded_days`` while still observed.
    """
    s = tides_settings(settings)
    p = phot[(phot["SURVEY"] == s["survey"]) & phot["BAND"].isin(s["bands"])]
    if p.empty:
        return False
    mjd = p["MJD"].to_numpy(float)
    flux = p["FLUXCAL"].to_numpy(float)
    err = p["FLUXCALERR"].to_numpy(float)
    band = p["BAND"].to_numpy()
    det = (p["PHOTFLAG"].to_numpy(int) & _DETECT) > 0

    # 1. detected above nsigma in >= nbands bands over >= nnights nights
    sig = (err > 0) & (flux > s["nsigma"] * err)
    if len(set(band[sig])) < s["nbands"] or len(set(np.floor(mjd[sig]))) < s["nnights"]:
        return False

    # 2. brightened then faded: in a band, the brightest detection has a fainter one on each side
    n_rf = 0
    for b in set(band[det]):
        m = det & (band == b)
        order = np.argsort(mjd[m])
        f = flux[m][order]
        k = int(np.argmax(f))
        if 0 < k < len(f) - 1 and f[:k].min() < f[k] and f[k + 1 :].min() < f[k]:
            n_rf += 1
    if n_rf < s["nrise_fall"]:
        return False

    # 3. then undetected (in any of the survey's bands) for faded_days while it kept observing
    q = phot[phot["SURVEY"] == s["survey"]]
    q_mjd = q["MJD"].to_numpy(float)
    q_det = (q["PHOTFLAG"].to_numpy(int) & _DETECT) > 0
    return bool(q_mjd.max() - q_mjd[q_det].max() >= s["faded_days"])
