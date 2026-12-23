"""A different atmosphere for every visit of a made-up ground survey (issue #57).

Without this, a made-up ground survey has one atmosphere (#55): its filter curves are multiplied
once by the transmission at one airmass and water vapour column (:mod:`elynx.atmosphere`). With
``atmosphere: {per_visit: true}`` in the survey's card (or ``atmosphere_per_visit: true`` in the
run file, for every made-up ground survey), each visit has its own conditions:

* **Airmass** from the site's latitude, the object's declination and the hour angle. The hour
  angle is drawn once per object and night, inside the range where the airmass stays below
  ``airmass_limit`` (2.0), and then moves with the clock during the night. An object that never
  gets that high is seen at its lowest airmass (at transit), up to 3.0.
* **Water vapour** once per survey and night (log-normal around the survey's value, scatter
  ``pwv_night_sigma``), with a straight drift of up to ``pwv_drift`` (10%) across the night.
  It is shared by every object seen that night.

**Real surveys (issue #172).** LSST and ZTF record each visit's airmass in their schedules, and
ATLAS's made-up schedule gives it from each unit's site and the time. With
``atmosphere_per_visit_real: true`` in the run file (their files' ``visit_atmosphere``
section), that airmass is used instead of a drawn one (see :func:`build_real`). PS1 and DECam,
whose made-up schedules have none, get it drawn as above from their site's latitude. A standard
atmosphere already in the curves (LSST, PS1, DECam, ATLAS) is divided out first; ZTF's have none.

**Calibration on stars.** A real pipeline calibrates each visit on stars in the image, which
removes the grey part of the extinction. Only the colour-dependent part is left. So the
reported flux is the flux through the visit's curve times the factor that puts a G-type star
(the Sun, CALSPEC ``sun_mod_001``; ``scripts/fetch_star_spectrum.py``) back on the survey's
standard curve. The true flux (``SIM_FLUXCAL_TRUE``) stays the standard curve's.

**Speed.** Synthetic photometry is linear in the filter curve. Each band's curve, for any
condition, is written as a weighted sum of the curves at six fixed conditions
(:data:`BASIS_CONDITIONS`; least squares, with the weights on a grid of conditions). The
simulator computes an object's flux through the six curves once and mixes them per visit. Over
all 224 ground bands of made-up sets A and B, the mix is within 0.04% of the exact band flux
(stars of 2,500 to 40,000 K, airmass 1 to 3, water vapour 2.3 to 10 mm).
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from functools import cache
from typing import Any

import numpy as np

from elynx import DATA_DIR

#: (airmass, water vapour [mm]) of the six curves every visit's curve is mixed from.
BASIS_CONDITIONS = ((1.0, 2.3), (1.0, 10.0), (1.8, 2.3), (1.8, 10.0), (3.0, 2.3), (3.0, 10.0))
AIRMASS_GRID = np.linspace(1.0, 3.0, 21)
PWV_GRID = np.linspace(2.3, 10.0, 6)
AIRMASS_MAX = 3.0
#: absolute site latitudes drawn for surveys without one [degrees]: those of large observatories
LATITUDE_RANGE = (19.0, 40.0)
STAR_FILE = "stars/sun_mod_001.fits"
SIDEREAL_DEG_PER_DAY = 360.9856

DEFAULTS: dict[str, Any] = {
    "per_visit": False,
    "latitude": None,
    "airmass_limit": 2.0,
    "pwv_night_sigma": 0.4,
    "pwv_drift": 0.1,
}


@cache
def star_spectrum() -> tuple[np.ndarray, np.ndarray]:
    """The calibration star's spectrum: the Sun from CALSPEC.

    Returns
    -------
    wave : numpy.ndarray
        Angstrom.
    fnu : numpy.ndarray
        f_nu, arbitrary units (only ratios are used).

    Raises
    ------
    FileNotFoundError
        When the file hasn't been downloaded.
    """
    from astropy.io import fits

    p = DATA_DIR / STAR_FILE
    if not p.exists():
        raise FileNotFoundError(
            f"{p} is missing: run `python scripts/fetch_star_spectrum.py` (per-visit atmosphere)"
        )
    with fits.open(p) as h:
        d = h[1].data
        wave = np.asarray(d["WAVELENGTH"], float)
        flam = np.asarray(d["FLUX"], float)
    return wave, flam * wave**2


def site_latitude(label: str) -> float:
    """A made-up site latitude for a survey that doesn't give one (fixed by its label).

    Parameters
    ----------
    label : str
        The survey's label.

    Returns
    -------
    float
        Degrees, between 19 and 40 north or south.
    """
    rng = np.random.default_rng([zlib.crc32(label.encode()), zlib.crc32(b"site latitude")])
    lat = rng.uniform(*LATITUDE_RANGE)
    return float(round(lat if rng.random() < 0.5 else -lat, 2))


def airmass(lat_deg: float, dec_deg: float, ha_deg: np.ndarray) -> np.ndarray:
    """Airmass (sec of the zenith angle) of a star; ``inf`` below the horizon.

    Parameters
    ----------
    lat_deg : float
        Site latitude.
    dec_deg : float
        Declination.
    ha_deg : numpy.ndarray
        Hour angle [degrees].

    Returns
    -------
    numpy.ndarray
    """
    lat, dec, ha = np.radians(lat_deg), np.radians(dec_deg), np.radians(ha_deg)
    cz = np.sin(lat) * np.sin(dec) + np.cos(lat) * np.cos(dec) * np.cos(ha)
    with np.errstate(divide="ignore"):
        return np.where(cz > 0, 1.0 / np.where(cz > 0, cz, 1.0), np.inf)


def airmass_at(
    mjd: np.ndarray, ra: np.ndarray, dec: np.ndarray, lat_deg: float, lon_deg: float
) -> np.ndarray:
    """Airmass of fields at given times from a site (made-up schedules of ATLAS and BlackGEM).

    The hour angle is the local sidereal time (GMST from the MJD, good to well under a degree)
    minus the right ascension.

    Parameters
    ----------
    mjd, ra, dec : numpy.ndarray
        Times [MJD, UTC] and field centres [degrees].
    lat_deg, lon_deg : float
        Site latitude and east longitude [degrees].

    Returns
    -------
    numpy.ndarray
        Airmass, capped at 10 (``inf`` below the horizon becomes 10).
    """
    gmst = 280.46061837 + 360.98564736629 * (np.asarray(mjd, float) - 51544.5)
    ha = (gmst + lon_deg - np.asarray(ra, float) + 180.0) % 360.0 - 180.0
    return np.minimum(airmass(lat_deg, np.asarray(dec, float), ha), 10.0)  # type: ignore[arg-type]


def hour_angle_limit(lat_deg: float, dec_deg: float, x_limit: float) -> float:
    """Largest hour angle [degrees] where the airmass stays below ``x_limit``.

    0 when the object never gets that high (it is then observed at transit), 180 when it
    always is.

    Parameters
    ----------
    lat_deg, dec_deg : float
        Degrees.
    x_limit : float

    Returns
    -------
    float
    """
    lat, dec = np.radians(lat_deg), np.radians(dec_deg)
    den = np.cos(lat) * np.cos(dec)
    if den <= 0:
        return 0.0
    c = (1.0 / x_limit - np.sin(lat) * np.sin(dec)) / den
    if c >= 1:
        return 0.0
    if c <= -1:
        return 180.0
    return float(np.degrees(np.arccos(c)))


def _photon_mean(wave: np.ndarray, curve: np.ndarray, fnu: np.ndarray) -> tuple[float, float]:
    """Numerator and denominator of the photon-weighted mean f_nu through a curve."""
    k = curve / wave
    return float(np.trapezoid(fnu * k, wave)), float(np.trapezoid(k, wave))


@dataclass
class VisitAtmosphere:
    """Per-visit atmosphere of one made-up ground survey (see the module docstring).

    Attributes
    ----------
    label : str
        The survey.
    bands : tuple of str
        Bands whose curve gets the atmosphere (not those whose curve already includes it).
    basis : list
        One LightCurveLynx ``PassbandGroup`` per basis condition, over ``bands``.
    norm : dict
        Band -> (6,) photon-weighted integral of each basis curve (its normalisation).
    coef : dict
        Band -> interpolator of the six weights on (airmass, water vapour).
    star_num : dict
        Band -> (6,) the star's photon-weighted flux integral through each basis curve.
    star_std : dict
        Band -> the star's flux through the standard curve (the survey's fixed atmosphere).
    latitude : float
        Site latitude [degrees].
    pwv_mm : float
        The survey's typical water vapour [mm].
    settings : dict
        ``airmass_limit``, ``pwv_night_sigma``, ``pwv_drift``.
    airmass_column : str or None
        Real surveys (#172): the schedule column that holds each visit's airmass. None: the
        airmass comes from the site and the hour angle (made-up surveys).
    """

    label: str
    bands: tuple
    basis: list
    norm: dict
    coef: dict
    star_num: dict
    star_std: dict
    latitude: float
    pwv_mm: float
    settings: dict = field(default_factory=dict)
    airmass_column: str | None = None

    def conditions(
        self,
        dec: float,
        times: np.ndarray,
        rng: np.random.Generator,
        airmass_obs: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Airmass and water vapour of each visit of one object.

        Parameters
        ----------
        dec : float
            The object's declination [degrees].
        times : numpy.ndarray
            Visit MJDs (the survey's own time axis).
        rng : numpy.random.Generator
            The object's own random numbers (for the hour angles).
        airmass_obs : numpy.ndarray, optional
            Each visit's airmass from the schedule (real surveys). When given, it is used
            (capped at 3.0) and no hour angle is drawn.

        Returns
        -------
        airmass, pwv_mm : numpy.ndarray
        """
        times = np.asarray(times, float)
        night = np.floor(times).astype(np.int64)
        x_lim = float(self.settings.get("airmass_limit", DEFAULTS["airmass_limit"]))
        h_max = hour_angle_limit(self.latitude, dec, x_lim)
        x = np.empty(len(times))
        w = np.empty(len(times))
        sigma = float(self.settings.get("pwv_night_sigma", DEFAULTS["pwv_night_sigma"]))
        drift = float(self.settings.get("pwv_drift", DEFAULTS["pwv_drift"]))
        for n in np.unique(night):
            m = night == n
            t = times[m]
            if airmass_obs is None:
                ha = rng.uniform(-h_max, h_max) + (t - t.min()) * SIDEREAL_DEG_PER_DAY
                x[m] = np.clip(airmass(self.latitude, dec, ha), 1.0, AIRMASS_MAX)
            else:
                x[m] = np.clip(np.asarray(airmass_obs, float)[m], 1.0, AIRMASS_MAX)
            # water vapour: one value per survey and night, shared by all its objects
            r = np.random.default_rng([zlib.crc32(self.label.encode()), int(n) & 0xFFFFFFFF])
            level = self.pwv_mm * np.exp(sigma * r.standard_normal())
            slope = r.uniform(-drift, drift)
            w[m] = level * (1.0 + 2.0 * slope * (t - n - 0.5))
        return x, np.clip(w, PWV_GRID[0], PWV_GRID[-1])

    def weights(self, band: str, x: np.ndarray, w: np.ndarray) -> np.ndarray:
        """The six basis weights of each visit, shape (n, 6)."""
        pts = np.column_stack(
            [np.clip(x, AIRMASS_GRID[0], AIRMASS_GRID[-1]), np.clip(w, PWV_GRID[0], PWV_GRID[-1])]
        )
        return np.asarray(self.coef[band](pts))

    def calibrated_flux(
        self, filt: np.ndarray, x: np.ndarray, w: np.ndarray, basis_flux: np.ndarray
    ) -> np.ndarray:
        """Star-calibrated flux of each visit from the fluxes through the basis curves.

        Parameters
        ----------
        filt : numpy.ndarray
            Band of each visit (all in :attr:`bands`).
        x, w : numpy.ndarray
            Airmass and water vapour of each visit.
        basis_flux : numpy.ndarray
            (6, n) band fluxes through the basis curves (LightCurveLynx, normalised curves).

        Returns
        -------
        numpy.ndarray
            Same units as ``basis_flux``.
        """
        out = np.empty(len(filt))
        for b in np.unique(filt):
            m = filt == b
            c = self.weights(str(b), x[m], w[m])  # (n, 6)
            d = c * self.norm[str(b)]  # weight times each curve's normalisation
            den = d.sum(axis=1)
            flux = (d * basis_flux[:, m].T).sum(axis=1) / den
            star = (c * self.star_num[str(b)]).sum(axis=1) / den
            out[m] = flux * self.star_std[str(b)] / star
        return out


def build(cfg: dict, label: str, setup: dict, raw_curves: dict) -> VisitAtmosphere | None:
    """The per-visit atmosphere of a made-up survey, or None when it is off.

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    label : str
        The survey's label.
    setup : dict
        :func:`elynx.surveys.custom.band_setup` of the survey.
    raw_curves : dict
        Band -> filter curve without the atmosphere, (n, 2) Angstrom and throughput.

    Returns
    -------
    VisitAtmosphere or None
    """
    from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup

    from elynx.atmosphere import survey_atmosphere

    raw = cfg.get("atmosphere")
    std = survey_atmosphere(cfg)
    if not isinstance(raw, dict) or std is None or not raw.get("per_visit"):
        return None
    bands = tuple(b for b, v in setup.items() if v["atmosphere"] == "added")
    if not bands:
        return None
    settings = {k: raw.get(k, v) for k, v in DEFAULTS.items() if k not in ("per_visit",)}
    lat = settings.pop("latitude")
    lat = site_latitude(label) if lat is None else float(lat)
    basis_tabs, norm, coef, star_num, star_std = _fit(bands, raw_curves, std)
    basis = []
    for k in range(len(BASIS_CONDITIONS)):
        basis.append(
            PassbandGroup(
                given_passbands=[
                    Passband(
                        basis_tabs[b][k],
                        label,
                        b,
                        delta_wave=_band_value(cfg, b, "delta_wave", 10.0),
                        trim_quantile=_band_value(cfg, b, "trim_quantile", 1e-3),
                        units="A",
                    )
                    for b in bands
                ]
            )
        )
    return VisitAtmosphere(
        label=label,
        bands=bands,
        basis=basis,
        norm=norm,
        coef=coef,
        star_num=star_num,
        star_std=star_std,
        latitude=lat,
        pwv_mm=float(std["pwv_mm"]),
        settings=settings,
    )


#: settings of a real survey's per-visit atmosphere: the ``visit_atmosphere`` section of its file
REAL_DEFAULTS: dict[str, Any] = {
    "per_visit": False,
    "airmass_column": "airmass",
    "standard": None,
    "latitude": None,
    "pwv_mm": 4.3,
    "pwv_night_sigma": 0.4,
    "pwv_drift": 0.1,
    "airmass_limit": 2.0,
    "trim_quantile": 1e-3,
}
#: where the standard atmosphere lets less than this through, a real curve isn't divided by it
TRANSMISSION_FLOOR = 1e-3


def build_real(cfg: dict, survey: Any) -> VisitAtmosphere | None:
    """The per-visit atmosphere of a real ground survey (issue #172), or None when it is off.

    Each visit's airmass is the one its schedule records (``airmass_column``; LSST, ZTF and
    ATLAS's made-up schedule). With ``airmass_column: null`` (PS1 and DECam, whose made-up
    schedules have no airmass) it is drawn as for made-up surveys, from the site's ``latitude``,
    the object's declination and the hour angle (up to ``airmass_limit``). The water vapour is
    drawn per night as for made-up surveys. A survey whose curves already include a standard
    atmosphere (``standard: {airmass, pwv_mm}``, LSST's at airmass 1.2) has it divided out
    first, so each visit's curve is the survey's curve times the change from the standard to
    the visit's conditions. A survey whose curves have none (``standard: null``, ZTF's) gets
    the whole atmosphere of the visit. Either way the flux is calibrated on a G star back to
    the survey's own curve, so only the colour error is left.

    Parameters
    ----------
    cfg : dict
        The survey configuration; its ``visit_atmosphere`` section (:data:`REAL_DEFAULTS`).
    survey : elynx.surveys.base.SurveySetup
        The built survey (its passbands).

    Returns
    -------
    VisitAtmosphere or None
    """
    from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup

    from elynx.atmosphere import transmission

    raw = cfg.get("visit_atmosphere")
    if not isinstance(raw, dict) or not raw.get("per_visit"):
        return None
    st = {k: raw.get(k, v) for k, v in REAL_DEFAULTS.items()}
    if st["airmass_column"] is None and st["latitude"] is None:
        raise ValueError(
            f"{cfg.get('label', survey.name)}: visit_atmosphere needs a latitude "
            "when the schedule has no airmass (airmass_column: null)"
        )
    std_raw = st["standard"]
    std = (
        None
        if not isinstance(std_raw, dict)
        else {
            "airmass": float(std_raw.get("airmass", 1.2)),
            "pwv_mm": float(std_raw.get("pwv_mm", 4.3)),
        }
    )
    pbs = {pb.filter_name: pb for pb in survey.passbands.passbands.values()}
    bands = tuple(pbs)
    raw_curves = {}
    for b, pb in pbs.items():
        tab = np.asarray(pb.transmission_table, float)
        if std is not None:  # divide out the standard atmosphere already in the curve
            wave = np.union1d(tab[:, 0], np.arange(tab[0, 0], tab[-1, 0], 5.0))
            thr = np.interp(wave, tab[:, 0], tab[:, 1])
            t = transmission(wave, std["airmass"], std["pwv_mm"])
            thr = np.where(t > TRANSMISSION_FLOOR, thr / np.maximum(t, TRANSMISSION_FLOOR), 0.0)
            tab = np.column_stack([wave, thr])
        raw_curves[b] = tab
    basis_tabs, norm, coef, star_num, star_std = _fit(bands, raw_curves, std)
    trim = st["trim_quantile"]
    basis = [
        PassbandGroup(
            given_passbands=[
                Passband(
                    basis_tabs[b][k],
                    pbs[b].survey,
                    b,
                    delta_wave=pbs[b].delta_wave,
                    trim_quantile=None if trim is None else float(trim),
                    units="A",
                )
                for b in bands
            ]
        )
        for k in range(len(BASIS_CONDITIONS))
    ]
    lat = st["latitude"]
    return VisitAtmosphere(
        label=str(cfg.get("label", survey.name)),
        bands=bands,
        basis=basis,
        norm=norm,
        coef=coef,
        star_num=star_num,
        star_std=star_std,
        latitude=float("nan") if lat is None else float(lat),
        pwv_mm=float(st["pwv_mm"]),
        settings={k: st[k] for k in ("pwv_night_sigma", "pwv_drift", "airmass_limit")},
        airmass_column=None if st["airmass_column"] is None else str(st["airmass_column"]),
    )


def _fit(bands: tuple, raw_curves: dict, std: dict | None) -> tuple:
    """Basis curves, mixing weights and star fluxes of each band.

    Parameters
    ----------
    bands : tuple of str
    raw_curves : dict
        Band -> filter curve without the atmosphere, (n, 2) Angstrom and throughput.
    std : dict or None
        The standard atmosphere (``airmass``, ``pwv_mm``) of the survey's own curves; None when
        its curves have no atmosphere (the standard curve is then the raw one).

    Returns
    -------
    tuple
        ``basis_tabs, norm, coef, star_num, star_std`` (see :class:`VisitAtmosphere`).
    """
    from scipy.interpolate import RegularGridInterpolator

    from elynx.atmosphere import transmission

    sw, sf = star_spectrum()
    basis_tabs: dict = {b: [] for b in bands}
    norm, coef, star_num, star_std = {}, {}, {}, {}
    for b in bands:
        tab = np.asarray(raw_curves[b], float)
        # the grid of elynx.atmosphere.apply: at least every 5 Angstrom (narrow lines)
        wave = np.union1d(tab[:, 0], np.arange(tab[0, 0], tab[-1, 0], 5.0))
        thr = np.interp(wave, tab[:, 0], tab[:, 1])
        fstar = np.interp(wave, sw, sf, left=0.0, right=0.0)
        curves = np.array([thr * transmission(wave, x, w) for x, w in BASIS_CONDITIONS])
        basis_tabs[b] = [np.column_stack([wave, c]) for c in curves]
        means = [_photon_mean(wave, c, fstar) for c in curves]
        star_num[b] = np.array([m[0] for m in means])
        norm[b] = np.array([m[1] for m in means])
        std_curve = thr if std is None else thr * transmission(wave, std["airmass"], std["pwv_mm"])
        n, d = _photon_mean(wave, std_curve, fstar)
        star_std[b] = n / d
        sq = np.sqrt(1.0 / wave)  # photon weighting
        a = (curves * sq).T
        grid = np.empty((len(AIRMASS_GRID), len(PWV_GRID), len(BASIS_CONDITIONS)))
        for i, x in enumerate(AIRMASS_GRID):
            for j, w in enumerate(PWV_GRID):
                grid[i, j] = np.linalg.lstsq(a, thr * transmission(wave, x, w) * sq, rcond=None)[0]
        coef[b] = RegularGridInterpolator((AIRMASS_GRID, PWV_GRID), grid)
    return basis_tabs, norm, coef, star_num, star_std


def _band_value(cfg: dict, band: str, key: str, default: Any = None) -> Any:
    from elynx.surveys.custom import _band_value as bv

    return bv(cfg, band, key, default)
