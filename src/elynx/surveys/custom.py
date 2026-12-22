"""Made-up surveys: a survey described entirely by one YAML file (``builder: custom``).

A made-up survey has its own filters, schedule and telescope. Like DECam or Euclid it is
*location free*: each object is observed with probability ``coverage``, and an observed object is
put in one of many copies ("field groups") of the schedule, so objects see different visit dates.
A visit table (``table:``) can be given instead of a generated schedule.

Depth is either **given** (``depth`` per band, as for the real surveys) or **computed** from the
telescope: the electrons a source makes (aperture and filter curve), the sky (``sky_mag``), the
PSF, the read noise and the dark current. Never both: a band with ``depth`` and an explicit
``sky_mag`` is computed from the properties and a warning is logged if the two depths disagree
by more than ``depth_tolerance`` (0.2 mag).

The filter curves are the telescope, camera and detector throughput. A ground survey with an
``atmosphere`` (airmass and water vapour; issue #55) has its curves multiplied by the atmosphere's
transmission (:mod:`elynx.atmosphere`), unless a band's curve already includes it. Surveys without
the key (all surveys made before #55, such as sets A and B) have none: their curves are used as
they are, so they behave as whole-system curves.

See ``docs/madeup_surveys.md`` for every option, and ``elynx make-surveys`` for random surveys.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.obstable.obs_table import ObsTable

from elynx import DATA_DIR
from elynx.surveys.base import SurveySetup

if TYPE_CHECKING:
    from typing import Any

logger = logging.getLogger(__name__)

# electrons per second from an AB = 0 source, per m^2 of collecting area and per unit of
# integral(T dlambda / lambda): 3631 Jy / h
AB0_PHOTONS = 3631e-26 / 6.62607015e-34

# Dark-sky surface brightness [AB mag / arcsec^2] against wavelength [Angstrom]. Ground: a dark
# site at zenith (LSST values in ugrizy, Ivezic et al. 2019; JHK from typical Paranal values
# converted to AB). Space: zodiacal light at moderate ecliptic latitude (a solar spectrum with
# V(AB) about 22.6; Aldering 2001, Leinert et al. 1998). Approximate: set ``sky_mag`` to change.
SKY_GROUND = np.array(
    [
        [3000, 23.2],
        [3670, 23.05],
        [4830, 22.25],
        [6220, 21.2],
        [7550, 20.46],
        [8690, 19.61],
        [9710, 18.6],
        [12500, 16.8],
        [16500, 15.3],
        [22000, 14.9],
    ]
)
SKY_SPACE = np.array(
    [
        [2000, 26.0],
        [3500, 24.3],
        [4500, 23.1],
        [5500, 22.6],
        [6500, 22.4],
        [8000, 22.3],
        [10000, 22.3],
        [12000, 22.4],
        [16000, 22.6],
        [22000, 23.0],
        [30000, 23.8],
        [50000, 23.0],
    ]
)
# Wavelength ranges [Angstrom] where the atmosphere lets light through (optical; J; H; K).
ATMOSPHERE_WINDOWS = [
    (3200.0, 10600.0),
    (11000.0, 13500.0),
    (14500.0, 18200.0),
    (19500.0, 24000.0),
]


# ----------------------------------------------------------------------------- filters
def _tophat(center: float, width: float, edge: float, peak: float) -> np.ndarray:
    """A top-hat with soft (half-cosine) edges ``edge`` Angstrom wide; ``width`` at half height."""
    edge = max(float(edge), 1.0)
    lo, hi = center - width / 2.0, center + width / 2.0
    w = np.arange(lo - edge, hi + edge + 1.0, min(edge / 4.0, 10.0))
    t = np.ones_like(w)
    for side, x0 in ((-1, lo), (1, hi)):
        d = side * (w - x0) / edge  # -0.5 .. 0.5 inside the edge
        ramp = 0.5 - 0.5 * np.sin(np.pi * np.clip(d, -0.5, 0.5))
        t = np.minimum(t, ramp)
    return np.column_stack([w, peak * t])


def _tilted(
    center: float, width: float, edge_lo: float, edge_hi: float, tilt: float, peak: float
) -> np.ndarray:
    """A lopsided top-hat with soft edges of different widths.

    The throughput rises (``tilt`` > 0) or falls (``tilt`` < 0) across the band; the highest
    point is ``peak``.
    """
    lo_e, hi_e = max(float(edge_lo), 1.0), max(float(edge_hi), 1.0)
    lo, hi = center - width / 2.0, center + width / 2.0
    w = np.arange(lo - lo_e, hi + hi_e + 1.0, min(min(lo_e, hi_e) / 4.0, 10.0))
    t = np.ones_like(w)
    for side, x0, edge in ((-1, lo, lo_e), (1, hi, hi_e)):
        d = side * (w - x0) / edge
        t = np.minimum(t, 0.5 - 0.5 * np.sin(np.pi * np.clip(d, -0.5, 0.5)))
    t = t * np.clip(1.0 + tilt * (w - center) / width, 0.05, None)
    return np.column_stack([w, peak * t / t.max()])


def _gaussian(center: float, width: float, peak: float) -> np.ndarray:
    """A Gaussian with full width at half maximum ``width``."""
    sig = width / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    w = np.arange(center - 4 * sig, center + 4 * sig + 1.0, max(sig / 20.0, 1.0))
    return np.column_stack([w, peak * np.exp(-0.5 * ((w - center) / sig) ** 2)])


def _real_curve(spec: dict) -> np.ndarray:
    """A real filter curve: ``svo`` (SVO ID), ``sncosmo`` (band name), or ``lsst`` (band)."""
    if "svo" in spec:
        from elynx.surveys.base import svo_passbands

        pb = svo_passbands("REAL", {"b": spec["svo"]}, delta_wave=None, trim_quantile=None)["b"]
        tab = np.asarray(pb.transmission_table, float)
    elif "sncosmo" in spec:
        import sncosmo

        bp = sncosmo.get_bandpass(spec["sncosmo"])
        tab = np.column_stack([bp.wave, bp.trans])
    elif "lsst" in spec:
        tab = np.loadtxt(DATA_DIR / "passbands" / "LSST" / f"{spec['lsst']}.dat")[:, :2]
        tab[:, 0] *= 10.0  # nm -> Angstrom
    else:
        raise ValueError(f"real filter needs svo, sncosmo or lsst: {spec}")
    return tab[np.argsort(tab[:, 0])]


def filter_curve(spec: dict) -> np.ndarray:
    """The throughput curve of one made-up band.

    Parameters
    ----------
    spec : dict
        ``shape`` is one of:

        * ``tophat``: ``center``, ``width`` (at half height) and ``edge`` (width of each soft
          edge, default 5% of ``width``) [Angstrom];
        * ``tilted``: like ``tophat``, with a separate ``edge_hi`` for the red edge and a
          ``tilt`` (throughput changes by ``tilt`` times the peak across ``width``; negative:
          falling towards the red);
        * ``gaussian``: ``center`` and ``width`` (full width at half maximum);
        * ``file``: ``path`` to a two-column text file (wavelength [Angstrom], throughput),
          relative to the data folder unless absolute;
        * ``real``: an existing filter (``svo``, ``sncosmo`` or ``lsst`` key), optionally moved by
          ``shift`` [Angstrom] and stretched by ``stretch`` about its mean wavelength; with
          ``normalize: true`` the curve is first scaled so its highest point is 1.

        ``peak`` (default 0.5 for the made shapes, 1 for ``file`` and ``real``) multiplies the
        curve: it is the whole system's efficiency at the top of the band.

    Returns
    -------
    numpy.ndarray
        [n, 2]: wavelength [Angstrom] and throughput (0-1).

    Raises
    ------
    ValueError
        For an unknown shape or a curve with no throughput.
    """
    shape = spec.get("shape", "tophat")
    if shape == "tophat":
        c, w = float(spec["center"]), float(spec["width"])
        tab = _tophat(c, w, float(spec.get("edge", 0.05 * w)), float(spec.get("peak", 0.5)))
    elif shape == "gaussian":
        tab = _gaussian(float(spec["center"]), float(spec["width"]), float(spec.get("peak", 0.5)))
    elif shape == "tilted":
        c, w = float(spec["center"]), float(spec["width"])
        e = float(spec.get("edge", 0.05 * w))
        tab = _tilted(
            c,
            w,
            e,
            float(spec.get("edge_hi", e)),
            float(spec.get("tilt", 0.0)),
            float(spec.get("peak", 0.5)),
        )
    elif shape in ("file", "real"):
        if shape == "file":
            p = Path(spec["path"])
            tab = np.loadtxt(p if p.is_absolute() else DATA_DIR / p)[:, :2]
            tab = tab[np.argsort(tab[:, 0])]
        else:
            tab = _real_curve(spec)
        tab = tab.copy()
        if spec.get("normalize"):
            tab[:, 1] /= np.max(tab[:, 1])
        mean = np.trapezoid(tab[:, 0] * tab[:, 1], tab[:, 0]) / np.trapezoid(tab[:, 1], tab[:, 0])
        tab[:, 0] = mean + (tab[:, 0] - mean) * float(spec.get("stretch", 1.0))
        tab[:, 0] += float(spec.get("shift", 0.0))
        tab[:, 1] *= float(spec.get("peak", 1.0))
    else:
        raise ValueError(f"unknown filter shape {shape!r}")
    tab[:, 1] = np.clip(tab[:, 1], 0.0, 1.0)
    if not np.any(tab[:, 1] > 0):
        raise ValueError(f"filter {spec} has no throughput")
    return tab


def curve_stats(tab: np.ndarray) -> dict:
    """Mean wavelength, width and photon-weighted integral of a curve.

    Parameters
    ----------
    tab : numpy.ndarray
        [n, 2]: wavelength [Angstrom] and throughput.

    Returns
    -------
    dict
        ``mean_A``, ``width_A`` (equivalent width: area / peak) and ``int_dlnl`` (integral of
        T d(lambda) / lambda, which sets the zero point).
    """
    w, t = tab[:, 0], tab[:, 1]
    area = np.trapezoid(t, w)
    return {
        "mean_A": float(np.trapezoid(w * t, w) / area),
        "width_A": float(area / t.max()),
        "int_dlnl": float(np.trapezoid(t / w, w)),
    }


def zp_per_sec(tab: np.ndarray, aperture_m: float, obstruction: float = 0.0) -> float:
    """AB magnitude that gives 1 electron per second through this telescope and filter.

    Parameters
    ----------
    tab : numpy.ndarray
        [n, 2] filter curve (whole system throughput).
    aperture_m : float
        Mirror diameter [m].
    obstruction : float, default 0.0
        Share of the mirror area blocked (secondary mirror and supports).

    Returns
    -------
    float
    """
    area = np.pi * (aperture_m / 2.0) ** 2 * (1.0 - obstruction)
    return float(2.5 * np.log10(area * AB0_PHOTONS * curve_stats(tab)["int_dlnl"]))


def default_sky_mag(tab: np.ndarray, site: str) -> float:
    """Dark-sky brightness [AB mag/arcsec^2] in a band, from ``SKY_GROUND`` or ``SKY_SPACE``.

    Parameters
    ----------
    tab : numpy.ndarray
        [n, 2] filter curve.
    site : {"ground", "space"}

    Returns
    -------
    float
    """
    sky = SKY_GROUND if site == "ground" else SKY_SPACE
    # average the sky flux over the band, weighted like a photon count
    w, t = tab[:, 0], tab[:, 1]
    f = 10 ** (-0.4 * np.interp(w, sky[:, 0], sky[:, 1]))
    return float(-2.5 * np.log10(np.trapezoid(f * t / w, w) / np.trapezoid(t / w, w)))


def atmosphere_fraction(tab: np.ndarray) -> float:
    """Share of a band's throughput inside the atmosphere's windows (``ATMOSPHERE_WINDOWS``).

    Parameters
    ----------
    tab : numpy.ndarray
        [n, 2] filter curve.

    Returns
    -------
    float
    """
    w, t = tab[:, 0], tab[:, 1]
    inside = np.zeros_like(w, bool)
    for lo, hi in ATMOSPHERE_WINDOWS:
        inside |= (w >= lo) & (w <= hi)
    return float(np.trapezoid(t * inside, w) / np.trapezoid(t, w))


def diffraction_fwhm_arcsec(wave_a: float, aperture_m: float) -> float:
    """Smallest possible PSF width (diffraction, 1.03 lambda / D) [arcsec].

    Parameters
    ----------
    wave_a : float
        Wavelength [Angstrom].
    aperture_m : float
        Mirror diameter [m].

    Returns
    -------
    float
    """
    return float(np.degrees(1.03 * wave_a * 1e-10 / aperture_m) * 3600.0)


def depth_5sigma(
    zp_mag_e: np.ndarray | float,
    sky_e: np.ndarray | float,
    n_eff: np.ndarray | float,
    read_noise: float,
    dark_e: np.ndarray | float,
) -> np.ndarray:
    """AB magnitude of a point source with S/N = 5 (source, sky, read and dark noise).

    Solves f^2 = 25 (f + n_eff B) for the source electrons f, with B the noise per pixel
    (sky + read^2 + dark), as in LightCurveLynx's Poisson noise model.

    Parameters
    ----------
    zp_mag_e : float or numpy.ndarray
        AB mag giving one electron in the exposure.
    sky_e : float or numpy.ndarray
        Sky electrons per pixel in the exposure.
    n_eff : float or numpy.ndarray
        Effective PSF area [pixels].
    read_noise : float
        Electrons per pixel.
    dark_e : float or numpy.ndarray
        Dark electrons per pixel in the exposure.

    Returns
    -------
    numpy.ndarray
    """
    b = np.asarray(sky_e, float) + read_noise**2 + np.asarray(dark_e, float)
    f = (25.0 + np.sqrt(625.0 + 100.0 * np.asarray(n_eff, float) * b)) / 2.0
    return np.asarray(zp_mag_e, float) - 2.5 * np.log10(f)


# ----------------------------------------------------------------------------- noise columns
class CustomObsTable(ObsTable):
    """ObsTable of a made-up survey: per-visit depth or sky, PSF, exposure and pixel scale.

    Required columns: ``time``, ``ra``, ``dec``, ``filter``, ``seeing`` (PSF FWHM, arcsec),
    ``exptime`` (s), ``pixel_scale`` (arcsec), ``zp_per_sec`` (AB mag giving 1 e-/s), and either
    ``maglim`` (given 5-sigma depth) or ``sky_mag`` (AB mag/arcsec^2) in every row. Survey
    values: ``read_noise`` and ``dark_current``.

    Rows with ``maglim`` get their sky from it (as ``MaglimObsTable`` does); rows with
    ``sky_mag`` get their depth from the sky. Both end with the same columns: ``zp`` (nJy per
    electron), ``zp_mag_e``, ``psf_footprint``, ``sky_bg_e`` and ``maglim``.
    """

    _default_survey_values = {
        **ObsTable._default_survey_values,
        "nexposure": 1,
        "zp_err_mag": 0.0,
        "dark_current": 0.0,
        "read_noise": 5.0,
        "radius": 1.0,
    }

    def _derive_noise_columns(self) -> None:
        if "zp" in self and "sky_bg_e" in self and "psf_footprint" in self:
            return
        from lightcurvelynx.astro_utils.mag_flux import mag2flux

        tab = self._table
        exptime = tab["exptime"].to_numpy(float)
        pix = tab["pixel_scale"].to_numpy(float)
        zp_mag_e = tab["zp_per_sec"].to_numpy(float) + 2.5 * np.log10(exptime)
        n_eff = GAUSS_EFF_AREA2FWHM_SQ * (tab["seeing"].to_numpy(float) / pix) ** 2
        read = float(self.survey_values["read_noise"])
        dark = float(self.survey_values["dark_current"]) * exptime
        maglim = tab["maglim"].to_numpy(float) if "maglim" in tab else np.full(len(tab), np.nan)
        sky_mag = tab["sky_mag"].to_numpy(float) if "sky_mag" in tab else np.full(len(tab), np.nan)
        given = np.isfinite(maglim)
        # sky from the given depth (a source at maglim has S/N = 5 exactly)
        f5 = 10.0 ** (-0.4 * (maglim - zp_mag_e))
        sky_given = np.clip((f5**2 / 25.0 - f5) / n_eff - read**2 - dark, 1e-3, None)
        # sky from its surface brightness, and the depth that follows
        sky_prop = 10.0 ** (-0.4 * (sky_mag - zp_mag_e)) * pix**2
        sky = np.where(given, sky_given, sky_prop)
        maglim = np.where(given, maglim, depth_5sigma(zp_mag_e, sky_prop, n_eff, read, dark))
        self.add_column("zp_mag_e", zp_mag_e, overwrite=True)
        self.add_column("zp", mag2flux(zp_mag_e), overwrite=True)
        self.add_column("psf_footprint", n_eff, overwrite=True)
        self.add_column("sky_bg_e", sky, overwrite=True)
        self.add_column("maglim", maglim, overwrite=True)


# ----------------------------------------------------------------------------- schedule
def _band_value(cfg: dict, band: str, key: str, default: object = None) -> Any:
    """A per-band value.

    From the band's entry, else the survey-wide value (a dict per band or one value), else
    ``default``.
    """
    b = (cfg.get("bands") or {}).get(band) or {}
    if key in b:
        return b[key]
    v = cfg.get(key, default)
    if isinstance(v, dict):
        return v.get(band, default)
    return v


def _visit_bands(bands: list[str], per_visit: int | str, k: int) -> list[str]:
    """The bands of visit ``k``: all of them, or ``per_visit`` bands in turn."""
    if per_visit in (None, "all") or int(per_visit) >= len(bands):
        return list(bands)
    n = int(per_visit)
    return [bands[(k * n + j) % len(bands)] for j in range(n)]


def _visit_times(cfg: dict, tier: dict, rng: np.random.Generator) -> np.ndarray:
    """Visit dates of one copy of a tier's schedule."""
    start = float(cfg.get("start_mjd", 60000.0))
    dur = float(cfg.get("duration_days", 1825.0))
    season = cfg.get("season_days")
    cad = float(tier.get("cadence_days", 3.0))
    scat = float(tier.get("cadence_scatter", 0.3))
    loss = float(tier.get("weather_loss", 0.0))
    t = start + rng.uniform(0, cad)
    out = []
    while t < start + dur:
        in_season = season is None or ((t - start) % 365.25) < float(season)
        if in_season and rng.uniform() >= loss:
            out.append(t)
        t += cad * float(np.clip(1.0 + scat * rng.normal(), 0.2, None))
    return np.asarray(out)


def make_schedule(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """The made-up survey's visit table, from its tiers (see the module description).

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    rng : numpy.random.Generator

    Returns
    -------
    pandas.DataFrame
        One row per exposure: time, ra, dec, filter, seeing, exptime, maglim or sky_mag,
        field_group.
    """
    bands = list(cfg["bands"])
    sscat = float(cfg.get("seeing_scatter", 0.15))
    dscat = float(cfg.get("depth_scatter", 0.2))
    skyscat = float(cfg.get("sky_scatter", 0.2))
    gap = float(cfg.get("band_gap_minutes", 15.0)) / 1440.0
    rows: list[tuple] = []
    for tname, tier in (cfg.get("tiers") or {"main": {}}).items():
        tier = tier or {}
        tb = [b for b in tier.get("bands", bands) if b in bands]
        escale = float(tier.get("exptime_scale", 1.0))
        doff = float(tier.get("depth_offset", 0.0))
        for g in range(int(tier.get("n_groups", 20))):
            for k, t in enumerate(_visit_times(cfg, tier, rng)):
                for j, b in enumerate(_visit_bands(tb, tier.get("bands_per_visit", "all"), k)):
                    depth = _band_value(cfg, b, "depth")
                    rows.append(
                        (
                            t + j * gap,
                            b,
                            float(_band_value(cfg, b, "seeing", 1.0))
                            * np.exp(rng.normal(0, sscat)),
                            float(_band_value(cfg, b, "exptime", 30.0)) * escale,
                            (float(depth) + doff + rng.normal(0, dscat))
                            if depth is not None
                            else np.nan,
                            rng.normal(0, skyscat),
                            f"{tname}_{g:04d}",
                        )
                    )
    df = pd.DataFrame(
        rows,
        columns=["time", "filter", "seeing", "exptime", "maglim", "sky_dmag", "field_group"],
    )
    df.insert(1, "ra", 0.0)
    df.insert(2, "dec", 0.0)
    return df


def _tier_weights(cfg: dict, groups: list[str]) -> dict:
    """Field-group probabilities: ``coverage`` split over the tiers by ``share``.

    For a visit table, ``coverage`` is split equally over its field groups.
    """
    if cfg.get("table"):
        cov = float(cfg.get("coverage", 1.0))
        w = {g: cov / len(groups) for g in groups}
        w["none"] = max(1.0 - cov, 0.0)
        return w
    tiers = cfg.get("tiers") or {"main": {}}
    cov = float(cfg.get("coverage", 1.0))
    share = {t: float((v or {}).get("share", 1.0)) for t, v in tiers.items()}
    tot = sum(share.values()) or 1.0
    w = {}
    for t in tiers:
        tg = [g for g in groups if g.rsplit("_", 1)[0] == t]
        for g in tg:
            w[g] = cov * share[t] / tot / len(tg)
    w["none"] = max(1.0 - sum(w.values()), 0.0)
    return w


# ----------------------------------------------------------------------------- the builder
def band_setup(cfg: dict) -> dict:
    """Filter curve, zero point, sky, pixel scale and saturation of every band.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    dict of str to dict
        Band -> ``curve`` (times the atmosphere, if any), ``zp_per_sec``, ``sky_mag``,
        ``pixel_scale``, ``saturation``, ``depth_given`` (bool), ``depth_computed``
        (median-conditions depth from the properties, or None when no sky is known) and
        ``atmosphere`` (``"added"``, ``"in the curve"`` or ``"none"``).
    """
    from elynx.atmosphere import apply, curve_includes_atmosphere, survey_atmosphere

    site = cfg.get("site", "ground")
    ap = float(cfg.get("aperture_m", 1.0))
    obst = float(cfg.get("obstruction", 0.0))
    atm = survey_atmosphere(cfg)
    out = {}
    for b, spec in cfg["bands"].items():
        curve = apply(filter_curve(spec or {}), atm, spec or {})
        zp = _band_value(cfg, b, "zp_per_sec")
        zp = float(zp) if zp is not None else zp_per_sec(curve, ap, obst)
        sky_given = _band_value(cfg, b, "sky_mag")
        sky = float(sky_given) if sky_given is not None else default_sky_mag(curve, site)
        pix = float(_band_value(cfg, b, "pixel_scale", 0.25))
        sat = _band_value(cfg, b, "saturation")
        depth = _band_value(cfg, b, "depth")
        exptime = float(_band_value(cfg, b, "exptime", 30.0))
        seeing = float(_band_value(cfg, b, "seeing", 1.0))
        n_eff = GAUSS_EFF_AREA2FWHM_SQ * (seeing / pix) ** 2
        zpe = zp + 2.5 * np.log10(exptime)
        computed = float(
            depth_5sigma(
                zpe,
                10 ** (-0.4 * (sky - zpe)) * pix**2,
                n_eff,
                float(cfg.get("read_noise", 5.0)),
                float(cfg.get("dark_current", 0.0)) * exptime,
            )
        )
        use_given = depth is not None and sky_given is None
        if depth is not None and sky_given is not None:
            tol = float(cfg.get("depth_tolerance", 0.2))
            if abs(computed - float(depth)) > tol:
                logger.warning(
                    f"{cfg.get('label')}: band {b}: given depth {float(depth):.2f} and the depth "
                    f"from the properties {computed:.2f} differ by more than {tol} mag; "
                    "using the properties"
                )
        out[b] = {
            "curve": curve,
            "zp_per_sec": zp,
            "sky_mag": sky,
            "pixel_scale": pix,
            "saturation": None if sat is None else float(sat),
            "depth_given": bool(use_given),
            "sky_explicit": sky_given is not None,
            "depth_computed": computed,
            "atmosphere": (
                "added"
                if atm is not None and not curve_includes_atmosphere(spec or {})
                else "in the curve"
                if site == "ground" and curve_includes_atmosphere(spec or {})
                else "none"
            ),
        }
    return out


def build_custom(cfg: dict) -> SurveySetup:
    """Build a made-up survey from its configuration (``builder: custom``).

    Parameters
    ----------
    cfg : dict
        The survey configuration (see ``docs/madeup_surveys.md``).

    Returns
    -------
    SurveySetup

    Raises
    ------
    ValueError
        When the configuration has no bands, or a visit table lacks columns.
    """
    if not cfg.get("bands"):
        raise ValueError(f"made-up survey {cfg.get('label')!r} has no bands")
    label = str(cfg.get("label", cfg.get("name", "CUSTOM"))).upper()
    setup = band_setup(cfg)
    rng = np.random.default_rng(cfg.get("cadence_seed", 0))
    if cfg.get("table"):
        p = Path(cfg["table"])
        p = p if p.is_absolute() else DATA_DIR / p
        table = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        missing = {"time", "filter"} - set(table.columns)
        if missing:
            raise ValueError(f"visit table {p} lacks columns {sorted(missing)}")
        table = table[table["filter"].astype(str).isin(list(setup))].copy()
        table["filter"] = table["filter"].astype(str)
        for col, key, dflt in (("seeing", "seeing", 1.0), ("exptime", "exptime", 30.0)):
            if col not in table:
                table[col] = [float(_band_value(cfg, b, key, dflt)) for b in table["filter"]]
        if "maglim" not in table:
            d = [_band_value(cfg, b, "depth") for b in table["filter"]]
            table["maglim"] = [np.nan if x is None else float(x) for x in d]
        table["sky_dmag"] = 0.0
        # with ra/dec (and no field_group) the table is a real footprint; otherwise the survey
        # is location free, with the table's field groups (or one group)
        spatial = "ra" in table and "dec" in table and "field_group" not in table
        if not spatial:
            table["ra"], table["dec"] = 0.0, 0.0
            if "field_group" not in table:
                table["field_group"] = "table"
            table["field_group"] = table["field_group"].astype(str)
    else:
        table = make_schedule(cfg, rng)
        spatial = False
    f = table["filter"].to_numpy(str)
    table["pixel_scale"] = [setup[b]["pixel_scale"] for b in f]
    table["zp_per_sec"] = [setup[b]["zp_per_sec"] for b in f]
    # bands with an explicit sky_mag are computed from the properties: drop any given depth.
    # Other visits keep their depth (from ``depth`` or the visit table); visits without one use
    # the sky (with its per-visit scatter).
    computed = np.array([setup[b]["sky_explicit"] for b in f])
    table.loc[computed, "maglim"] = np.nan
    table["sky_mag"] = np.array([setup[b]["sky_mag"] for b in f]) + table["sky_dmag"].to_numpy()
    table = table.drop(columns=["sky_dmag"]).sort_values("time").reset_index(drop=True)
    sat = {b: v["saturation"] for b, v in setup.items() if v["saturation"] is not None}
    obstable = CustomObsTable(
        table,
        read_noise=float(cfg.get("read_noise", 5.0)),
        dark_current=float(cfg.get("dark_current", 0.0)),
        zp_err_mag=float(cfg.get("zp_err_mag", 0.005)),
        radius=float(cfg.get("radius", 1.0)),
        survey_name=label,
        saturation_mags=sat or None,
    )
    passbands = PassbandGroup(
        given_passbands=[
            Passband(
                setup[b]["curve"],
                label,
                b,
                delta_wave=_band_value(cfg, b, "delta_wave", 10.0),
                trim_quantile=_band_value(cfg, b, "trim_quantile", 1e-3),
                units="A",
            )
            for b in setup
        ]
    )
    groups = sorted(table["field_group"].unique()) if not spatial else []
    from elynx.visit_atmosphere import build as build_visit_atmosphere

    visit_atm = build_visit_atmosphere(
        cfg, label, setup, {b: filter_curve(spec or {}) for b, spec in cfg["bands"].items()}
    )
    return SurveySetup(
        name=label,
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=not spatial,
        field_weights=_tier_weights(cfg, groups) if not spatial else {},
        snr_detect=float(cfg.get("snr_detect", 5.0)),
        min_visits=int(cfg.get("min_visits", 1)),
        truegrid=bool(cfg.get("truegrid", False)),
        visit_atmosphere=visit_atm,
        meta={
            "source": "made-up survey"
            + (f" (visit table {cfg['table']})" if cfg.get("table") else ""),
            "made_up": True,
            "pixel_scale": {b: v["pixel_scale"] for b, v in setup.items()},
            "band_setup": setup,
            "config": {k: v for k, v in cfg.items() if not k.startswith("_")},
        },
    )
