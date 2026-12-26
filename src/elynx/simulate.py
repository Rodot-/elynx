"""Multi-survey simulation driver built on LightCurveLynx components.

LightCurveLynx's ``simulate_lightcurves`` assumes one absolute time axis shared by all
surveys.  Because Rubin, ZTF, PS1 and Roman observe in different years, this driver
re-implements the (simple) per-object loop so that each object gets an independent
time shift per survey, while still using LightCurveLynx for everything physical:
models / effects (``evaluate_bandfluxes``), passbands, ObsTables (pointings, spatial
search, noise columns, saturation) and noise models (``apply_noise``).

Time conventions
----------------
* The *reference* survey (first in the list, normally Rubin) defines the common time
  axis (``MJD`` in the outputs); its shift is 0.
* For every other survey ``s`` and object, ``tshift_s = t0_native_s - t0``, i.e. native
  survey MJD = ``MJD + tshift_s``.  Native MJDs are kept in the PHOT table
  (``MJD_NATIVE``) and the shifts in HEAD (``SIM_TSHIFT_<SURVEY>``).
"""

from __future__ import annotations

import logging
import time
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

import elynx
from elynx.bogus import settings as bogus_settings
from elynx.detection import detection_rng
from elynx.gw import gw_settings, gw_snr
from elynx.host_noise import apply_host_noise, host_info
from elynx.lensing import WeakLensing
from elynx.models.factory import LABEL, ModelSpec
from elynx.models.sed_extension import extended_share

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

    from elynx.hosts import HostLibrary, MWDust
    from elynx.rates import RedshiftSampler
    from elynx.surveys.base import SurveySetup

logger = logging.getLogger(__name__)

NJY_TO_FLUXCAL = 10 ** (-0.4 * (31.4 - 27.5))  # FLUXCAL has ZP = 27.5 (SNANA convention)
PHOTFLAG_DETECT = 4096
PHOTFLAG_TRIGGER = 2048
PHOTFLAG_SATURATED = 1024


@dataclass
class SimContext:
    """Everything a worker needs to simulate batches of one class.

    Parameters
    ----------
    class_cfg : dict
        Class configuration.
    spec : ModelSpec
        The class's model.
    surveys : list of Survey
    cfg : dict
        Run configuration.
    cosmo : astropy.cosmology.FlatLambdaCDM
    zrange : tuple of float
        (z_min, z_max) of the class.
    hosts : HostLibrary, optional
    dust : MWDust, optional
    band_ok_cache : dict, default {}
        Filled while running: which bands are covered by the model at which redshift.
    zsampler : RedshiftSampler, optional
    """

    class_cfg: dict
    spec: ModelSpec
    surveys: list
    cfg: dict
    cosmo: FlatLambdaCDM
    zrange: tuple
    hosts: HostLibrary | None = None
    dust: MWDust | None = None
    band_ok_cache: dict = field(default_factory=dict)
    zsampler: RedshiftSampler | None = None


# ----------------------------------------------------------------------------- sky positions
def sample_positions(
    ctx: SimContext, n: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Random sky positions inside the run's sky area.

    Uniform on the sphere between ``sky.dec_min`` and ``sky.dec_max``, away from the Galactic
    plane by at least ``sky.min_abs_gal_lat`` degrees.

    Parameters
    ----------
    ctx : SimContext
    n : int
    rng : numpy.random.Generator

    Returns
    -------
    ra, dec : numpy.ndarray
        Degrees.
    """
    sky = ctx.cfg.get("sky", {})
    dmin, dmax = sky.get("dec_min", -90.0), sky.get("dec_max", 90.0)
    min_b = sky.get("min_abs_gal_lat", 0.0)
    ras, decs = [], []
    need = n
    for _ in range(200):
        m = max(4 * need, 50)
        ra = rng.uniform(0, 360, m)
        dec = np.degrees(
            np.arcsin(rng.uniform(np.sin(np.radians(dmin)), np.sin(np.radians(dmax)), m))
        )
        ok = np.ones(m, bool)
        if min_b > 0:
            from astropy.coordinates import SkyCoord

            b = SkyCoord(ra=ra, dec=dec, unit="deg").galactic.b.deg
            ok &= np.abs(b) >= min_b
        for s in ctx.surveys:
            if s.kind == "survey" and not s.location_free and ok.any():
                cnt = np.zeros(m, int)
                cnt[ok] = s.coverage_counts(ra[ok], dec[ok])
                ok &= cnt >= s.min_visits
        ras.append(ra[ok])
        decs.append(dec[ok])
        need = n - sum(len(r) for r in ras)
        if need <= 0:
            break
    ra, dec = np.concatenate(ras)[:n], np.concatenate(decs)[:n]
    if len(ra) < n:
        raise RuntimeError("Could not find enough positions inside the joint survey footprint.")
    return ra, dec


# ----------------------------------------------------------------------------- helpers
def passband_rest_ok(pb: Any, z: float, wave_range: tuple, min_cov: float) -> bool:
    """Say whether the model covers enough of a passband at redshift ``z``.

    Parameters
    ----------
    pb : Passband
    z : float
    wave_range : tuple of float
        Rest-frame wavelength range of the model [Angstrom].
    min_cov : float
        Share of the passband's transmission that must fall inside it.

    Returns
    -------
    bool
    """
    waves = pb.waves
    trans = pb.normalized_system_response[:, 1]
    rest = waves / (1.0 + z)
    inside = (rest >= wave_range[0]) & (rest <= wave_range[1])
    tot = np.trapezoid(trans, waves)
    return bool(tot > 0 and np.trapezoid(trans * inside, waves) / tot >= min_cov)


def counted_detections(phot: pd.DataFrame, bogus: dict | None) -> np.ndarray:
    """The detections that count for the trigger and the detection window.

    Points detected only because of a false detection (``SIM_BOGUS`` = 1, issue #90) count only
    with ``bogus.count_for_trigger``; a real detection with a false one on top (2) counts.

    Parameters
    ----------
    phot : pandas.DataFrame
        Photometry with ``DETECT`` (and ``SIM_BOGUS`` when there are false detections).
    bogus : dict or None
        The run's bogus settings (:func:`elynx.bogus.settings`).

    Returns
    -------
    numpy.ndarray of bool
    """
    if len(phot) == 0:
        return np.zeros(0, bool)
    det = phot["DETECT"].to_numpy(bool)
    if "SIM_BOGUS" in phot and not (bogus or {}).get("count_for_trigger", False):
        det = det & (phot["SIM_BOGUS"].fillna(0).to_numpy() != 1)
    return det


def find_trigger(
    times: np.ndarray, detected: np.ndarray, min_det: int, min_sep: float
) -> float | None:
    """The MJD at which the trigger condition is first met.

    Parameters
    ----------
    times : numpy.ndarray
        MJDs of the observations.
    detected : numpy.ndarray
        bool per observation.
    min_det : int
        Detections needed.
    min_sep : float
        Days the detections must span.

    Returns
    -------
    float or None
        None if the condition is never met.
    """
    t = np.sort(times[detected])
    if len(t) < min_det:
        return None
    if min_det <= 1:
        return t[0]
    for k in range(min_det - 1, len(t)):
        if t[k] - t[0] >= min_sep:
            # require min_det detections spanning at least min_sep days
            return t[k]
    return None


def obs_zeropoint_mag(survey: SurveySetup, idx: np.ndarray) -> np.ndarray:
    """AB magnitude that gives 1 electron (SNANA-like ZEROPT) for some observations.

    Parameters
    ----------
    survey : Survey
    idx : numpy.ndarray
        Observation rows.

    Returns
    -------
    numpy.ndarray
    """
    zp = survey.obstable.get_value_per_row("zp", indices=idx)
    if survey.name.upper().startswith("ROMAN"):
        zp = zp / survey.obstable.get_value_per_row("exptime", indices=idx)
    return 31.4 - 2.5 * np.log10(zp)


def obs_noise_columns(s: SurveySetup, idx: np.ndarray) -> dict:
    """Noise columns of some observations.

    Used for the PHOT columns and for the survey cards (``elynx.cards``), so both use the same
    formulas.

    Parameters
    ----------
    s : Survey
    idx : numpy.ndarray
        Observation rows.

    Returns
    -------
    dict of str to numpy.ndarray
        PSF_SIG1 [pixels], SKY_SIG [electrons per pixel], ZEROPT [AB mag for 1 electron] and
        EXPTIME [s].
    """
    psf = s.obstable.get_value_per_row("psf_footprint", indices=idx, default=np.nan)
    if s.name.upper().startswith("ROMAN"):
        psf = s.obstable.get_value_per_row("N_Eff_Pix", indices=idx)
        sky = np.sqrt(
            s.obstable.calculate_skynoise(
                s.obstable.get_value_per_row("exptime", indices=idx),
                s.obstable.safe_get_survey_value("zodi_level"),
                s.obstable.get_value_per_row("zodi_countrate_min", indices=idx),
                s.obstable.get_value_per_row("thermal_countrate", indices=idx),
            )
        )
    else:
        sky = np.sqrt(s.obstable.get_value_per_row("sky_bg_e", indices=idx, default=np.nan))
    return {
        "PSF_SIG1": np.sqrt(np.asarray(psf, float) / (4 * np.pi)),
        "SKY_SIG": np.asarray(sky, float),
        "ZEROPT": obs_zeropoint_mag(s, idx),
        "EXPTIME": np.asarray(s.obstable.get_value_per_row("exptime", indices=idx), np.float32),
    }


def observe(
    s: SurveySetup,
    spec: ModelSpec,
    state: Any,
    params_i: dict,
    t_common: np.ndarray,
    t_native: np.ndarray,
    filt: np.ndarray,
    idx: np.ndarray,
    rng: np.random.Generator,
    det_key: tuple | None = None,
    host: dict | None = None,
    dec: float | None = None,
) -> pd.DataFrame:
    """Noisy photometry of one object.

    Parameters
    ----------
    s : Survey
        The survey.
    spec : ModelSpec
        The class's model.
    state : object
        The model's sampled state (from ``spec.sample``).
    params_i : dict
        This object's parameters.
    t_common : numpy.ndarray
        Times on the run's reference time axis [MJD].
    t_native : numpy.ndarray
        The same times on the survey's own axis [MJD].
    filt : array-like of str
        Filter of each observation.
    idx : numpy.ndarray
        Observation rows of the survey.
    rng : numpy.random.Generator
    det_key : tuple, optional
        Identifies the object for the detection draws when the survey has a detection
        efficiency (their own random numbers, see :func:`elynx.detection.detection_rng`), and
        for host noise.
    host : dict, optional
        Host light for host noise (:func:`elynx.host_noise.host_info`); None: no host noise.
    dec : float, optional
        The object's declination [degrees]; sets the airmass when the survey has a per-visit
        atmosphere drawn from the site (made-up surveys, :mod:`elynx.visit_atmosphere`; 0 if
        not given).

    Returns
    -------
    pandas.DataFrame
        One row per observation: the PHOT columns (FLUXCAL, FLUXCALERR, true flux, detection
        and saturation flags, noise columns, ...). With a detection efficiency also
        ``SIM_DETECT_PROB``, each point's detection probability; with false detections
        (:mod:`elynx.bogus`) ``SIM_BOGUS``; with real/bogus scores (:mod:`elynx.rb_score`)
        ``SIM_RB``.
    """
    flux_true = spec.flux(s.passbands, t_common, filt, state, params_i)
    extra: dict = {}
    model_range = getattr(spec, "model_wave_range", None)
    if getattr(spec, "sed_extension", None) is not None and model_range is not None:
        # share of each band past the model's red edge (run option sed_extension, issue #32)
        z_i = float(np.ravel(spec.model.get_param(state, "redshift"))[0])
        red = float(model_range(params_i)[1])
        share = {f: extended_share(s.passbands[f], z_i, red) for f in set(filt)}
        extra["SIM_SEDEXT"] = np.array([share[f] for f in filt], float)
    # per-visit atmosphere (made-up ground surveys #57; LSST and ZTF #172): the measured flux is
    # the flux through the visit's curve, calibrated on a G star; SIM_FLUXCAL_TRUE stays the
    # standard curve's
    flux_obs = flux_true
    va = getattr(s, "visit_atmosphere", None)
    if va is not None:
        ff = np.asarray(filt).astype(str)
        m = np.isin(ff, va.bands)
        if m.any():
            if det_key is None:
                raise ValueError(f"{s.name}: a per-visit atmosphere needs det_key")
            x_obs = None
            if getattr(va, "airmass_column", None):  # real surveys: the schedule's airmass (#172)
                x_obs = np.asarray(s.obstable[va.airmass_column], float)[np.asarray(idx)[m]]
            xm, wm = va.conditions(
                0.0 if dec is None else float(dec),
                np.asarray(t_native, float)[m],
                detection_rng(*det_key, s.name, "atmosphere"),
                airmass_obs=x_obs,
            )
            basis = np.array(
                [spec.flux(g, np.asarray(t_common)[m], ff[m], state, params_i) for g in va.basis]
            )
            flux_obs = np.asarray(flux_true, float).copy()
            flux_obs[m] = va.calibrated_flux(ff[m], xm, wm, basis)
            x, w = np.full(len(ff), np.nan), np.full(len(ff), np.nan)
            x[m], w[m] = xm, wm
            with np.errstate(divide="ignore", invalid="ignore"):
                dmag = np.where(
                    m & (flux_true > 0) & (flux_obs > 0),
                    -2.5 * np.log10(flux_obs / np.where(flux_true > 0, flux_true, 1.0)),
                    np.nan,
                )
            extra.update({"SIM_AIRMASS": x, "SIM_PWV_MM": w, "SIM_ATM_DMAG": dmag})
    # Some templates go negative in the UV: negative counts would give a negative Poisson variance
    # (NaN).
    # The noise is drawn for max(flux, 0) and the negative part is added back afterwards.
    flux_pos = np.clip(flux_obs, 0.0, None)
    if getattr(s.noise_model, "output_uncorrected_err", False):  # uncle-val, simple error kept
        flux, err, extras = s.noise_model.apply_noise_with_extras(
            flux_pos, obs_table=s.obstable, indices=idx, rng=rng
        )
        extra["SIM_FLUXCALERR_UNCORR"] = extras["fluxerr_uncorrected"] * NJY_TO_FLUXCAL
    else:
        flux, err = s.noise_model.apply_noise(flux_pos, obs_table=s.obstable, indices=idx, rng=rng)
    flux = flux + (flux_obs - flux_pos)
    hpsf = None
    if host is not None:  # host light under the transient (issue #31); own random numbers
        if det_key is None:
            raise ValueError(f"{s.name}: host noise needs det_key")
        flux, err, hpsf = apply_host_noise(
            s,
            host,
            flux,
            err,
            filt,
            idx,
            obs_zeropoint_mag(s, idx),
            detection_rng(*det_key, s.name, "host"),
        )
        extra["SIM_HOSTGAL_PSFFLUXCAL"] = hpsf * NJY_TO_FLUXCAL
    flux, err, sat = s.obstable.compute_saturation(flux, err, idx)
    sat = np.asarray(sat, bool)
    snr = flux / np.where(err > 0, err, np.inf)
    if s.detection is None:
        det = snr >= s.snr_detect
    else:  # probability vs S/N (issue #38); separate random numbers keep the rest unchanged
        if det_key is None:
            raise ValueError(f"{s.name}: detection efficiency needs det_key")
        prob = s.detection.probability(np.asarray(filt).astype(str), snr)
        det = detection_rng(*det_key, s.name).random(len(prob)) < prob
        extra["SIM_DETECT_PROB"] = prob
    bogus = getattr(s, "bogus", None)
    if bogus is not None:  # false detections (#90); own random numbers
        if det_key is None:
            raise ValueError(f"{s.name}: false detections need det_key")
        with np.errstate(divide="ignore", invalid="ignore"):
            host_snr = None if hpsf is None else np.asarray(hpsf, float) / np.asarray(err, float)
        hit, add = bogus.draw(
            err, s.snr_detect, detection_rng(*det_key, s.name, "bogus"), host_snr
        )
        flux = flux + add
        det = np.asarray(det, bool)
        # 1: detected only because of the false detection; 2: it lands on a point detected anyway
        extra["SIM_BOGUS"] = np.where(hit, np.where(det, 2, 1), 0).astype(np.int8)
        det = det | hit
    rbs = getattr(s, "rb_score", None)
    if rbs is not None:  # real/bogus score of each detection (#176); own random numbers
        if det_key is None:
            raise ValueError(f"{s.name}: real/bogus scores need det_key")
        det = np.asarray(det, bool)
        with np.errstate(divide="ignore", invalid="ignore"):
            snr_now = np.asarray(flux, float) / np.where(np.asarray(err) > 0, err, np.inf)
            host_ratio = (
                None
                if hpsf is None
                else np.asarray(hpsf, float) / np.clip(np.asarray(flux, float), 1e-30, None)
            )
        false_only = extra["SIM_BOGUS"] == 1 if "SIM_BOGUS" in extra else None
        score = rbs.draw(
            det,
            snr_now,
            s.snr_detect,
            detection_rng(*det_key, s.name, "rb"),
            false_only,
            host_ratio,
        )
        extra["SIM_RB"] = score
        if rbs.cut is not None:  # a broker's cut: low scores are no longer detections
            det = det & (score >= rbs.cut)
    noise = obs_noise_columns(s, idx)
    with np.errstate(divide="ignore", invalid="ignore"):
        magobs = np.where(flux_true > 0, 31.4 - 2.5 * np.log10(flux_true), 99.0)
    return pd.DataFrame(
        {
            "SURVEY": s.name,
            "MJD": t_common,
            "MJD_NATIVE": t_native,
            "BAND": np.asarray(filt).astype(str),
            "FLUXCAL": flux * NJY_TO_FLUXCAL,
            "FLUXCALERR": err * NJY_TO_FLUXCAL,
            "SIM_FLUXCAL_TRUE": flux_true * NJY_TO_FLUXCAL,
            "SIM_MAGOBS": magobs,
            "DETECT": det,
            "SATURATED": sat,
            **noise,
            **extra,
            "OBS_INDEX": idx,
        }
    )


def param_column(name: str, head: dict) -> str:
    """HEAD column name for a class parameter.

    ``SIM_PAR_<name>`` is used where ``SIM_<name>`` would overwrite a column already in
    ``head`` (e.g. the POSSIS kilonova temperature ``T0`` against the explosion time
    ``SIM_T0``). Datasets made before this fix have the parameter in ``SIM_T0``.

    Parameters
    ----------
    name : str
        Parameter name.
    head : dict
        The HEAD columns so far.

    Returns
    -------
    str
    """
    col = f"SIM_{name}"
    return f"SIM_PAR_{name}" if col in head else col


def followup_observations(
    s: SurveySetup,
    spec: ModelSpec,
    state: Any,
    params_i: dict,
    t_tr: float | None,
    z: float,
    valid: dict,
    rng: np.random.Generator,
    window: tuple[float, float] | None = None,
    trigger_survey: SurveySetup | None = None,
    det_key: tuple | None = None,
    host: dict | None = None,
) -> pd.DataFrame | None:
    """Triggered follow-up photometry (survey kind ``followup``) after the trigger.

    Random draws come in this order: the fraction test, then the epoch jitter, then the noise.
    Surveys with a ``select`` section (Swift) are handled by :func:`_selected_followup`.

    Parameters
    ----------
    s : Survey
        The survey.
    spec : ModelSpec
        The class's model.
    state : object
        The model's sampled state (from ``spec.sample``).
    params_i : dict
        This object's parameters.
    t_tr : float or None
        Trigger time [MJD].
    z : float
        Redshift.
    valid : dict of str to bool
        Which filters the model covers at this redshift.
    rng : numpy.random.Generator
    window : tuple of float, optional
        The object's time window [MJD] (needed for ``schedule: full``).
    trigger_survey : SurveySetup, optional
        The trigger survey (needed for ``select.mode: brightness``).

    Returns
    -------
    pandas.DataFrame or None
        As :func:`observe`; None if the object is not followed up (no trigger, ``fraction``,
        redshift limits, selection, or no valid filter).
    """
    fu = s.meta["followup"]
    if "select" in fu:
        return _selected_followup(
            s, spec, state, params_i, t_tr, z, valid, rng, window, trigger_survey, det_key, host
        )
    if t_tr is None or rng.uniform() >= fu.get("fraction", 1.0):
        return None
    if not (fu.get("zmin", 0.0) <= z <= fu.get("zmax", np.inf)):
        return None
    if "epochs" in fu:  # per-epoch filters and exposure times (e.g. the Rubin GW ToO sequence)
        return _epoch_followup(s, spec, state, params_i, t_tr, valid, rng, det_key, host)
    fl = [f for f in fu["filters"] if valid.get(f)]
    if not fl:
        return None
    delays = np.asarray(fu["delays_days"], float) + rng.uniform(
        0, fu.get("jitter_days", 0.0), len(fu["delays_days"])
    )
    tt = np.concatenate([t_tr + d + 0.02 * np.arange(len(fl)) for d in delays])
    ff = np.tile(np.array(fl), len(delays))
    idx = np.array([s.meta["row_of_filter"][f] for f in ff], dtype=int)
    return observe(s, spec, state, params_i, tt, tt, ff, idx, rng, det_key, host)


def _epoch_followup(
    s: SurveySetup,
    spec: ModelSpec,
    state: Any,
    params_i: dict,
    t_tr: float,
    valid: dict,
    rng: np.random.Generator,
    det_key: tuple | None,
    host: dict | None,
) -> pd.DataFrame | None:
    """Follow-up with its own filters and exposure time per epoch (``followup.epochs``).

    The first epoch starts ``U(start_days)`` after the trigger (the wait for night time); each
    epoch
    is ``delay_days`` after that start, with its filters 0.02 days apart. Random draws: the start,
    then the noise.

    Parameters
    ----------
    s : SurveySetup
        The survey; ``meta["row_of"]`` maps ``"<filter>|<exptime>"`` to its obstable row.
    spec : ModelSpec
        The class's model.
    state : object
        The model's sampled state.
    params_i : dict
        This object's parameters.
    t_tr : float
        Trigger time [MJD].
    valid : dict of str to bool
        Which filters the model covers at this redshift.
    rng : numpy.random.Generator
    det_key : tuple or None
        Detection random-number key (see :func:`observe`).
    host : dict or None
        Host light for host noise.

    Returns
    -------
    pandas.DataFrame or None
        As :func:`observe`; None if no filter is valid.
    """
    fu = s.meta["followup"]
    lo, hi = fu.get("start_days", [0.0, 0.0])
    t_start = t_tr + rng.uniform(float(lo), float(hi))
    tt, ff, idx = [], [], []
    for ep in fu["epochs"]:
        fl = [f for f in ep["filters"] if valid.get(f)]
        for k, f in enumerate(fl):
            tt.append(t_start + float(ep["delay_days"]) + 0.02 * k)
            ff.append(f)
            idx.append(s.meta["row_of"][f"{f}|{float(ep['exptime']):g}"])
    if not tt:
        return None
    t = np.asarray(tt, float)
    return observe(
        s, spec, state, params_i, t, t, np.array(ff), np.asarray(idx, int), rng, det_key, host
    )


def peak_mag(
    s: SurveySetup,
    spec: ModelSpec,
    state: Any,
    params_i: dict,
    bands: list[str],
    t_lo: float,
    t_hi: float,
    step: float = 1.0,
) -> float:
    """Brightest noiseless AB magnitude of an object in some bands of a survey.

    Parameters
    ----------
    s : SurveySetup
        The survey whose passbands are used.
    spec : ModelSpec
        The class's model.
    state : object
        The model's sampled state.
    params_i : dict
        This object's parameters.
    bands : list of str
        Band names of ``s``.
    t_lo, t_hi : float
        Time range searched [MJD].
    step : float, optional
        Days between the times searched.

    Returns
    -------
    float
        The peak magnitude; ``inf`` if no band gives a positive flux.
    """
    fl = [b for b in bands if b in s.passbands.filters]
    tg = np.arange(t_lo, t_hi + step, step)
    if not fl or len(tg) == 0:
        return float("inf")
    tt = np.tile(tg, len(fl))
    ff = np.repeat(np.array(fl), len(tg))
    f = np.asarray(spec.flux(s.passbands, tt, ff, state, params_i), float)
    top = np.nanmax(f) if np.isfinite(f).any() else 0.0
    return float(31.4 - 2.5 * np.log10(top)) if top > 0 else float("inf")


def _selected_followup(
    s: SurveySetup,
    spec: ModelSpec,
    state: Any,
    params_i: dict,
    t_tr: float | None,
    z: float,
    valid: dict,
    rng: np.random.Generator,
    window: tuple[float, float] | None,
    trigger_survey: SurveySetup | None,
    det_key: tuple | None = None,
    host: dict | None = None,
) -> pd.DataFrame | None:
    """Follow-up with a selection and a visit schedule (Swift; see ``elynx.surveys.swift``).

    Random draws come in this order: the selection (``fraction`` mode only), the first-visit
    delay or schedule start, the visit jitter, then the noise.
    """
    fu = s.meta["followup"]
    sel = fu["select"]
    full = fu.get("schedule") == "full"
    if t_tr is None and not full:
        return None
    if full and window is None:
        raise ValueError(f"{s.name}: schedule 'full' needs the object's time window")
    mode = sel["mode"]
    if mode == "fraction" and rng.uniform() >= float(sel["fraction"]):
        return None
    if mode == "redshift" and not z < float(sel["zmax"]):
        return None
    if mode == "brightness":
        if trigger_survey is None:
            raise ValueError(f"{s.name}: brightness selection needs the trigger survey")
        if window is not None:
            lo, hi = window
        else:
            assert t_tr is not None
            lo, hi = t_tr - 50.0, t_tr + 150.0
        if peak_mag(trigger_survey, spec, state, params_i, list(sel["bands"]), lo, hi) > float(
            sel["peak_mag"]
        ):
            return None
    fl = [f for f in fu["filters"] if valid.get(f)]
    if not fl:
        return None
    if full:
        assert window is not None
        cad = float(fu["full_cadence_days"])
        visits = np.arange(window[0] + rng.uniform(0.0, cad), window[1], cad)
    else:
        assert t_tr is not None
        a, b = fu["first_visit_days"]
        d = float(rng.uniform(a, b))
        days = []
        while d <= fu["end_days"]:
            days.append(d)
            d += fu["cadence_days"] if d < fu["early_days"] else fu["late_cadence_days"]
        visits = t_tr + np.asarray(days, float)
    if len(visits) == 0:
        return None
    j = float(fu.get("jitter_days", 0.0))
    visits = visits + rng.uniform(-j, j, len(visits))
    tt = np.concatenate([v + 0.02 * np.arange(len(fl)) for v in visits])
    ff = np.tile(np.array(fl), len(visits))
    idx = np.array([s.meta["row_of_filter"][f] for f in ff], dtype=int)
    return observe(s, spec, state, params_i, tt, tt, ff, idx, rng, det_key, host)


def truth_grid_rows(
    s: SurveySetup,
    spec: ModelSpec,
    state: Any,
    params_i: dict,
    tgrid: np.ndarray,
    step: float,
    valid: dict,
) -> list[dict]:
    """Noiseless flux on a regular time grid (the TRUEGRID rows).

    Surveys with ``truegrid`` off (made-up surveys by default) give no rows.

    Parameters
    ----------
    s : Survey
        The survey.
    spec : ModelSpec
        The class's model.
    state : object
        The model's sampled state (from ``spec.sample``).
    params_i : dict
        This object's parameters.
    tgrid : numpy.ndarray
        Times [MJD].
    step : float
        Days between grid times.
    valid : dict of str to bool
        Which filters the model covers at this redshift.

    Returns
    -------
    list of dict
        One row per valid band of the survey.
    """
    if not s.truegrid:
        return []
    fl = [f for f in s.filter_names if valid.get(f)]
    if not fl or len(tgrid) == 0:
        return []
    tt = np.tile(tgrid, len(fl))
    ff = np.repeat(np.array(fl), len(tgrid))
    vals = (spec.flux(s.passbands, tt, ff, state, params_i) * NJY_TO_FLUXCAL).astype(np.float32)
    vals = vals.reshape(len(fl), len(tgrid))
    return [
        {
            "SURVEY": s.name,
            "BAND": f,
            "MJD_START": float(tgrid[0]),
            "MJD_STEP": float(step),
            "NGRID": len(tgrid),
            "SIM_FLUXCAL_TRUE": vals[k],
        }
        for k, f in enumerate(fl)
    ]


# ----------------------------------------------------------------------------- batch simulation
def host_model_for(ctx: SimContext) -> dict | None:
    """The class's ``host_model`` section, if the run turns per-class host models on.

    Parameters
    ----------
    ctx : SimContext

    Returns
    -------
    dict or None
        None unless ``hosts.class_models`` is true, hosts are enabled and the class has a
        ``host_model`` section.
    """
    if ctx.hosts is None or not ctx.cfg.get("hosts", {}).get("class_models"):
        return None
    hm = ctx.class_cfg.get("host_model")
    return dict(hm) if hm else None


def apply_host_effects(class_par: dict, hosts: pd.DataFrame, hm: dict) -> None:
    """Change the transient's parameters to follow its host, in place.

    - ``mass_step`` ({gamma, split}): SNe Ia in hosts above ``split`` (log M*, default 10)
      are ``gamma/2`` mag brighter and those below ``gamma/2`` fainter (default gamma 0.06;
      Kelly et al. 2010, Sullivan et al. 2010). Needs a SALT model (``x0``); the change is
      stored as ``dM_host``.
    - ``dust_mass``: host E(B-V) is scaled by the H-alpha attenuation of a galaxy of that
      mass relative to a 10^10 Msun galaxy (Garn & Best 2010); needs ``host_dust``.
      The factor is stored as ``host_dust_scale``.

    Hostless objects keep their host's effect: the host still exists, it is only not matched.

    Parameters
    ----------
    class_par : dict
        Output of the class's ``sample``.
    hosts : pandas.DataFrame
        One host per object, from :meth:`elynx.hosts.HostLibrary.draw`.
    hm : dict
        The class's ``host_model`` section.
    """
    from elynx.hosts import garn_best_attenuation

    logm = hosts["SIM_HOST_LOGMASS"].to_numpy(float)
    true_m = np.where(logm > -100, logm, np.nan)
    ms = hm.get("mass_step")
    if ms:
        if "x0" not in class_par:
            raise ValueError("host_model.mass_step needs a SALT model (an x0 parameter)")
        cfg = ms if isinstance(ms, dict) else {}
        gamma, split = float(cfg.get("gamma", 0.06)), float(cfg.get("split", 10.0))
        dm = np.where(np.isnan(true_m), 0.0, np.where(true_m >= split, -gamma / 2, gamma / 2))
        class_par["x0"] = np.asarray(class_par["x0"]) * 10 ** (-0.4 * dm)
        if "mB" in class_par:
            class_par["mB"] = np.asarray(class_par["mB"]) + dm
        class_par["dM_host"] = dm
    if hm.get("dust_mass"):
        if "host_ebv" not in class_par:
            raise ValueError("host_model.dust_mass needs host dust (a host_dust section)")
        f = np.where(
            np.isnan(true_m), 1.0, garn_best_attenuation(true_m) / garn_best_attenuation(10.0)
        )
        f = np.clip(f, 0.1, 3.0)
        class_par["host_ebv"] = np.asarray(class_par["host_ebv"]) * f
        class_par["host_dust_scale"] = f


C_KMS = 299792.458  # speed of light [km/s]


def peculiar_velocities(pv: dict | None, seed: int, n: int) -> np.ndarray | None:
    """Line-of-sight peculiar velocities of a batch [km/s], or None when the option is off.

    Parameters
    ----------
    pv : dict or None
        The run's ``peculiar_velocity`` section: ``sigma`` [km/s] of a Gaussian centred on 0
        (ELAsTiCC: 300). Absent or ``sigma: 0`` turns it off.
    seed : int
        The batch seed; the draws use their own stream, so other random numbers don't change.
    n : int

    Returns
    -------
    numpy.ndarray or None
    """
    if not pv or not float(pv.get("sigma", 0.0)):
        return None
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), zlib.crc32(b"vpec")]))
    return rng.normal(0.0, float(pv["sigma"]), n)


def observed_redshift_distance(
    cosmo: FlatLambdaCDM, z_cos: np.ndarray, vpec: np.ndarray | None
) -> tuple[np.ndarray, np.ndarray]:
    """Observed redshift and luminosity distance [pc] with a peculiar velocity.

    z_obs = (1 + z_cos)(1 + v / c) - 1, and d_L = d_L(z_cos) (1 + z_obs) / (1 + z_cos)
    (Davis et al. 2011). Without velocities both are the cosmological values. A very nearby object
    whose velocity towards us would make z_obs zero or negative (which the models can't take) gets
    the velocity's sign flipped (issue #143); every other object is unchanged.

    Parameters
    ----------
    cosmo : astropy.cosmology.FlatLambdaCDM
    z_cos : numpy.ndarray
        Cosmological redshifts.
    vpec : numpy.ndarray or None
        Line-of-sight peculiar velocities [km/s].

    Returns
    -------
    z_obs, dist_pc : numpy.ndarray
    """
    dist = cosmo.luminosity_distance(z_cos).to_value("pc")
    if vpec is None:
        return z_cos, dist
    v = np.asarray(vpec, float)
    z_obs = (1.0 + z_cos) * (1.0 + v / C_KMS) - 1.0
    blue = z_obs <= 0.0
    if np.any(blue):
        z_obs = np.where(blue, (1.0 + z_cos) * (1.0 + np.abs(v) / C_KMS) - 1.0, z_obs)
    return z_obs, dist * (1.0 + z_obs) / (1.0 + z_cos)


def simulate_batch(ctx: SimContext, n: int, seed: int, id_offset: int) -> dict:
    """Simulate a batch of objects of one class.

    Parameters
    ----------
    ctx : SimContext
    n : int
        Objects to simulate.
    seed : int
    id_offset : int
        SNID of the batch's first object (object i gets ``id_offset + i``).

    Returns
    -------
    dict
        ``records`` (the objects that passed the trigger), ``n_sim`` and ``n_trigger_fail``.
    """
    rng = np.random.default_rng(seed)
    spec, surveys, cfg = ctx.spec, ctx.surveys, ctx.cfg
    trig = cfg.get("trigger", {})
    bogus_cfg = bogus_settings(cfg)
    win = cfg.get("window", {})
    pre, post = win.get("pre_detection_days"), win.get("post_detection_days")
    truth_cfg = cfg.get("truth", {})
    min_cov = cfg.get("min_band_coverage", 0.95)
    # hosts.specz.model elasticc needs each object's true LSST i-band peak (issue #135)
    specz_elasticc = (((cfg.get("hosts") or {}).get("specz") or {}).get("model")) == "elasticc"
    lsst_setup = next((s for s in surveys if s.name == "LSST"), None)
    obs_surveys = [s for s in surveys if s.kind == "survey"]
    followups = [s for s in surveys if s.kind == "followup"]
    by_label = {s.name: s for s in obs_surveys}
    ref = obs_surveys[0]

    # ---- per-object global parameters
    ra, dec = sample_positions(ctx, n, rng)
    if ctx.zsampler is not None:
        z = ctx.zsampler.sample(n, rng)
        rate_w = ctx.zsampler.weight(z)
    else:
        z = rng.uniform(ctx.zrange[0], ctx.zrange[1], n)
        rate_w = np.ones(n)
    z = np.clip(z, 1e-3, None)
    # peculiar velocities (issue #31): z is cosmological; the light is redshifted by the observed
    # redshift and dimmed by (1 + z_obs) / (1 + z_cos) (Davis et al. 2011). Own random numbers.
    vpec = peculiar_velocities(cfg.get("peculiar_velocity"), seed, n)
    z_cos = z
    z, dist_pc = observed_redshift_distance(ctx.cosmo, z_cos, vpec)
    distmod = 5 * np.log10(dist_pc / 10.0)
    # weak lensing (issue #31): a magnitude shift from the map at the cosmological redshift, own
    # random numbers; SIM_DLMU stays the distance without it. Classes with their own strong
    # lensing are left alone.
    lens_dmu = None
    if not (ctx.class_cfg.get("lensing") or {}).get("enabled"):
        wl = WeakLensing.from_cfg(cfg.get("weak_lensing"), elynx.DATA_DIR)
        if wl is not None:
            lens_dmu = wl.draw(z_cos, seed)
    distmod_true = distmod
    if lens_dmu is not None:
        dist_pc = dist_pc * 10 ** (0.2 * lens_dmu)
        distmod = distmod + lens_dmu
    t_lo, t_hi = ref.time_range
    t0 = rng.uniform(t_lo, t_hi, n)
    mwebv = ctx.dust.ebv(ra, dec) if ctx.dust is not None else np.zeros(n)
    class_par = spec.sample(n, z, rng, distmod)
    # GW-found classes (gw_detection, e.g. KN-GW): kept when the GW detectors see the binary, not
    # by
    # the optical trigger. Own random numbers, so the other draws don't change.
    gw = gw_settings(ctx.class_cfg)
    gw_snr_all = None
    if gw is not None:
        cos_i = np.asarray(class_par[gw["cos_inclination_param"]], float)
        gw_snr_all = gw_snr(dist_pc / 1e6, cos_i, gw, np.random.default_rng([int(seed), 4747]))

    # per-class host models (hosts.class_models); hosts are drawn first when the transient
    # depends on its host (SN Ia mass step, host dust that grows with host mass)
    host_model = host_model_for(ctx)
    hosts_first = None
    host_noise = bool(cfg.get("host_noise")) and ctx.hosts is not None
    if host_noise or (
        host_model is not None and (host_model.get("mass_step") or host_model.get("dust_mass"))
    ):
        assert ctx.hosts is not None
        hosts_first = ctx.hosts.draw(
            z,
            ra,
            dec,
            rng,
            weighting=ctx.class_cfg.get("host_weighting", "mass"),
            host_model=host_model,
            x1=np.asarray(class_par["x1"]) if "x1" in class_par else None,
        )
        if host_model is not None:
            apply_host_effects(class_par, hosts_first, host_model)
    # host light for host noise from the host's spectrum (#116): the same weights the HEAD gets
    sed_first = None
    if host_noise and hosts_first is not None and cfg["hosts"].get("sed"):
        from .hostsed import REDSHIFT_COLUMN, object_columns

        assert ctx.hosts is not None

        ids = pd.DataFrame(
            {"HOSTGAL_OBJID": hosts_first["HOSTGAL_OBJID"].to_numpy(), REDSHIFT_COLUMN: z_cos}
        )
        sed_first = object_columns(
            ids, ctx.hosts.cosmo, model=cfg["hosts"].get("sed_model") or "eazy"
        )
        sed_first[REDSHIFT_COLUMN] = z_cos

    # time shifts and location-free field groups
    tshift = {}
    fgroup = {}
    for s in surveys:
        if s is ref or s.kind != "survey":
            tshift[s.name] = np.zeros(n)
        elif cfg.get("time_shift", "random") == "fixed":
            tshift[s.name] = np.full(n, s.time_range[0] - t_lo)
        else:
            a, b = s.time_range
            tshift[s.name] = rng.uniform(a, b, n) - t0
        if s.kind == "survey" and s.location_free:
            groups = list(s.field_weights)
            w = np.array([s.field_weights[g] for g in groups], float)
            fgroup[s.name] = np.array(groups)[rng.choice(len(groups), n, p=w / w.sum())]

    given = {"ra": ra, "dec": dec, "redshift": z, "t0": t0, "distance": dist_pc, "mwebv": mwebv}
    for k, v in class_par.items():
        if k in spec.model.setters:
            given[k] = np.asarray(v)
    states = spec.model.sample_parameters(given_args={LABEL: given}, num_samples=n, rng_info=rng)

    # ---- observation windows (common frame)
    wb, wa = spec.window_rest
    w_lo = t0 + wb * (1 + z) - (pre or 0.0)
    w_hi = t0 + wa * (1 + z) + (post or 0.0) + np.asarray(class_par.get("lens_dt_max", 0.0))
    if win.get("baseline_days"):  # same observer-frame span for every class, around the peak
        tmpl = np.asarray(class_par.get("selected_template", np.zeros(n)), int)
        center = t0 + (
            np.asarray(spec.meta["peak_phase_b"], float)[tmpl] * (1 + z)
            if "peak_phase_b" in spec.meta
            else 0.0
        )
        off = float(win.get("random_offset_days") or 0.0)
        if off:
            center = center + rng.uniform(-off, off, n)
        w_lo, w_hi = center + win["baseline_days"][0], center + win["baseline_days"][1]
    matches = {}
    for s in obs_surveys:
        if s.location_free:
            continue
        matches[s.name] = s.obstable.range_search(
            ra, dec, t_min=w_lo + tshift[s.name], t_max=w_hi + tshift[s.name]
        )

    records = []
    n_trig_fail = 0
    sp_cfg = cfg.get("spectra")
    maker = None
    if sp_cfg is not None and sp_cfg.get("enabled", True):  # 4MOST live spectra (issue #37)
        from .spectra import get_maker, live_queue, spectrum_time, transient_sed
        from .specz import in_footprint as _in_fp

        maker = get_maker(sp_cfg)
        sp = maker.settings
        if sp["host_light"] and ctx.hosts is not None and not cfg["hosts"].get("sed"):
            raise ValueError("spectra.host_light needs host spectra: hosts: {sed: true}")
        sp_fp = _in_fp(ra, dec, sp["dec_max"], sp["b_min"])
    for i, state in enumerate(states):
        params_i = {k: (v[i] if np.ndim(v) else v) for k, v in class_par.items()}
        wr = spec.wave_range(params_i)
        host_i = (
            host_info(
                {
                    **hosts_first.iloc[i].to_dict(),
                    **(sed_first.iloc[i].to_dict() if sed_first is not None else {}),
                },
                ctx.hosts,
                use_spectrum=sed_first is not None,
            )
            if host_noise and hosts_first is not None
            else None
        )
        parts: list[pd.DataFrame] = []
        band_valid = {
            s.name: {
                f: passband_rest_ok(s.passbands[f], z[i], wr, min_cov) for f in s.filter_names
            }
            for s in surveys
        }
        for s in obs_surveys:
            # candidate observation indices for this survey
            if s.location_free:
                tt = s.times + 0.0
                m = (
                    (s.field_groups() == fgroup[s.name][i])
                    & (tt >= w_lo[i] + tshift[s.name][i])
                    & (tt <= w_hi[i] + tshift[s.name][i])
                )
                idx = np.nonzero(m)[0]
            else:
                idx = np.asarray(matches[s.name][i], dtype=int)
            valid = band_valid[s.name]
            if len(idx) == 0:
                continue
            filt = s.filters[idx]
            keep = np.array([valid.get(f, False) for f in filt])
            idx, filt = idx[keep], filt[keep]
            if len(idx) == 0:
                continue
            order = np.argsort(s.times[idx])
            idx, filt = idx[order], filt[order]
            t_native = s.times[idx]
            t_common = t_native - tshift[s.name][i]
            parts.append(
                observe(
                    s,
                    spec,
                    state,
                    params_i,
                    t_common,
                    t_native,
                    filt,
                    idx,
                    rng,
                    (seed, i),
                    host_i,
                    dec=float(dec[i]),
                )
            )
        phot = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
        if "SIM_BOGUS" in phot:
            phot["SIM_BOGUS"] = phot["SIM_BOGUS"].fillna(0).astype(np.int8)

        # ---- detections and trigger
        trig_times = {}
        for s in obs_surveys:
            if len(phot) == 0:
                continue
            p = phot[phot["SURVEY"] == s.name]
            tt = find_trigger(
                p["MJD"].to_numpy(),
                counted_detections(p, bogus_cfg),
                trig.get("min_detections", 2),
                trig.get("min_sep_days", 0.02),
            )
            if tt is not None:
                trig_times[s.name] = tt
        trig_surveys = trig.get("surveys", "any")
        eligible = [s.name for s in obs_surveys] if trig_surveys == "any" else list(trig_surveys)
        passed = [k for k in trig_times if k in eligible]
        need_all = trig.get("require", "any") == "all"
        accept = (len(passed) == len(eligible)) if need_all else (len(passed) > 0)
        if gw is not None:  # the GW alert replaces the optical trigger; merger time = t0
            assert gw_snr_all is not None
            accept = bool(gw_snr_all[i] >= gw["snr_threshold"]) and len(phot) > 0
            trig_times["GW"] = float(t0[i])
            passed = ["GW"]
        if not accept:
            n_trig_fail += 1
            continue

        # ---- triggered follow-up (e.g. JWST after the LSST trigger)
        fu_flags = {}
        for s in followups:
            t_tr = trig_times.get(s.meta["followup"].get("trigger_survey", "LSST"))
            fphot = followup_observations(
                s,
                spec,
                state,
                params_i,
                t_tr,
                z[i],
                band_valid[s.name],
                rng,
                window=(float(w_lo[i]), float(w_hi[i])),
                trigger_survey=by_label.get(s.meta["followup"].get("trigger_survey", "LSST")),
                det_key=(seed, i),
                host=host_i,
            )
            fu_flags[s.name] = int(fphot is not None)
            if fphot is not None:
                phot = pd.concat([phot, fphot], ignore_index=True)
        if "SIM_BOGUS" in phot:
            phot["SIM_BOGUS"] = phot["SIM_BOGUS"].fillna(0).astype(np.int8)

        counted = counted_detections(phot, bogus_cfg)
        det_t = phot.loc[counted, "MJD"].to_numpy()
        # GW-found objects can have no optical detection at all
        t_first, t_last = (det_t.min(), det_t.max()) if len(det_t) else (np.nan, np.nan)
        if (pre is not None or post is not None) and np.isfinite(t_first):
            lo = t_first - (pre if pre is not None else np.inf)
            hi = t_last + (post if post is not None else np.inf)
            phot = phot[(phot["MJD"] >= lo) & (phot["MJD"] <= hi)].reset_index(drop=True)
        phot = phot.sort_values(["MJD", "SURVEY"]).reset_index(drop=True)
        mjd_trigger = min(trig_times[k] for k in passed)
        photflag = np.where(phot["DETECT"], PHOTFLAG_DETECT, 0) + np.where(
            phot["SATURATED"], PHOTFLAG_SATURATED, 0
        )
        counted = counted_detections(phot, bogus_cfg)
        if counted.any():
            # first detection (6144); false ones only with bogus.count_for_trigger
            photflag[np.argmax(counted)] |= PHOTFLAG_TRIGGER
        phot["PHOTFLAG"] = photflag.astype(np.int32)

        # ---- truth: half-day grid over the light-curve duration
        grid = None
        if truth_cfg.get("grid", True) and len(phot):
            step = truth_cfg.get("grid_step_days", 0.5)
            if truth_cfg.get("grid_span", "lightcurve") == "model":
                g0, g1 = w_lo[i], w_hi[i]
            else:
                g0, g1 = phot["MJD"].min(), phot["MJD"].max()
            tgrid = np.arange(np.floor(g0 / step) * step, g1 + step, step)
            rows = []
            for s in surveys:
                rows += truth_grid_rows(s, spec, state, params_i, tgrid, step, band_valid[s.name])
            # compact representation: one row per (survey, band) with an array of fluxes
            grid = pd.DataFrame(rows) if rows else None

        # ---- HEAD record
        snid = id_offset + i
        head = {
            "SNID": snid,
            "RA": ra[i],
            "DEC": dec[i],
            "MWEBV": mwebv[i],
            "MWEBV_ERR": 0.16 * mwebv[i],
            "REDSHIFT_HELIO": z[i],
            "REDSHIFT_FINAL": z[i],
            "VPEC": 0.0,  # the correction a user would apply: none (as ELAsTiCC, VPEC_ERR 300)
            **({} if vpec is None else {"SIM_VPEC": vpec[i]}),
            "SIM_TYPE_INDEX": ctx.class_cfg.get("gentype", -9),
            "SIM_CLASSID": ctx.class_cfg.get("classid", -9),
            "SIM_TYPE_NAME": ctx.class_cfg["name"],
            "SIM_REDSHIFT_CMB": z_cos[i],
            "SIM_DLMU": distmod_true[i],
            **({} if lens_dmu is None else {"SIM_LENSDMU": lens_dmu[i]}),
            "SIM_MWEBV": mwebv[i],
            "SIM_T0": t0[i],
            "SIM_PEAKMJD": t0[i]
            + spec.meta.get("peak_phase_b", np.zeros(1))[int(params_i.get("selected_template", 0))]
            * (1 + z[i])
            if "peak_phase_b" in spec.meta
            else t0[i],
            "MJD_TRIGGER": mjd_trigger,
            "MJD_DETECT_FIRST": t_first,
            "MJD_DETECT_LAST": t_last,
            "NOBS": len(phot),
            "SIM_RATE_WEIGHT": float(rate_w[i]),
        }
        if gw is not None:
            assert gw_snr_all is not None
            head["TRIGGER_GW"] = 1
            head["SIM_GW_SNR"] = float(gw_snr_all[i])
        if win.get("baseline_days"):
            head["SIM_WINDOW_LO"], head["SIM_WINDOW_HI"] = float(w_lo[i]), float(w_hi[i])
        if specz_elasticc:
            from .specz import peak_mag_from_grid

            pk = peak_mag_from_grid(grid)
            if grid is None and lsst_setup is not None and band_valid.get("LSST", {}).get("i"):
                pk = peak_mag(lsst_setup, spec, state, params_i, ["i"], w_lo[i], w_hi[i], 0.5)
            head["SIM_PEAKMAG_LSST_i"] = pk
        if truth_cfg.get("template_key"):
            tk = params_i.get("selected_template")
            head["SIM_TEMPLATE_KEY"] = (
                f"{ctx.class_cfg['name']}:{'none' if tk is None else int(tk)}"
            )
        for k, v in params_i.items():
            head[param_column(k, head)] = v
        for s in surveys:
            if s.kind == "truth":
                continue
            p = phot[phot["SURVEY"] == s.name]
            head[f"NOBS_{s.name}"] = len(p)
            head[f"NDET_{s.name}"] = int(p["DETECT"].sum())
            if getattr(s, "bogus", None) is not None:
                nb = int((p["SIM_BOGUS"] > 0).sum()) if "SIM_BOGUS" in p else 0
                head[f"SIM_NBOGUS_{s.name}"] = nb
            if s.kind == "followup":
                head[f"FOLLOWUP_{s.name}"] = fu_flags.get(s.name, 0)
                continue
            head[f"TRIGGER_{s.name}"] = int(s.name in trig_times)
            head[f"SIM_TSHIFT_{s.name}"] = tshift[s.name][i]
            if s.location_free:
                head[f"SIM_FIELDGROUP_{s.name}"] = fgroup[s.name][i]
        pending = None
        if maker is not None:
            queue = live_queue(phot, sp) if sp_fp[i] and len(phot) else None
            sp_rng = np.random.default_rng([seed, i, 37])  # own numbers: nothing else changes
            t_spec = spectrum_time(queue, sp, sp_rng) if queue is not None else None
            head["SIM_SPEC_QUEUED"] = int(queue is not None)
            head["SIM_SPEC_MJD_QUEUE"] = queue[0] if queue is not None else -9.0
            if t_spec is not None:
                # PHOT MJD is model time (MJD_NATIVE is the survey's), so t_spec is too
                sed_sn, wr_obs = transient_sed(spec, state, params_i, t_spec, maker.query_waves)
                pending = {"MJD": t_spec, "sed": sed_sn, "wave": wr_obs, "rng": sp_rng}
        records.append(
            {
                "head": head,
                "phot": phot.drop(columns=["DETECT", "SATURATED"]),
                "spec_pending": pending,
                "grid": grid,
                "z": z[i],
                "i": i,
            }
        )

    # host galaxies for accepted objects only
    if records and ctx.hosts is not None:
        zz = np.array([r["head"]["REDSHIFT_HELIO"] for r in records])
        rr = np.array([r["head"]["RA"] for r in records])
        dd = np.array([r["head"]["DEC"] for r in records])
        if hosts_first is not None:
            hosts = hosts_first.iloc[[r["i"] for r in records]].reset_index(drop=True)
        elif host_model is not None:
            hosts = ctx.hosts.draw(
                zz,
                rr,
                dd,
                rng,
                weighting=ctx.class_cfg.get("host_weighting", "mass"),
                host_model=host_model,
                x1=(
                    np.asarray(class_par["x1"])[[r["i"] for r in records]]
                    if "x1" in class_par
                    else None
                ),
            )
        else:
            hosts = ctx.hosts.draw(
                zz, rr, dd, rng, weighting=ctx.class_cfg.get("host_weighting", "mass")
            )
        specz_cfg = cfg.get("hosts", {}).get("specz", {})
        specz_model = specz_cfg.get("model", "simple")
        if specz_model == "tides":  # TiDES host-redshift selection (issue #37)
            from .specz import host_success, in_footprint, tides_host_selected, tides_settings

            tides = tides_settings(specz_cfg)
            in_fp = in_footprint(rr, dd, tides["dec_max"], tides["b_min"])
        elif specz_model == "elasticc":  # ELAsTiCC's PLAsTiCC efficiency files (issue #135)
            from .specz import (
                eff_tables,
                elasticc_draw,
                elasticc_rng,
                elasticc_settings,
                in_ddf_position,
                lsst_visits_per_day,
                spec_confirm_factor,
            )

            ela = elasticc_settings(specz_cfg)
            ela_tables = eff_tables()
            ela_factor = spec_confirm_factor(
                ctx.class_cfg["name"], ctx.class_cfg.get("classid", -9), ctx.class_cfg, ela
            )
            ela_ddf_pos = in_ddf_position(rr, dd, float(ela["ddf_radius"]))
        elif specz_model != "simple":
            raise ValueError(
                f"Unknown hosts.specz.model {specz_model!r} (use simple, tides or elasticc)"
            )
        for j, r in enumerate(records):
            h = hosts.iloc[j].to_dict()
            r["head"].update(h)
            mag_r = h.get("HOSTGAL_MAG_r", 99)
            ela_out = None
            if specz_model == "elasticc":
                if ela["ddf_by"] == "position":
                    in_ddf = bool(ela_ddf_pos[j])
                else:
                    p_l = r["phot"][r["phot"]["SURVEY"] == "LSST"]["MJD"].to_numpy(float)
                    in_ddf = lsst_visits_per_day(p_l) >= float(ela["ddf_visits_per_day"])
                ela_out = elasticc_draw(
                    elasticc_rng(cfg.get("seed", 0), ctx.class_cfg["name"], r["head"]["SNID"]),
                    float(r["head"]["REDSHIFT_HELIO"]),
                    0 < mag_r < 90,
                    in_ddf,
                    float(r["head"].get("SIM_PEAKMAG_LSST_i", np.inf)),
                    ela_factor,
                    {**ela, **specz_cfg},
                    ela_tables,
                )
                r["head"]["SIM_LSST_DDF"] = int(in_ddf)
                r["head"]["SIM_SPEC_CONFIRMED"] = int(ela_out["confirmed"])
                has_specz = ela_out["host_specz"]
            elif specz_model == "tides":
                selected = bool(in_fp[j]) and tides_host_selected(r["phot"], tides)
                u = rng.uniform()  # always drawn, so later draws don't depend on the selection
                has_specz = (
                    selected
                    and 0 < mag_r <= tides["mag_max"]
                    and u < float(host_success(mag_r, tides["m50"], tides["tau"]))
                )
                r["head"]["SIM_SPECZ_SELECTED"] = int(selected)
            else:
                has_specz = (
                    0 < mag_r < specz_cfg.get("mag_limit", 22.5)
                ) and rng.uniform() < specz_cfg.get("efficiency", 0.5)
            zspec, zerr = r["head"]["REDSHIFT_HELIO"], 1e-4
            if ela_out is not None and ela_out["z"] is not None:
                # elasticc: the draws (and any measurement error) are already done
                zspec, zerr = ela_out["z"], ela_out["z_err"]
                r["head"]["REDSHIFT_HELIO"] = r["head"]["REDSHIFT_FINAL"] = zspec
            scat, fout = (
                float(specz_cfg.get("scatter") or 0.0),
                float(specz_cfg.get("outlier_fraction") or 0.0),
            )
            if (
                ela_out is None and has_specz and (scat or fout)
            ):  # measurement error (and outliers)
                zerr = scat * (1 + zspec) if scat else zerr
                zspec = zspec + rng.normal(0.0, scat * (1 + zspec)) if scat else zspec
                if fout and rng.uniform() < fout:
                    zspec = rng.uniform(0.0, 2.0 * zspec + 0.1)
                zspec = max(zspec, 1e-4)
                r["head"]["REDSHIFT_HELIO"] = r["head"]["REDSHIFT_FINAL"] = zspec
            r["head"]["HOSTGAL_SPECZ"] = zspec if has_specz else -9.0
            r["head"]["HOSTGAL_SPECZ_ERR"] = zerr if has_specz else -9.0
            if cfg["hosts"].get("safe_columns"):  # truth columns get the SIM_ prefix
                for old, new in (
                    ("HOSTGAL_ZTRUE_LIB", "SIM_HOST_ZLIB"),
                    ("HOSTGAL_OBJID", "SIM_HOST_OBJID"),
                ):
                    r["head"][new] = r["head"].pop(old)
                r["head"]["REDSHIFT_FINAL_SOURCE"] = (
                    "specz_confirmed"
                    if ela_out is not None and ela_out["confirmed"]
                    else (
                        "specz"
                        if has_specz
                        else ("photoz" if h["HOSTGAL_PHOTOZ"] >= 0 else "none")
                    )
                )
            # SNANA convention: best redshift = the transient's spectrum, the host specz, photo-z
            if ela_out is not None and ela_out["confirmed"]:
                r["head"]["REDSHIFT_HELIO_ERR"] = zerr
            elif not has_specz:
                r["head"]["REDSHIFT_HELIO"] = h["HOSTGAL_PHOTOZ"]
                r["head"]["REDSHIFT_FINAL"] = h["HOSTGAL_PHOTOZ"]
                r["head"]["REDSHIFT_HELIO_ERR"] = h["HOSTGAL_PHOTOZ_ERR"]
            else:
                r["head"]["REDSHIFT_HELIO_ERR"] = zerr
            r["head"]["REDSHIFT_FINAL_ERR"] = r["head"]["REDSHIFT_HELIO_ERR"]
        if cfg["hosts"].get("sed"):  # host spectra: 13 template weights per object (#78)
            from .hostsed import object_columns

            sed = object_columns(
                pd.DataFrame([r["head"] for r in records]),
                ctx.hosts.cosmo,
                model=cfg["hosts"].get("sed_model") or "eazy",
            )
            for j, r in enumerate(records):
                r["head"].update(sed.iloc[j].to_dict())
    else:
        for r in records:
            r["head"]["REDSHIFT_HELIO_ERR"] = r["head"]["REDSHIFT_FINAL_ERR"] = 0.0
    if maker is not None:
        from .spectra import finish_spectra

        finish_spectra(records, maker, use_hosts=ctx.hosts is not None)

    return {"records": records, "n_sim": n, "n_trigger_fail": n_trig_fail}


# ----------------------------------------------------------------------------- multiprocessing
# glue
_WORKER_CTX: SimContext | None = None


def _set_worker_ctx(ctx):
    global _WORKER_CTX
    _WORKER_CTX = ctx


def _worker_batch(args):
    n, seed, id_offset = args
    t = time.time()
    # set by the pool initializer
    out = simulate_batch(cast(SimContext, _WORKER_CTX), n, seed, id_offset)
    out["seconds"] = time.time() - t
    return out


def run_class(
    ctx: SimContext,
    n_target: int,
    seed: int,
    jobs: int = 1,
    batch_size: int = 200,
    max_factor: float = 500.0,
    id_start: int = 1,
    progress: Callable[[int, int], object] | None = None,
    sink: Callable[[list[dict]], object] | None = None,
    n_sim_max: int | None = None,
) -> dict:
    """Simulate objects of one class until ``n_target`` pass the trigger.

    The result is the same for any number of ``jobs``.

    Parameters
    ----------
    ctx : SimContext
    n_target : int
        Objects wanted.
    seed : int
    jobs : int, default 1
        Worker processes.
    batch_size : int, default 200
        Objects per worker batch.
    max_factor : float, default 500.0
        Give up after ``max_factor * n_target`` objects have been tried.
    id_start : int, default 1
        First SNID.
    progress : callable, optional
        Called as ``progress(n_accepted, n_simulated)`` after each batch.
    sink : callable, optional
        Called with each batch's accepted records as batches complete (streaming). Without
        it, the records are collected and returned.
    n_sim_max : int, optional
        Stop after this many objects have been simulated.

    Returns
    -------
    dict
        ``records`` (empty with a ``sink``), ``n_sim``, ``n_accepted`` and ``seconds``.
    """
    import multiprocessing as mp
    from collections import deque
    from concurrent.futures import ProcessPoolExecutor

    rng = np.random.default_rng(seed)
    max_sim = int(n_sim_max) if n_sim_max is not None else int(max_factor * n_target)
    collected = []
    n_acc, n_sim = 0, 0
    next_id = id_start
    t0 = time.time()

    def tasks():
        nonlocal next_id
        while True:
            yield (batch_size, int(rng.integers(0, 2**63 - 1)), next_id)
            next_id += batch_size

    def take(out):
        nonlocal n_acc, n_sim
        recs = out["records"][: max(n_target - n_acc, 0)]
        n_acc += len(recs)
        n_sim += out["n_sim"]
        if sink is not None:
            sink(recs)
        else:
            collected.extend(recs)
        if progress:
            progress(n_acc, n_sim)

    gen = tasks()
    _set_worker_ctx(ctx)  # inherited by forked workers (copy-on-write)
    if jobs <= 1:
        while n_acc < n_target and n_sim < max_sim:
            take(_worker_batch(next(gen)))
    else:
        mpctx = mp.get_context("fork")
        with ProcessPoolExecutor(max_workers=jobs, mp_context=mpctx) as ex:
            # Batches are taken in the order they were submitted, not the order they finish, so the
            # kept objects do not depend on the number of workers or on timing.
            pending: deque = deque()
            n_submitted = 0
            while n_acc < n_target and n_sim < max_sim:
                while len(pending) < jobs * 2 and n_submitted < max_sim:
                    pending.append(ex.submit(_worker_batch, next(gen)))
                    n_submitted += batch_size
                take(pending.popleft().result())
            for f in pending:
                f.cancel()
    collected.sort(key=lambda r: r["head"]["SNID"])
    return {"records": collected, "n_sim": n_sim, "n_accepted": n_acc, "seconds": time.time() - t0}
