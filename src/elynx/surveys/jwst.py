"""JWST NIRCam follow-up triggered by a ground-based survey (default: LSST).

JWST has no survey cadence for transients, so it is simulated as *targeted follow-up*: for
a fraction ``fraction`` of the objects that pass the trigger of ``trigger_survey``, NIRCam
imaging is taken ``delays_days`` (observer frame, plus up to ``jitter_days``) after the
trigger time, in ``filters``.  Each epoch is a single pointing of ``exptime`` seconds per
filter; the 5-sigma point-source depths default to the JWST NIRCam sensitivity table
(10 sigma in 10 ks) scaled to 1 ks, assuming background-limited noise.

All numbers are configurable in ``configs/surveys/jwst.yaml``.
"""

from __future__ import annotations

import pandas as pd
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx.surveys.base import MaglimObsTable, SurveySetup, svo_passbands

NIRCAM = ["F070W", "F090W", "F115W", "F150W", "F200W", "F277W", "F356W", "F444W"]
DEFAULTS = {
    "depth": {
        "F070W": 27.5,
        "F090W": 27.9,
        "F115W": 28.1,
        "F150W": 28.3,
        "F200W": 28.5,
        "F277W": 28.0,
        "F356W": 28.2,
        "F444W": 27.5,
    },  # 5 sigma, 1 ks
    "zp_per_sec": {
        "F070W": 26.5,
        "F090W": 27.1,
        "F115W": 27.3,
        "F150W": 27.6,
        "F200W": 27.9,
        "F277W": 27.8,
        "F356W": 27.9,
        "F444W": 27.7,
    },
    "seeing": {f: (0.05 if f in NIRCAM[:5] else 0.14) for f in NIRCAM},  # PSF FWHM [arcsec]
    "saturation": {f: (17.0 if f in NIRCAM[:5] else 16.5) for f in NIRCAM},
}


class NIRCamObsTable(MaglimObsTable):
    """Maglim ObsTable with the NIRCam camera values (pixel scale, read noise, zero points)."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": 0.031,
        "read_noise": 10.0,
        "dark_current": 0.002,
        "radius": 0.05,
        "zp_err_mag": 0.01,
        "survey_name": "JWST",
    }


def build_jwst(cfg: dict) -> SurveySetup:
    """Build the JWST NIRCam (LSST-triggered follow-up) survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    p = {k: {**DEFAULTS[k], **(cfg.get(k) or {})} for k in DEFAULTS}
    # passbands evaluated (TRUEGRID); follow-up filters below
    bands = list(cfg.get("bands", NIRCAM))
    exptime = float(cfg.get("exptime", 1000.0))
    table = pd.DataFrame(
        {
            "time": 0.0,
            "ra": 0.0,
            "dec": 0.0,
            "filter": bands,
            # depth for the configured exposure time (background limited: +1.25 log10(t/1ks))
            "maglim": [
                p["depth"][b] + 1.25 * __import__("math").log10(exptime / 1000.0) for b in bands
            ],
            "seeing": [p["seeing"][b] for b in bands],
            "exptime": exptime,
            "field_group": "followup",
        }
    )
    obstable = NIRCamObsTable(
        table,
        zp_per_sec={b: p["zp_per_sec"][b] for b in bands},
        saturation_mags={b: p["saturation"][b] for b in bands},
    )
    passbands = svo_passbands(
        cfg.get("label", "JWST"),
        {b: f"JWST/NIRCam.{b}" for b in bands},
        delta_wave=cfg.get("delta_wave", 20.0),
    )
    fu = {
        "trigger_survey": cfg.get("trigger_survey", "LSST"),
        "fraction": float(cfg.get("fraction", 1.0)),
        "delays_days": list(cfg.get("delays_days", [7, 21, 45, 90, 180])),
        "jitter_days": float(cfg.get("jitter_days", 3.0)),
        "filters": [
            f
            for f in cfg.get("filters", ["F115W", "F150W", "F200W", "F277W", "F356W", "F444W"])
            if f in bands
        ],
        "zmin": float(cfg.get("zmin", 0.0)),
        "zmax": float(cfg.get("zmax", 99.0)),
    }
    return SurveySetup(
        name=cfg.get("label", "JWST"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=True,
        field_weights={"followup": 1.0},
        snr_detect=cfg.get("snr_detect", 5.0),
        kind="followup",
        meta={
            "source": f"JWST NIRCam follow-up after the {fu['trigger_survey']} trigger",
            "followup": fu,
            "row_of_filter": {b: k for k, b in enumerate(bands)},
        },
    )


def build_truth_bands(cfg: dict) -> SurveySetup:
    """Noiseless truth-only bands (TRUEGRID only), from SVO filter ids: ``svo: {band: id}``.

    Parameters
    ----------
    cfg : dict
        The survey configuration (``label``, ``svo`` and optionally ``delta_wave``).

    Returns
    -------
    SurveySetup
    """
    passbands = svo_passbands(
        cfg["label"], dict(cfg["svo"]), delta_wave=cfg.get("delta_wave", 20.0)
    )
    return SurveySetup(
        name=cfg["label"],
        obstable=None,
        passbands=passbands,
        noise_model=None,
        location_free=True,
        kind="truth",
        meta={"source": f"truth-only bands {list(cfg['svo'].values())}"},
    )
