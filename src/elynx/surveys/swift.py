"""Swift UVOT follow-up of transients found by a ground-based survey (default: LSST).

Swift doesn't run a survey: it observes targets that someone requests. So, as for JWST,
UVOT is simulated as *follow-up* of objects that pass the trigger of ``trigger_survey``,
in its six broad filters UVW2, UVM2, UVW1, U, B and V (about 160-610 nm).

Which objects (``select.mode``):

* ``brightness`` (default): the noiseless light curve of the trigger survey in any of
  ``select.bands`` gets brighter than ``select.peak_mag`` (AB);
* ``redshift``: redshift below ``select.zmax``;
* ``fraction``: a random ``select.fraction`` of the triggered objects;
* ``all``: no selection, every object (useful with ``schedule: full``).

When (``schedule``):

* ``trigger`` (default): like the Swift supernova programmes (Brown et al. 2014): a first
  visit ``first_visit_days`` after the trigger, then every ``cadence_days`` until
  ``early_days``, then every ``late_cadence_days`` until ``end_days``;
* ``full``: a visit every ``full_cadence_days`` across the object's whole time window
  (before the explosion to the end), with a random start, not tied to any trigger.

Each visit observes every filter. Exposure per filter: ``visit_exptime`` seconds split as
UVOT's supernova mode 0x223f does (``exposure_split: mode``; uvm2 33%, uvw2 25%, uvw1 17%,
u, b and v 8% each), or ``equal``. The 5-sigma depth of each filter follows from its AB zero
point (Breeveld et al. 2011, 5 arcsec aperture), its median sky background in that aperture
(Breeveld et al. 2010, Table 4) and its exposure time, with Poisson noise only (UVOT counts
photons: no read noise). Sources brighter than ``saturation`` (about 13 mag) are flagged.

All numbers can be changed in ``configs/surveys/swift.yaml``.
"""

from __future__ import annotations

import math

import pandas as pd
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx.surveys.base import MaglimObsTable, SurveySetup, svo_passbands

UVOT = ["UVW2", "UVM2", "UVW1", "U", "B", "V"]
SVO_IDS = {b: f"Swift/UVOT.{b}" for b in UVOT}
DEFAULTS = {
    # AB magnitude giving 1 count/s in a 5 arcsec aperture (Breeveld et al. 2011)
    "zp_ab": {"UVW2": 19.11, "UVM2": 18.54, "UVW1": 18.95, "U": 19.36, "B": 18.98, "V": 17.88},
    # median sky background, counts/s in a 5 arcsec aperture (Breeveld et al. 2010, Table 4)
    "background": {
        "UVW2": 0.114,
        "UVM2": 0.060,
        "UVW1": 0.238,
        "U": 1.62,
        "B": 3.36,
        "V": 2.12,
    },
    # PSF FWHM [arcsec] (Breeveld et al. 2010, Table 1)
    "seeing": {"UVW2": 2.92, "UVM2": 2.45, "UVW1": 2.37, "U": 2.37, "B": 2.19, "V": 2.18},
    # coincidence loss: count rates of sources brighter than about 13 mag (Brown et al. 2014)
    "saturation": {b: 13.0 for b in UVOT},
    # share of a visit per filter in mode 0x223f (Brown et al. 2014)
    "mode_split": {"UVW2": 0.25, "UVM2": 0.33, "UVW1": 0.17, "U": 0.08, "B": 0.08, "V": 0.08},
}
SELECT = {
    "mode": "brightness",
    "peak_mag": 18.5,
    "bands": ["g", "r"],
    "zmax": 0.05,
    "fraction": 0.05,
}
SCHEDULE = {
    "schedule": "trigger",
    "first_visit_days": [1.0, 3.0],
    "cadence_days": 2.0,
    "early_days": 30.0,
    "late_cadence_days": 5.0,
    "end_days": 60.0,
    "full_cadence_days": 2.0,
    "jitter_days": 0.3,
}


def depth_5sigma(zp_ab: float, background: float, exptime: float) -> float:
    """Return the 5-sigma point-source depth of a UVOT exposure (AB magnitude).

    The source count ``S`` that gives S/N = 5 with Poisson noise on source and background,
    ``S = 5 sqrt(S + B t)``, is ``S = (25 + sqrt(625 + 100 B t)) / 2``.

    Parameters
    ----------
    zp_ab : float
        AB magnitude giving 1 count/s in the aperture.
    background : float
        Sky background in the aperture [counts/s].
    exptime : float
        Exposure time [s].

    Returns
    -------
    float
        The depth [AB mag].
    """
    counts = (25.0 + math.sqrt(625.0 + 100.0 * background * exptime)) / 2.0
    return zp_ab - 2.5 * math.log10(counts / exptime)


def filter_exptimes(cfg: dict, bands: list[str]) -> dict[str, float]:
    """Return the exposure time of each filter in one visit.

    Parameters
    ----------
    cfg : dict
        The survey configuration (``visit_exptime``, ``exposure_split``, ``mode_split``).
    bands : list of str
        The observed filters.

    Returns
    -------
    dict of str to float
        Seconds per filter.
    """
    total = float(cfg.get("visit_exptime", 2000.0))
    split = cfg.get("exposure_split", "mode")
    if split == "equal":
        return {b: total / len(bands) for b in bands}
    if split != "mode":
        raise ValueError(f"exposure_split must be 'mode' or 'equal', got {split!r}")
    shares = {**DEFAULTS["mode_split"], **(cfg.get("mode_split") or {})}
    norm = sum(shares[b] for b in bands)
    return {b: total * shares[b] / norm for b in bands}


class UVOTObsTable(MaglimObsTable):
    """Maglim ObsTable with the UVOT detector values (photon counting: no read noise)."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": 0.502,
        "read_noise": 0.0,
        "dark_current": 0.0,
        "radius": 0.15,
        "zp_err_mag": 0.01,
        "survey_name": "SWIFT",
    }


def build_swift(cfg: dict) -> SurveySetup:
    """Build the Swift UVOT follow-up survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    p = {k: {**DEFAULTS[k], **(cfg.get(k) or {})} for k in DEFAULTS}
    bands = [b for b in cfg.get("filters", UVOT) if b in UVOT]
    exp = filter_exptimes(cfg, bands)
    table = pd.DataFrame(
        {
            "time": 0.0,
            "ra": 0.0,
            "dec": 0.0,
            "filter": bands,
            "maglim": [depth_5sigma(p["zp_ab"][b], p["background"][b], exp[b]) for b in bands],
            "seeing": [p["seeing"][b] for b in bands],
            "exptime": [exp[b] for b in bands],
            "field_group": "followup",
        }
    )
    obstable = UVOTObsTable(
        table,
        zp_per_sec={b: p["zp_ab"][b] for b in bands},
        saturation_mags={b: p["saturation"][b] for b in bands},
    )
    passbands = svo_passbands(
        cfg.get("label", "SWIFT"),
        {b: SVO_IDS[b] for b in bands},
        delta_wave=cfg.get("delta_wave", 10.0),
    )
    select = {**SELECT, **(cfg.get("select") or {})}
    if select["mode"] not in ("brightness", "redshift", "fraction", "all"):
        raise ValueError(f"select.mode must be brightness, redshift, fraction or all: {select}")
    sched = {k: cfg.get(k, v) for k, v in SCHEDULE.items()}
    if sched["schedule"] not in ("trigger", "full"):
        raise ValueError(f"schedule must be 'trigger' or 'full', got {sched['schedule']!r}")
    fu = {
        "trigger_survey": cfg.get("trigger_survey", "LSST"),
        "fraction": 1.0,
        "filters": bands,
        "zmin": 0.0,
        "zmax": 99.0,
        "select": select,
        **sched,
    }
    # nominal visit days after the trigger, for the survey card
    d, days = float(sched["first_visit_days"][0]), []
    while d <= sched["end_days"]:
        days.append(round(d, 2))
        d += sched["cadence_days"] if d < sched["early_days"] else sched["late_cadence_days"]
    fu["delays_days"] = days
    return SurveySetup(
        name=cfg.get("label", "SWIFT"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=True,
        field_weights={"followup": 1.0},
        snr_detect=cfg.get("snr_detect", 5.0),
        kind="followup",
        meta={
            "source": f"Swift UVOT follow-up after the {fu['trigger_survey']} trigger",
            "followup": fu,
            "row_of_filter": {b: k for k, b in enumerate(bands)},
        },
    )
