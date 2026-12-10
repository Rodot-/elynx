"""Euclid (VIS + NISP Y, J, H) -- SYNTHETIC cadence for the Wide and Deep surveys.

Euclid is treated as a *location-free* survey (like Roman): each object is assigned to a
tier with probability given by ``tier_weights`` (default: by area, times the fraction of the
simulated sky covered by the Wide survey):

* ``wide``: one visit (VIS and NISP Y, J, H within ~1.2 h) at a random epoch of the
  ~6-year survey (Euclid Collaboration: Scaramella et al. 2022; Mellier et al. 2025).
  Implemented as ``n_wide_epochs`` sub-fields with one visit each, so the visit epoch is
  random relative to the transient.
* ``deep``: the Euclid Deep Fields (~53 deg^2), revisited every ``deep_cadence_days``
  (about 40 visits over 6 years), each visit at Wide depth.
* ``none``: positions not covered by Euclid (no observations).

Per-visit 5-sigma point-source depths, zero points, exposure times and PSF sizes are
configurable (``configs/surveys/euclid.yaml``); defaults are approximate published values.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx.surveys.base import MaglimObsTable, SurveySetup, svo_passbands

EUCLID_SVO = {
    "VIS": "Euclid/VIS.vis",
    "Y": "Euclid/NISP.Y",
    "J": "Euclid/NISP.J",
    "H": "Euclid/NISP.H",
}
DEFAULTS = {
    "depth": {"VIS": 25.9, "Y": 24.3, "J": 24.5, "H": 24.4},  # 5 sigma point source, one visit
    "exptime": {"VIS": 2264.0, "Y": 349.0, "J": 349.0, "H": 349.0},  # 4 dithers
    "zp_per_sec": {"VIS": 25.6, "Y": 25.0, "J": 25.25, "H": 25.2},  # AB mag giving 1 e-/s
    "seeing": {"VIS": 0.17, "Y": 0.45, "J": 0.47, "H": 0.49},  # PSF FWHM [arcsec]
    "pixel_scale": {"VIS": 0.1, "Y": 0.3, "J": 0.3, "H": 0.3},
    "saturation": {"VIS": 18.0, "Y": 16.0, "J": 16.0, "H": 16.0},
}


class EuclidObsTable(MaglimObsTable):
    """Maglim ObsTable with the Euclid camera values (pixel scale, read noise, zero points)."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": 0.1,  # overwritten per row through the seeing column (see build_euclid)
        "read_noise": 5.0,
        "dark_current": 0.005,
        "radius": 0.5,
        "zp_err_mag": 0.005,
        "survey_name": "EUCLID",
    }


def make_euclid_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic Euclid cadence (see the module description).

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    pandas.DataFrame
        One row per exposure: time, ra, dec, filter, maglim, seeing, exptime.
    """
    p = {k: {**DEFAULTS[k], **(cfg.get(k) or {})} for k in DEFAULTS}
    start, dur = cfg.get("start_mjd", 60354.0), cfg.get("duration_days", 2190.0)
    bands = list(cfg.get("filters", list(EUCLID_SVO)))
    scat = cfg.get("depth_scatter", 0.15)
    rows: list[tuple] = []

    def visit(t: float, group: str) -> None:
        for k, b in enumerate(bands):
            # PSF FWHM scaled to a common 0.1"/pix grid so one pixel_scale serves all bands
            seeing = p["seeing"][b] * 0.1 / p["pixel_scale"][b]
            rows.append(
                (
                    t + 0.02 * k,
                    0.0,
                    0.0,
                    b,
                    p["depth"][b] + rng.normal(0, scat),
                    seeing,
                    p["exptime"][b],
                    group,
                )
            )

    for j in range(int(cfg.get("n_wide_epochs", 2000))):
        visit(start + rng.uniform(0, dur), f"wide_{j:05d}")
    for t in np.arange(start, start + dur, cfg.get("deep_cadence_days", 55.0)):
        visit(t + rng.uniform(0, 5), "deep")
    return pd.DataFrame(
        rows, columns=["time", "ra", "dec", "filter", "maglim", "seeing", "exptime", "field_group"]
    )


def build_euclid(cfg: dict) -> SurveySetup:
    """Build the Euclid survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    rng = np.random.default_rng(cfg.get("cadence_seed", 2024))
    table = make_euclid_table(cfg, rng).sort_values("time").reset_index(drop=True)
    p = {k: {**DEFAULTS[k], **(cfg.get(k) or {})} for k in DEFAULTS}
    bands = list(cfg.get("filters", list(EUCLID_SVO)))
    zp = {b: p["zp_per_sec"][b] for b in bands}
    obstable = EuclidObsTable(
        table, zp_per_sec=zp, saturation_mags={b: p["saturation"][b] for b in bands}
    )
    passbands = svo_passbands(
        cfg.get("label", "EUCLID"),
        {b: EUCLID_SVO[b] for b in bands},
        delta_wave=cfg.get("delta_wave", 20.0),
    )
    wide_groups = sorted(g for g in table["field_group"].unique() if g.startswith("wide_"))
    cov = float(cfg.get("wide_coverage_fraction", 0.45))
    w_wide, w_deep = (
        cfg.get("tier_weights", {}).get("wide"),
        cfg.get("tier_weights", {}).get("deep"),
    )
    # area of the default dec band (-32, 15)
    sky_area = float(cfg.get("sim_sky_area_deg2", 16270.0))
    w_deep = float(w_deep) if w_deep is not None else cfg.get("deep_area_deg2", 53.0) / sky_area
    w_wide = float(w_wide) if w_wide is not None else max(cov - w_deep, 0.0)
    weights = {g: w_wide / len(wide_groups) for g in wide_groups}
    weights["deep"] = w_deep
    weights["none"] = max(1.0 - w_wide - w_deep, 0.0)
    return SurveySetup(
        name=cfg.get("label", "EUCLID"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=True,
        field_weights=weights,
        snr_detect=cfg.get("snr_detect", 5.0),
        meta={"source": "synthetic Euclid Wide (single visit) + Deep Fields cadence"},
    )
