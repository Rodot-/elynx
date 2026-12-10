"""DECam (Dark Energy Survey) -- SYNTHETIC DES-like cadence, location free.

Each object is assigned to one tier with probability ``tier_weights`` (default: area of the
tier / area of the simulated sky band, with the Wide survey covering
``wide_coverage_fraction`` of the band):

* ``sn_<field>``: the 10 DES supernova fields (Kessler et al. 2015; Smith et al. 2020;
  DES Collaboration 2024): 8 *shallow* fields (C1, C2, E1, E2, S1, S2, X1, X2) and 2 *deep*
  fields (C3, X3), each ~2.7 deg^2, observed in griz every ``sn_cadence_days`` (~7 d, with
  ``sn_weather_loss`` of the visits lost) during ``sn_n_seasons`` August-February seasons.
* ``wide_<k>``: the DES Wide survey (~5000 deg^2, grizY), ~10 single-epoch 90-s visits per
  band spread over six seasons (Abbott et al. 2018, 2021).  Implemented as ``n_wide_groups``
  sub-fields, each with its own random visit epochs.
* ``none``: positions outside the DES footprint (no observations).

Depths (5 sigma, point source, per visit), exposure times and PSF sizes are approximate
published values and are all configurable in ``configs/surveys/decam.yaml``.  Field-group
assignment ignores the object's RA/Dec (as for Euclid and Roman).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx.surveys.base import MaglimObsTable, SurveySetup, svo_passbands

DECAM_SVO = {b: f"CTIO/DECam.{b}" for b in ("u", "g", "r", "i", "z", "Y")}
SN_FIELDS = {
    "C1": "shallow",
    "C2": "shallow",
    "C3": "deep",
    "E1": "shallow",
    "E2": "shallow",
    "S1": "shallow",
    "S2": "shallow",
    "X1": "shallow",
    "X2": "shallow",
    "X3": "deep",
}
DEFAULTS: dict[str, Any] = {
    "zp_per_sec": {
        "u": 24.6,
        "g": 26.4,
        "r": 26.6,
        "i": 26.4,
        "z": 26.0,
        "Y": 25.0,
    },  # AB mag giving 1 e-/s
    "seeing": {"u": 1.3, "g": 1.2, "r": 1.05, "i": 0.95, "z": 0.9, "Y": 0.95},  # PSF FWHM [arcsec]
    "saturation": {"u": 14.0, "g": 15.5, "r": 15.5, "i": 15.5, "z": 15.0, "Y": 14.0},
    "sn_shallow": {
        "filters": ["g", "r", "i", "z"],
        "depth": {"g": 23.7, "r": 23.6, "i": 23.5, "z": 23.3},
        "exptime": {"g": 175.0, "r": 150.0, "i": 200.0, "z": 400.0},
    },
    "sn_deep": {
        "filters": ["g", "r", "i", "z"],
        "depth": {"g": 24.6, "r": 24.6, "i": 24.5, "z": 24.3},
        "exptime": {"g": 600.0, "r": 1200.0, "i": 1800.0, "z": 3630.0},
    },
    "wide": {
        "filters": ["g", "r", "i", "z", "Y"],
        "depth": {"g": 24.3, "r": 24.1, "i": 23.5, "z": 22.9, "Y": 21.4},
        "exptime": {"g": 90.0, "r": 90.0, "i": 90.0, "z": 90.0, "Y": 45.0},
    },
}


class DECamObsTable(MaglimObsTable):
    """Maglim ObsTable with the DECam camera values (pixel scale, read noise, zero points)."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": 0.263,
        "read_noise": 7.0,
        "dark_current": 0.0,
        "radius": 1.1,
        "zp_err_mag": 0.005,
        "survey_name": "DECAM",
    }


def _tier(cfg: dict, name: str) -> dict:
    d = DEFAULTS[name]
    c = cfg.get(name) or {}
    return {
        "filters": list(c.get("filters", d["filters"])),
        "depth": {**d["depth"], **(c.get("depth") or {})},
        "exptime": {**d["exptime"], **(c.get("exptime") or {})},
    }


def _season_times(
    rng: np.random.Generator, start: float, n_seasons: int, season_days: float, n: int
) -> np.ndarray:
    """``n`` random epochs inside the observing seasons."""
    season = rng.integers(0, n_seasons, n)
    return start + 365.25 * season + rng.uniform(0, season_days, n)


def make_decam_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic DECam cadence (see the module description).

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
    seeing = {**DEFAULTS["seeing"], **(cfg.get("seeing") or {})}
    start = float(cfg.get("start_mjd", 56535.0))
    season_days = float(cfg.get("season_days", 165.0))
    dscat, sscat = float(cfg.get("depth_scatter", 0.25)), float(cfg.get("seeing_scatter", 0.15))
    rows: list[tuple] = []

    def add(t: float, band: str, tier: dict, group: str) -> None:
        s = seeing[band] * np.exp(rng.normal(0, sscat))
        rows.append(
            (
                t,
                0.0,
                0.0,
                band,
                tier["depth"][band] + rng.normal(0, dscat),
                s,
                tier["exptime"][band],
                group,
            )
        )

    # supernova fields: visit every ~cadence days, griz within ~0.1 d
    fields = cfg.get("sn_fields", SN_FIELDS)
    cad, loss = float(cfg.get("sn_cadence_days", 7.0)), float(cfg.get("sn_weather_loss", 0.15))
    for fname, depth_kind in fields.items():
        tier = _tier(cfg, f"sn_{depth_kind}")
        for season in range(int(cfg.get("sn_n_seasons", 5))):
            t = start + 365.25 * season + rng.uniform(0, cad)
            while t < start + 365.25 * season + season_days:
                if rng.uniform() >= loss:
                    for k, b in enumerate(tier["filters"]):
                        add(t + 0.03 * k, b, tier, f"sn_{fname}")
                t += cad * rng.uniform(0.7, 1.3)
    # wide survey: independent random epochs per band
    wide = _tier(cfg, "wide")
    n_ep = int(cfg.get("wide_epochs_per_band", 10))
    n_seasons_w = int(cfg.get("wide_n_seasons", 6))
    for j in range(int(cfg.get("n_wide_groups", 1000))):
        for b in wide["filters"]:
            for t in _season_times(rng, start, n_seasons_w, season_days, n_ep):
                add(t, b, wide, f"wide_{j:05d}")
    return pd.DataFrame(
        rows, columns=["time", "ra", "dec", "filter", "maglim", "seeing", "exptime", "field_group"]
    )


def field_weights(cfg: dict, groups: list[str]) -> dict:
    """Tier probabilities: by area unless ``tier_weights`` gives them explicitly.

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    groups : list of str
        Field groups in the visit table (``sn_<field>`` and ``wide_<n>``).

    Returns
    -------
    dict
        {field group: probability}, plus ``none`` for objects outside every field.
    """
    sky_area = float(cfg.get("sim_sky_area_deg2", 16270.0))
    fields = cfg.get("sn_fields", SN_FIELDS)
    tw = cfg.get("tier_weights") or {}
    field_area = float(cfg.get("sn_field_area_deg2", 2.7))
    w_shallow = tw.get(
        "sn_shallow", field_area * sum(v == "shallow" for v in fields.values()) / sky_area
    )
    w_deep = tw.get("sn_deep", field_area * sum(v == "deep" for v in fields.values()) / sky_area)
    w_wide = tw.get("wide", float(cfg.get("wide_coverage_fraction", 0.12)))
    n_sh = max(sum(v == "shallow" for v in fields.values()), 1)
    n_dp = max(sum(v == "deep" for v in fields.values()), 1)
    wide_groups = [g for g in groups if g.startswith("wide_")]
    weights = {
        f"sn_{f}": (w_shallow / n_sh if k == "shallow" else w_deep / n_dp)
        for f, k in fields.items()
    }
    weights.update({g: w_wide / max(len(wide_groups), 1) for g in wide_groups})
    weights["none"] = max(1.0 - sum(weights.values()), 0.0)
    return weights


def build_decam(cfg: dict) -> SurveySetup:
    """Build the DECam (DES-like wide and deep fields) survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    rng = np.random.default_rng(cfg.get("cadence_seed", 2013))
    table = make_decam_table(cfg, rng).sort_values("time").reset_index(drop=True)
    bands = sorted(set(table["filter"]), key="ugrizY".index)
    zp = {**DEFAULTS["zp_per_sec"], **(cfg.get("zp_per_sec") or {})}
    sat = {**DEFAULTS["saturation"], **(cfg.get("saturation") or {})}
    obstable = DECamObsTable(
        table, zp_per_sec={b: zp[b] for b in bands}, saturation_mags={b: sat[b] for b in bands}
    )
    passbands = svo_passbands(
        cfg.get("label", "DECAM"),
        {b: DECAM_SVO[b] for b in bands},
        delta_wave=cfg.get("delta_wave", 10.0),
    )
    return SurveySetup(
        name=cfg.get("label", "DECAM"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=True,
        field_weights=field_weights(cfg, sorted(table["field_group"].unique())),
        snr_detect=cfg.get("snr_detect", 5.0),
        meta={"source": "synthetic DES-like cadence: SN fields (shallow/deep) + Wide survey"},
    )
