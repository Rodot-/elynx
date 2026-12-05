"""Synthetic Pan-STARRS1 survey cadence.

The PS1 exposure-level metadata (frame MJDs) is not available through the public PS1
DR2 TAP service, so -- as agreed for this project -- the cadence is *estimated* from
published survey statistics (Chambers et al. 2016, arXiv:1612.05560; Tonry et al. 2012):

3pi Steradian Survey (``mode: 3pi``)
    * 2010-05 to 2014-03, dec > -30 deg, 7 deg^2 FoV (radius 1.5 deg).
    * Each field is visited while it is within ``season_halfwidth`` days of opposition.
    * ~12 single-exposure epochs per filter over the survey, taken as TTI pairs
      (2 exposures ~15 min apart) -> ``pairs_per_year`` per filter.
    * Single-exposure 5-sigma depths g,r,i,z,y = 22.0, 21.8, 21.5, 20.9, 19.7 (scatter
      ``depth_scatter``), exposure times 43, 40, 45, 30, 30 s.

Medium Deep Survey (``mode: mds``, location free)
    * 10 fields observed nightly in a 3-night filter rotation (g+r, i, z) with y near
      full moon, during a ~6-month season per year.
    * Nightly stacked 5-sigma depths ~23.3 (g,r,i,z) and 21.7 (y).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx import DATA_DIR
from elynx.surveys.base import MaglimObsTable, SurveySetup, fibonacci_sphere, sun_ra_deg

PS1_FILTERS = ["g", "r", "i", "z", "y"]
# AB mag giving 1 e-/s (Tonry et al. 2012)
PS1_ZP_PER_SEC = {"g": 24.41, "r": 24.68, "i": 24.56, "z": 24.22, "y": 23.24}
PS1_3PI_DEPTH = {"g": 22.0, "r": 21.8, "i": 21.5, "z": 20.9, "y": 19.7}
PS1_3PI_EXPTIME = {"g": 43.0, "r": 40.0, "i": 45.0, "z": 30.0, "y": 30.0}
PS1_SEEING = {"g": 1.31, "r": 1.19, "i": 1.11, "z": 1.07, "y": 1.02}
PS1_MDS_DEPTH = {"g": 23.3, "r": 23.3, "i": 23.3, "z": 23.1, "y": 21.7}
PS1_MDS_EXPTIME = {"g": 8 * 113.0, "r": 8 * 113.0, "i": 8 * 240.0, "z": 8 * 240.0, "y": 8 * 213.0}

MJD_START = 55317.0  # 2010-05-01
MJD_END = 56747.0  # 2014-03-31


class PS1MaglimObsTable(MaglimObsTable):
    """Maglim ObsTable with the PS1 camera values (pixel scale, read noise, zero points)."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": 0.258,
        "read_noise": 6.0,
        "dark_current": 0.0,
        "radius": 1.5,
        "zp_per_sec": PS1_ZP_PER_SEC,
        "zp_err_mag": 0.01,
        "survey_name": "PS1",
    }


def make_ps1_3pi_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic 3pi Steradian Survey cadence (see the module description).

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    rng : numpy.random.Generator

    Returns
    -------
    pandas.DataFrame
        One row per exposure: time, ra, dec, filter, maglim, seeing, exptime.
    """
    fields = fibonacci_sphere(cfg.get("field_spacing_deg", 2.65), dec_min=-31.0)
    halfwidth = cfg.get("season_halfwidth", 75.0)
    pairs_per_year = cfg.get("pairs_per_year", 1.7)
    depth_scatter = cfg.get("depth_scatter", 0.25)
    rows = []
    years = np.arange(MJD_START, MJD_END, 365.25)
    # MJD of opposition for each field each year: sun RA = field RA + 180.
    grid = np.arange(MJD_START - 400, MJD_END + 400, 1.0)
    sun_ra = sun_ra_deg(grid)
    for _, fld in fields.iterrows():
        target = (fld.ra + 180.0) % 360
        dra = np.abs((sun_ra - target + 180) % 360 - 180)
        opp = grid[np.where((dra[1:-1] < dra[:-2]) & (dra[1:-1] <= dra[2:]))[0] + 1]
        for f in PS1_FILTERS:
            for y0 in years:
                y_opp = opp[(opp >= y0 - 180) & (opp < y0 + 185)]
                if len(y_opp) == 0:
                    continue
                n_pairs = rng.poisson(pairs_per_year)
                for _ in range(n_pairs):
                    night = np.floor(y_opp[0] + rng.uniform(-halfwidth, halfwidth))
                    t1 = night + 0.25 + rng.uniform(0, 0.3)
                    if not (MJD_START <= t1 <= MJD_END):
                        continue
                    depth = PS1_3PI_DEPTH[f] + rng.normal(0, depth_scatter)
                    seeing = PS1_SEEING[f] * np.exp(rng.normal(0, 0.15))
                    for t in (t1, t1 + 15.0 / 1440.0):
                        rows.append(
                            (t, fld.ra, fld.dec, f, depth, seeing, PS1_3PI_EXPTIME[f], "3pi")
                        )
    return pd.DataFrame(
        rows, columns=["time", "ra", "dec", "filter", "maglim", "seeing", "exptime", "field_group"]
    )


def make_ps1_mds_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Location-free Medium Deep Survey cadence: one generic field, seasons of ~180 days per year.

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    rng : numpy.random.Generator

    Returns
    -------
    pandas.DataFrame
        One row per nightly stack.
    """
    season = cfg.get("mds_season_days", 180.0)
    depth_scatter = cfg.get("depth_scatter", 0.25)
    weather_loss = cfg.get("weather_loss", 0.3)
    rows = []
    for y0 in np.arange(MJD_START, MJD_END, 365.25):
        nights = np.arange(np.floor(y0), np.floor(y0) + season)
        for k, night in enumerate(nights):
            if rng.uniform() < weather_loss:
                continue
            moon_phase = ((night - 51550.3) / 29.53) % 1.0  # 0 = new moon, 0.5 = full
            if abs(moon_phase - 0.5) < 0.12:
                filts = ["y"]
            else:
                filts = [["g", "r"], ["i"], ["z"]][k % 3]
            for f in filts:
                t = night + 0.3 + rng.uniform(0, 0.2)
                rows.append(
                    (
                        t,
                        0.0,
                        0.0,
                        f,
                        PS1_MDS_DEPTH[f] + rng.normal(0, depth_scatter),
                        PS1_SEEING[f] * np.exp(rng.normal(0, 0.15)),
                        PS1_MDS_EXPTIME[f],
                        "mds",
                    )
                )
    return pd.DataFrame(
        rows, columns=["time", "ra", "dec", "filter", "maglim", "seeing", "exptime", "field_group"]
    )


def build_ps1(cfg: dict) -> SurveySetup:
    """Build the PS1 survey (``mode: 3pi`` or ``mds``).

    The cadence is cached in ``data/ps1`` per mode and seed.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    mode = cfg.get("mode", "3pi")
    seed = cfg.get("cadence_seed", 2010)
    cache = DATA_DIR / "ps1" / f"ps1_synthetic_{mode}_seed{seed}.parquet"
    if cache.exists():
        table = pd.read_parquet(cache)
    else:
        rng = np.random.default_rng(seed)
        table = make_ps1_3pi_table(cfg, rng) if mode == "3pi" else make_ps1_mds_table(cfg, rng)
        table = table.sort_values("time").reset_index(drop=True)
        cache.parent.mkdir(parents=True, exist_ok=True)
        table.to_parquet(cache)
    obstable = PS1MaglimObsTable(table, saturation_mags={f: 13.5 for f in PS1_FILTERS})
    passbands = PassbandGroup(
        given_passbands=[
            Passband.from_sncosmo("PS1", f, f"ps1::{f}", delta_wave=cfg.get("delta_wave", 10.0))
            for f in PS1_FILTERS
        ]
    )
    return SurveySetup(
        name=cfg.get("label", "PS1"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=(mode == "mds"),
        field_weights={"mds": 1.0} if mode == "mds" else {},
        snr_detect=cfg.get("snr_detect", 5.0),
        min_visits=cfg.get("min_visits", 4),
        meta={"source": f"synthetic PS1 {mode} cadence (seed {seed})"},
    )
