"""ATLAS: a made-up schedule from published numbers, with ATLAS's measured filter curves.

ATLAS publishes no per-exposure log, so -- as for PS1 -- the schedule is built from published
survey numbers (Tonry et al. 2018, PASP 130, 064505; Smith et al. 2020, PASP 132, 085002):

* Two units in Hawaii: Haleakala (from 2015-06) and Mauna Loa (from 2017-02), 0.5 m Schmidt
  telescopes with 29 deg^2 cameras (1.86 arcsec pixels, read noise about 11 e-).
* Together they cover the sky north of dec -50 every two nights: each night every unit
  observes a quarter of the visible sky, four 30 s exposures per field over about an hour.
* Filter: Haleakala uses cyan (c, 420-650 nm) near new moon and orange (o, 560-820 nm) the rest
  of the month; Mauna Loa stays in o.
* Depth per exposure: c about 19.5 on dark nights, o about 19.0 when the Moon is up
  (Smith et al. 2020), with a spread from weather and seeing.
* Option ``nightly_stack``: combine each field's exposures from one night into one point (a
  quarter of the rows, 0.75 mag deeper). Off by default: every exposure is kept, as ATLAS's own
  forced photometry reports them.
* Seeing: about 2 pixels (3.7 arcsec) in o and 2.4 pixels in c on Haleakala, 2.8 pixels on
  Mauna Loa (Tonry et al. 2018).

The southern units (Chile, South Africa) are not included: their start dates and numbers were
not found in the papers above. Filter curves: SVO ``Misc/Atlas.cyan`` and ``Misc/Atlas.orange``
("total transmission, including filter, optics, detector and atmosphere").
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx import DATA_DIR
from elynx.surveys.base import (
    MaglimObsTable,
    SurveySetup,
    fibonacci_sphere,
    sun_ra_deg,
    svo_passbands,
)

ATLAS_SVO = {"c": "Misc/Atlas.cyan", "o": "Misc/Atlas.orange"}
# AB mag giving 1 e-/s: the SVO total-throughput curves times the 0.14 m^2 effective
# collecting area (Tonry et al. 2018), integrated over d(ln wavelength).
ATLAS_ZP_PER_SEC = {"c": 23.37, "o": 23.25}
PIXEL_SCALE = 1.86  # arcsec / pixel
# (first night, last night) of each unit in the default period
UNITS = {
    "HKO": (57174.0, 59580.0),
    "MLO": (57785.0, 59580.0),
}  # 2015-06-01 / 2017-02-01 .. 2021-12-31
# (latitude, east longitude) of each unit's site [degrees], for each exposure's airmass (#172)
SITES = {"HKO": (20.7075, -156.2571), "MLO": (19.5362, -155.5763)}
DEFAULTS = {
    "depth": {"c": 19.5, "o": 19.0},  # median 5-sigma per 30 s exposure
    "depth_scatter": 0.35,
    "depth_max": 19.8,  # best nights
    "seeing": {"HKO": {"c": 4.5, "o": 3.7}, "MLO": {"c": 5.2, "o": 5.2}},  # arcsec
    "exptime": 30.0,
    "n_exposures": 4,  # per field per night ...
    "exposure_spacing_min": 15.0,  # ... this far apart
    "dec_min": -50.0,
    "field_spacing_deg": 5.4,
    # fields within this of the anti-Sun meridian are up at some time of the night; with 110 deg
    # each unit takes about 750 exposures a night (Tonry et al. 2018: about 900)
    "max_hour_angle_deg": 110.0,
    "night_half_length": 0.22,  # days either side of midnight
    "weather_loss": 0.3,  # share of unit-nights lost
    "cyan_days": 7.0,  # Haleakala uses c within this many days of new moon
    "saturation": 12.5,
}


def _get(cfg: dict, key: str) -> Any:
    return cfg.get(key, DEFAULTS[key])


def make_atlas_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Made-up ATLAS schedule (see the module description).

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    rng : numpy.random.Generator

    Returns
    -------
    pandas.DataFrame
        One row per exposure: time, ra, dec, filter, maglim, seeing, exptime, unit, night.
    """
    fields = fibonacci_sphere(_get(cfg, "field_spacing_deg"), dec_min=_get(cfg, "dec_min"))
    ra, dec = fields["ra"].to_numpy(), fields["dec"].to_numpy()
    fid = np.arange(len(fields))
    # each unit takes half of the fields; each field is due every second night
    unit_of = np.where((fid // 2) % 2 == 0, "HKO", "MLO")
    parity = fid % 2
    depth, scatter, depth_max = (
        _get(cfg, "depth"),
        _get(cfg, "depth_scatter"),
        _get(cfg, "depth_max"),
    )
    seeing, exptime = _get(cfg, "seeing"), _get(cfg, "exptime")
    n_exp, spacing = int(_get(cfg, "n_exposures")), _get(cfg, "exposure_spacing_min") / 1440.0
    max_ha, loss = _get(cfg, "max_hour_angle_deg"), _get(cfg, "weather_loss")
    cyan_days, half_night = _get(cfg, "cyan_days"), _get(cfg, "night_half_length")
    units = cfg.get("units", UNITS)
    first = min(u[0] for u in units.values())
    last = max(u[1] for u in units.values())
    cols: dict[str, list] = {
        k: [] for k in ("time", "ra", "dec", "filter", "maglim", "seeing", "unit", "night")
    }
    for night in np.arange(np.floor(first), np.floor(last) + 1):
        midnight = night + 10.0 / 24.0  # local midnight in Hawaii (UTC-10)
        anti_sun = (sun_ra_deg(midnight) + 180.0) % 360.0
        east = (ra - anti_sun + 180.0) % 360.0 - 180.0  # deg east of the midnight meridian
        moon_age = (night - 51550.3) % 29.53  # days since new moon
        dark = min(moon_age, 29.53 - moon_age) <= cyan_days
        for unit, (u0, u1) in units.items():
            if not (u0 <= night <= u1) or rng.uniform() < loss:
                continue
            band = "c" if (unit == "HKO" and dark) else "o"
            sel = np.where((unit_of == unit) & (parity == night % 2) & (np.abs(east) < max_ha))[0]
            for i in sel:
                # observed near transit, kept inside the night
                t0 = midnight + np.clip(east[i] / 360.0, -half_night, half_night - 0.05)
                t0 += rng.uniform(-0.01, 0.01)
                m5 = min(depth[band] + rng.normal(0.0, scatter), depth_max)
                fwhm = seeing[unit][band] * np.exp(rng.normal(0.0, 0.12))
                for k in range(n_exp):
                    cols["time"].append(t0 + k * spacing)
                    cols["ra"].append(ra[i])
                    cols["dec"].append(dec[i])
                    cols["filter"].append(band)
                    cols["maglim"].append(m5 + rng.normal(0.0, 0.05))
                    cols["seeing"].append(fwhm)
                    cols["unit"].append(unit)
                    cols["night"].append(night)
    table = pd.DataFrame(cols)
    table["exptime"] = exptime
    return table


def stack_nightly(table: pd.DataFrame) -> pd.DataFrame:
    """Combine each field's exposures from one night into one point (option ``nightly_stack``).

    The combined depth adds the exposures' noise in inverse variance (four equal exposures:
    0.75 mag deeper); time and seeing are the averages, exposure times add up.

    Parameters
    ----------
    table : pandas.DataFrame
        The per-exposure schedule (from :func:`make_atlas_table`).

    Returns
    -------
    pandas.DataFrame
        One row per unit, night, field and filter, in time order.
    """
    t = table.assign(inv_var=10.0 ** (0.8 * table["maglim"]))  # 1 / (5-sigma flux)^2
    g = t.groupby(["unit", "night", "ra", "dec", "filter"], sort=False)
    out = g.agg(
        time=("time", "mean"),
        seeing=("seeing", "mean"),
        exptime=("exptime", "sum"),
        inv_var=("inv_var", "sum"),
    ).reset_index()
    out["maglim"] = 1.25 * np.log10(out.pop("inv_var"))
    cols = ["time", "ra", "dec", "filter", "maglim", "seeing", "unit", "night", "exptime"]
    return out[cols].sort_values("time", kind="stable").reset_index(drop=True)


def schedule_airmass(table: pd.DataFrame) -> np.ndarray:
    """Each exposure's airmass, from its unit's site, its time and its field (issue #172).

    The hour angle is the local sidereal time minus the field's right ascension (GMST from the
    MJD; good to well under a degree, plenty for the airmass).

    Parameters
    ----------
    table : pandas.DataFrame
        The schedule (``time``, ``ra``, ``dec``, ``unit``).

    Returns
    -------
    numpy.ndarray
        Airmass, capped at 10 (ATLAS fields stay above about 20 degrees).
    """
    from elynx.visit_atmosphere import airmass

    out = np.full(len(table), np.nan)
    gmst = 280.46061837 + 360.98564736629 * (table["time"].to_numpy(float) - 51544.5)
    unit = table["unit"].astype(str).to_numpy()
    for u, (lat, lon) in SITES.items():
        m = unit == u
        ha = (gmst[m] + lon - table["ra"].to_numpy(float)[m] + 180.0) % 360.0 - 180.0
        out[m] = airmass(lat, table["dec"].to_numpy(float)[m], ha)
    return np.minimum(out, 10.0)


class ATLASMaglimObsTable(MaglimObsTable):
    """Maglim ObsTable with the ATLAS camera values."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": PIXEL_SCALE,
        "read_noise": 11.0,
        "dark_current": 0.0,
        "radius": 3.8,  # 5.4 deg square field
        "zp_per_sec": ATLAS_ZP_PER_SEC,
        "zp_err_mag": 0.01,
        "survey_name": "ATLAS",
    }


def build_atlas(cfg: dict) -> SurveySetup:
    """Build the ATLAS survey (made-up schedule from published numbers, real filter curves).

    The schedule is cached in ``data/atlas`` per seed.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    seed = cfg.get("cadence_seed", 2015)
    cache = DATA_DIR / "atlas" / f"atlas_madeup_schedule_seed{seed}.parquet"
    if cache.exists() and not cfg.get("units"):
        table = pd.read_parquet(cache)
    else:
        table = make_atlas_table(cfg, np.random.default_rng(seed))
        table = table.sort_values("time").reset_index(drop=True)
        if not cfg.get("units"):
            cache.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(cache)
    if cfg.get("nightly_stack", False):
        table = stack_nightly(table)
    table["airmass"] = schedule_airmass(table)  # computed, so cached schedules get it too
    bands = [b for b in ("c", "o") if b in set(table["filter"])]
    obstable = ATLASMaglimObsTable(
        table, saturation_mags={b: float(_get(cfg, "saturation")) for b in bands}
    )
    passbands = svo_passbands(
        cfg.get("label", "ATLAS"),
        {b: ATLAS_SVO[b] for b in bands},
        delta_wave=cfg.get("delta_wave", 10.0),
    )
    return SurveySetup(
        name=cfg.get("label", "ATLAS"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        snr_detect=cfg.get("snr_detect", 5.0),
        min_visits=cfg.get("min_visits", 4),
        meta={
            "source": f"made-up ATLAS schedule from published numbers (seed {seed})"
            + (", each night's exposures of a field combined" if cfg.get("nightly_stack") else "")
        },
    )
