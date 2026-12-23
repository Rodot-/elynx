"""BlackGEM: a made-up schedule from published numbers, with BlackGEM's measured filter curves.

BlackGEM publishes no exposure log, so -- as for ATLAS -- the schedule is built from the numbers in
Groot et al. (2024, PASP 136, 115003):

* Three 0.65 m telescopes (60 cm optical aperture) at La Silla, Chile, each with a 2.7 deg^2
  camera (0.564 arcsec pixels, read noise 7-8 e-), surveying from 2023-04-01 for five years.
* Standard exposures of 60 s; the telescopes reach dec +30 at most; the sky grid has about
  16,000 fields.
* Filters u, g, q, r, i, z. Transients are found in q (the broad 440-720 nm band), which is about
  1.2 mag deeper than i and almost 2 mag deeper than u; q reaches 21 mag and deeper in 60 s.
* Median seeing about 1.65 arcsec in q and i, 1.9 arcsec in u.

How the telescopes share their time between the survey modes (all-sky survey, local transient
survey, gravitational-wave follow-up) is not published, so the schedule is our choice: every
night each telescope takes 60 s exposures of the visible fields that have waited longest, one
visit being a q exposure followed by one in the next band of ``second_bands`` (u and i by
default). Options: ``second_bands: []`` for q only, and ``fast_area`` for a faster cadence on
part of the sky (a share of each night's visits goes to the fields in an RA/dec box). All numbers
can be changed in ``configs/surveys/blackgem.yaml``.

Filter curves: Table 5 of Groot et al. (2024), the whole system from the top of the atmosphere
(download once with ``scripts/fetch_blackgem_filters.py``).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx import DATA_DIR
from elynx.surveys.base import MaglimObsTable, SurveySetup, fibonacci_sphere, sun_ra_deg

BANDS = ("u", "g", "q", "r", "i", "z")
PIXEL_SCALE = 0.564  # arcsec / pixel
# AB mag giving 1 e-/s: the measured system curves (Table 5) times a 0.60 m clear aperture,
# integrated over d(ln wavelength) (custom.zp_per_sec; checked in tests/test_blackgem.py)
BLACKGEM_ZP_PER_SEC = {"u": 22.10, "g": 23.54, "q": 24.25, "r": 23.37, "i": 23.22, "z": 22.33}
# La Silla (latitude, east longitude) [degrees]
LA_SILLA = (-29.2567, -70.7346)
DEFAULTS: dict[str, Any] = {
    "start": 60036.0,  # 2023-04-01
    "end": 61862.0,  # 2028-03-31 (five years)
    "n_telescopes": 3,
    "dec_max": 30.0,
    "field_spacing_deg": 1.64,  # 2.7 deg^2 square fields
    # median 5-sigma per 60 s exposure: q from the paper (deeper than 21), i and u from its
    # q-i (1.2) and q-u (about 2) differences; g, r and z from the measured curves' dark-sky
    # differences to q (0.3, 0.7 and 2.0 mag)
    "depth": {"u": 19.3, "g": 21.0, "q": 21.3, "r": 20.6, "i": 20.1, "z": 19.3},
    "depth_scatter": 0.35,
    # dark-sky limits computed from the curves, La Silla seeing and the camera
    "depth_max": {"u": 20.7, "g": 21.9, "q": 22.2, "r": 21.5, "i": 21.1, "z": 20.2},
    "seeing": {"u": 1.9, "g": 1.8, "q": 1.65, "r": 1.65, "i": 1.65, "z": 1.6},  # arcsec
    "exptime": 60.0,
    "overhead_s": 20.0,  # read-out (7 s) and slewing per exposure
    "second_bands": ["u", "i"],  # after each q exposure, cycling
    "second_gap_min": 2.0,
    "max_hour_angle_deg": 60.0,
    "dark_hours": 9.0,  # average usable night
    "weather_loss": 0.2,  # share of telescope-nights lost
    "saturation": 12.0,
    # optional faster cadence on part of the sky: {"ra": [lo, hi], "dec": [lo, hi], "share": f}
    # gives that share of each night's visits to the fields inside the box (oldest first)
    "fast_area": None,
}


def _get(cfg: dict, key: str) -> Any:
    return cfg.get(key, DEFAULTS[key])


def make_blackgem_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Made-up BlackGEM schedule (see the module description).

    Parameters
    ----------
    cfg : dict
        The survey configuration.
    rng : numpy.random.Generator

    Returns
    -------
    pandas.DataFrame
        One row per exposure: time, ra, dec, filter, maglim, seeing, exptime, night.
    """
    fields = fibonacci_sphere(_get(cfg, "field_spacing_deg"), dec_max=_get(cfg, "dec_max"))
    ra, dec = fields["ra"].to_numpy(), fields["dec"].to_numpy()
    last_visit = np.full(len(ra), -np.inf)
    n_visits = np.zeros(len(ra), int)
    depth, depth_max = _get(cfg, "depth"), _get(cfg, "depth_max")
    scatter, seeing = _get(cfg, "depth_scatter"), _get(cfg, "seeing")
    exptime, second = float(_get(cfg, "exptime")), list(_get(cfg, "second_bands"))
    per_exposure = (exptime + float(_get(cfg, "overhead_s"))) / 86400.0
    per_visit = 1 + (1 if second else 0)
    hours = float(_get(cfg, "dark_hours"))
    visits_per_tel = int(hours / 24.0 / (per_visit * per_exposure))
    max_ha, loss = _get(cfg, "max_hour_angle_deg"), _get(cfg, "weather_loss")
    gap = float(_get(cfg, "second_gap_min")) / 1440.0
    fast = _get(cfg, "fast_area")
    in_fast = np.zeros(len(ra), bool)
    if fast:
        ra_lo, ra_hi = fast["ra"]
        in_ra = (ra >= ra_lo) & (ra <= ra_hi) if ra_lo <= ra_hi else (ra >= ra_lo) | (ra <= ra_hi)
        in_fast = in_ra & (dec >= fast["dec"][0]) & (dec <= fast["dec"][1])
        if not in_fast.any():
            raise ValueError("fast_area contains no BlackGEM fields")
    cols: dict[str, list] = {k: [] for k in ("time", "ra", "dec", "filter", "night")}
    for night in np.arange(np.floor(_get(cfg, "start")), np.floor(_get(cfg, "end")) + 1):
        midnight = night + 4.7 / 24.0  # local midnight at La Silla (UTC-4.7)
        anti_sun = (sun_ra_deg(midnight) + 180.0) % 360.0
        east = (ra - anti_sun + 180.0) % 360.0 - 180.0
        n_tel = int(np.sum(rng.uniform(size=int(_get(cfg, "n_telescopes"))) >= loss))
        if n_tel == 0:
            continue
        visible = np.where(np.abs(east) < max_ha)[0]
        # oldest first; ties (never visited) in random order
        order = visible[np.lexsort((rng.uniform(size=len(visible)), last_visit[visible]))]
        n_total = n_tel * visits_per_tel
        if fast:
            first = order[in_fast[order]][: int(round(float(fast.get("share", 0.5)) * n_total))]
            rest = order[~np.isin(order, first)][: n_total - len(first)]
            chosen = np.concatenate([first, rest])
        else:
            chosen = order[:n_total]
        last_visit[chosen] = night
        half = hours / 48.0
        t0 = midnight + np.clip(east[chosen] / 360.0, -half, half - 0.01)
        t0 += rng.uniform(-0.01, 0.01, len(chosen))
        cols["time"].append(t0)
        cols["filter"].append(np.full(len(chosen), "q"))
        for key, val in (("ra", ra[chosen]), ("dec", dec[chosen]), ("night", night)):
            cols[key].append(np.broadcast_to(val, len(chosen)))
        if second:
            cols["time"].append(t0 + gap)
            names = np.array(second)[n_visits[chosen] % len(second)]
            cols["filter"].append(names)
            for key, val in (("ra", ra[chosen]), ("dec", dec[chosen]), ("night", night)):
                cols[key].append(np.broadcast_to(val, len(chosen)))
        n_visits[chosen] += 1
    table = pd.DataFrame({k: np.concatenate(v) for k, v in cols.items()})
    f = table["filter"].to_numpy()
    med = np.array([depth[b] for b in f])
    top = np.array([depth_max[b] for b in f])
    table["maglim"] = np.minimum(med + rng.normal(0.0, scatter, len(f)), top)
    table["seeing"] = np.array([seeing[b] for b in f]) * np.exp(rng.normal(0.0, 0.15, len(f)))
    table["exptime"] = exptime
    return table.sort_values("time", kind="stable").reset_index(drop=True)


class BlackGEMMaglimObsTable(MaglimObsTable):
    """Maglim ObsTable with the BlackGEM camera values."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": PIXEL_SCALE,
        "read_noise": 7.5,
        "dark_current": 0.0,
        "radius": 0.93,  # 1.64 deg square field
        "zp_per_sec": BLACKGEM_ZP_PER_SEC,
        "zp_err_mag": 0.01,
        "survey_name": "BlackGEM",
    }


def blackgem_passbands(label: str, bands: list[str], delta_wave: float = 10.0) -> PassbandGroup:
    """The measured whole-system curves (``data/passbands/BlackGEM/system_<band>.dat``).

    Parameters
    ----------
    label : str
        Survey label.
    bands : list of str
    delta_wave : float, default 10.0
        Wavelength step [Angstrom].

    Returns
    -------
    PassbandGroup

    Raises
    ------
    FileNotFoundError
        If the curves have not been downloaded.
    """
    out = []
    for b in bands:
        path = DATA_DIR / "passbands" / "BlackGEM" / f"system_{b}.dat"
        if not path.exists():
            raise FileNotFoundError(f"{path} missing: run scripts/fetch_blackgem_filters.py")
        tab = np.loadtxt(path)
        out.append(Passband(tab, label, b, delta_wave=delta_wave, trim_quantile=1e-3, units="A"))
    return PassbandGroup(given_passbands=out)


def build_blackgem(cfg: dict) -> SurveySetup:
    """Build the BlackGEM survey (made-up schedule from published numbers, measured curves).

    The schedule is cached in ``data/blackgem`` per seed when the defaults are used.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    seed = cfg.get("cadence_seed", 2023)
    custom = any(
        k in cfg
        for k in ("start", "end", "n_telescopes", "second_bands", "dark_hours", "fast_area")
    )
    cache = DATA_DIR / "blackgem" / f"blackgem_madeup_schedule_seed{seed}.parquet"
    if cache.exists() and not custom and not cfg.get("depth") and not cfg.get("depth_max"):
        table = pd.read_parquet(cache)
    else:
        table = make_blackgem_table(cfg, np.random.default_rng(seed))
        if not custom and not cfg.get("depth") and not cfg.get("depth_max"):
            cache.parent.mkdir(parents=True, exist_ok=True)
            table.to_parquet(cache)
    from elynx.visit_atmosphere import airmass_at

    # each exposure's airmass from La Silla, for the per-visit atmosphere (#172)
    t, ra, dec = (table[c].to_numpy(float) for c in ("time", "ra", "dec"))
    table["airmass"] = airmass_at(t, ra, dec, *LA_SILLA)
    bands = [b for b in BANDS if b in set(table["filter"])]
    obstable = BlackGEMMaglimObsTable(
        table, saturation_mags={b: float(_get(cfg, "saturation")) for b in bands}
    )
    label = cfg.get("label", "BLACKGEM")
    return SurveySetup(
        name=label,
        obstable=obstable,
        passbands=blackgem_passbands(label, bands, cfg.get("delta_wave", 10.0)),
        noise_model=PoissonFluxNoiseModel(),
        snr_detect=cfg.get("snr_detect", 5.0),
        min_visits=cfg.get("min_visits", 2),
        meta={"source": f"made-up BlackGEM schedule from published numbers (seed {seed})"},
    )
