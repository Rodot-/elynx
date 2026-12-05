"""A-priori detectability limit (z_max) per class.

For a grid of redshifts we draw ``zmax_samples`` objects from the class population (no Milky
Way or host dust), evaluate their noiseless light curves in every filter of every enabled
survey, and take the brightest ``zmax_bright_quantile`` of the peak magnitudes. The class is
considered detectable at redshift z if, in any survey filter, that bright-tail peak is
brighter than the filter's deep single-epoch 5-sigma depth plus ``zmax_margin_mag``.
``z_max`` is the largest such redshift (coarse grid + bisection).

Survey depths are computed from each survey's own noise model (flux with S/N = 5 for a
sample of its observations), so the same definition is used for every survey.
"""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING

import numpy as np

from elynx import DATA_DIR
from elynx.models.factory import LABEL
from elynx.simulate import passband_rest_ok

if TYPE_CHECKING:
    from astropy.cosmology import FlatLambdaCDM

    from elynx.models.factory import ModelSpec
    from elynx.surveys.base import SurveySetup

logger = logging.getLogger(__name__)


def survey_depths(
    survey: SurveySetup, quantile: float = 0.95, nrows: int = 300, seed: int = 0
) -> dict:
    """5-sigma point-source depth per filter, from the survey's noise model.

    Parameters
    ----------
    survey : Survey
    quantile : float, default 0.95
        Quantile of the single-observation depths (0.95: the deep end).
    nrows : int, default 300
        Observations sampled per filter.
    seed : int, default 0

    Returns
    -------
    dict of str to float
        {filter: AB mag}.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for f in survey.filter_names:
        rows = np.nonzero(survey.filters == f)[0]
        if len(rows) == 0:
            continue
        rows = rng.choice(rows, size=min(nrows, len(rows)), replace=False)
        flux = np.full(len(rows), 1000.0)  # nJy
        for _ in range(30):
            sig = survey.noise_model.compute_flux_error(
                flux, obs_table=survey.obstable, indices=rows, rng=rng
            )
            flux = 5.0 * np.asarray(sig)
        mags = 31.4 - 2.5 * np.log10(flux)
        out[f] = float(np.quantile(mags, quantile))
    return out


def _bright_peak_mags(spec, survey, z, cfg, cosmo, rng):
    n = cfg["redshift"].get("zmax_samples", 400)
    q = cfg["redshift"].get("zmax_bright_quantile", 0.01)
    dist = cosmo.luminosity_distance(z).to_value("pc")
    dm = 5 * np.log10(dist / 10)
    par = spec.sample(n, np.full(n, z), rng, np.full(n, dm))
    given = {
        "ra": np.zeros(n),
        "dec": np.zeros(n),
        "redshift": np.full(n, z),
        "t0": np.zeros(n),
        "distance": np.full(n, dist),
        "mwebv": np.zeros(n),
    }
    for k, v in par.items():
        if k in spec.model.setters:
            given[k] = np.zeros(n) if k == "host_ebv" else np.asarray(v)
    states = spec.model.sample_parameters(given_args={LABEL: given}, num_samples=n, rng_info=rng)
    wb, wa = spec.window_rest
    t = np.linspace(wb, wa, 60) * (1 + z)
    peaks: dict[str, list] = {f: [] for f in survey.filter_names}
    for i, st in enumerate(states):
        p_i = {k: (v[i] if np.ndim(v) else v) for k, v in par.items()}
        wr = spec.wave_range(p_i)
        fl = [
            f
            for f in survey.filter_names
            if passband_rest_ok(survey.passbands[f], z, wr, cfg.get("min_band_coverage", 0.95))
        ]
        if not fl:
            continue
        tt = np.tile(t, len(fl))
        ff = np.repeat(np.array(fl), len(t))
        flux = spec.flux(survey.passbands, tt, ff, st, p_i).reshape(len(fl), len(t))
        for k, f in enumerate(fl):
            fmax = flux[k].max()
            peaks[f].append(31.4 - 2.5 * np.log10(fmax) if fmax > 0 else 99.0)
    return {f: float(np.quantile(v, q)) for f, v in peaks.items() if len(v) >= max(5, n // 10)}


def detectable(
    spec: ModelSpec,
    surveys: list[SurveySetup],
    depths: dict[str, dict[str, float]],
    z: float,
    cfg: dict,
    cosmo: FlatLambdaCDM,
    rng: np.random.Generator,
) -> bool:
    """Say whether the bright tail of a class is detectable at redshift ``z``.

    Parameters
    ----------
    spec : ModelSpec
    surveys : list of Survey
    depths : dict
        {survey name: {filter: 5-sigma depth}}, from :func:`survey_depths`.
    z : float
    cfg : dict
        Run configuration (``redshift.zmax_*`` settings).
    cosmo : astropy.cosmology.FLRW
    rng : numpy.random.Generator

    Returns
    -------
    bool
    """
    margin = cfg["redshift"].get("zmax_margin_mag", 0.5)
    for s in surveys:
        bright = _bright_peak_mags(spec, s, z, cfg, cosmo, rng)
        for f, m in bright.items():
            if f in depths[s.name] and m < depths[s.name][f] + margin:
                return True
    return False


def estimate_zmax(
    spec: ModelSpec,
    surveys: list[SurveySetup],
    cfg: dict,
    cosmo: FlatLambdaCDM,
    seed: int = 0,
    cache_key: str | None = None,
) -> float:
    """The detectability limit z_max of a class (see the module description).

    Parameters
    ----------
    spec : ModelSpec
    surveys : list of Survey
        The trigger surveys.
    cfg : dict
        Run configuration.
    cosmo : astropy.cosmology.FLRW
    seed : int, default 0
    cache_key : str, optional
        Results are cached in ``data/derived/zmax_table.json`` under this key.

    Returns
    -------
    float
        Between ``redshift.min`` + 0.01 and ``redshift.max``.
    """
    zlo_cfg, zhi_cfg = cfg["redshift"]["min"], cfg["redshift"]["max"]
    cache_file = DATA_DIR / "derived" / "zmax_table.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    if cache_key and cache_key in cache:
        return cache[cache_key]
    rng = np.random.default_rng(seed)
    depths = {s.name: survey_depths(s) for s in surveys}
    grid = [
        z
        for z in [0.02, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0]
        if z <= zhi_cfg
    ]
    last_ok, first_bad = None, None
    for z in grid:
        if detectable(spec, surveys, depths, z, cfg, cosmo, rng):
            last_ok = z
        else:
            first_bad = z
            break
    if last_ok is None:
        zmax = grid[0]
    elif first_bad is None:
        zmax = zhi_cfg
    else:
        lo, hi = last_ok, first_bad
        for _ in range(4):
            mid = 0.5 * (lo + hi)
            if detectable(spec, surveys, depths, mid, cfg, cosmo, rng):
                lo = mid
            else:
                hi = mid
        zmax = hi  # conservative: include the first undetectable bisection point
    zmax = float(min(max(zmax, zlo_cfg + 0.01), zhi_cfg))
    if cache_key:
        cache[cache_key] = zmax
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps(cache, indent=1, sort_keys=True))
    logger.info(f"{spec.name}: z_max = {zmax:.3f}")
    return zmax
