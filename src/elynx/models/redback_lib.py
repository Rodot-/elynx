"""SED template libraries computed with redback.

Optional dependencies: ``redback`` and ``afterglowpy``. ``model.priors`` gives one
distribution per redback parameter; ``model.n_templates`` parameter sets are drawn (seeded,
so a library is reproducible), evaluated in the rest frame at 10 pc and cached in
``data/derived/sedcache``. The result is an ordinary :class:`TemplateLibrary`, so host dust,
host galaxies, ``mag_smear`` and ``elynx add-survey`` work as for every other library.
"""

from __future__ import annotations

import hashlib
import json
import logging
from importlib.metadata import version
from typing import Any

import numpy as np
import pandas as pd

from elynx import DATA_DIR
from elynx.models.templates import TemplateLibrary

logger = logging.getLogger(__name__)
_C_AA_S = 2.99792458e18
_CACHE_VERSION = 1


class _TenParsec:
    """Minimal cosmology stand-in: every source is at 10 pc."""

    def luminosity_distance(self, z: Any) -> Any:
        from astropy import units as u

        return 10.0 * u.pc


def draw_prior(p: float | dict, n: int, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` values from a prior.

    ``p`` is a number (fixed), ``{uniform|loguniform|cosuniform: [lo, hi]}`` or
    ``{normal|lognormal: {mean|median, sigma|sigma_dex, range}}``. ``cosuniform`` is an
    isotropic angle [rad].

    Parameters
    ----------
    p : float or dict
        The prior, as above.
    n : int
        Number of values.
    rng : numpy.random.Generator
        Random number generator.

    Returns
    -------
    numpy.ndarray
    """
    if isinstance(p, (int, float)):
        return np.full(n, float(p))
    kind, v = next(iter(p.items()))
    if kind == "uniform":
        return rng.uniform(v[0], v[1], n)
    if kind == "loguniform":
        return np.exp(rng.uniform(np.log(v[0]), np.log(v[1]), n))
    if kind == "cosuniform":
        return np.arccos(rng.uniform(np.cos(v[1]), np.cos(v[0]), n))
    if kind == "normal":
        return np.clip(rng.normal(v["mean"], v["sigma"], n), *v.get("range", [-np.inf, np.inf]))
    if kind == "lognormal":
        return np.clip(
            v["median"] * 10 ** rng.normal(0, v["sigma_dex"], n), *v.get("range", [0, np.inf])
        )
    raise ValueError(f"Unknown prior '{kind}'")


def _evaluate(
    func: Any,
    name: str,
    pars: dict,
    phases: np.ndarray,
    waves: np.ndarray,
    fixed: dict,
) -> np.ndarray:
    """Rest-frame F_lambda(phase, wave) at 10 pc [erg/s/cm2/A]."""
    kw = {**pars, **fixed, "redshift": 0.0, "cosmology": _TenParsec()}
    if name == "tophat":  # monochromatic flux density [mJy]
        t, nu = np.meshgrid(phases, _C_AA_S / waves, indexing="ij")
        fnu = np.asarray(
            func(t.ravel(), frequency=nu.ravel(), output_format="flux_density", **kw), float
        )
        return fnu.reshape(t.shape) * 1e-26 * _C_AA_S / waves**2
    out = func(phases, output_format="spectra", lambda_array=waves, **kw)
    spec = np.asarray(getattr(out.spectra, "value", out.spectra), float)
    tt = np.asarray(out.time, float)
    res = np.empty((len(phases), len(waves)))
    for j in range(len(waves)):
        res[:, j] = np.interp(phases, tt, spec[:, j], left=0.0)
    return res


def library_from_redback(mcfg: dict, name: str, use_cache: bool = True) -> TemplateLibrary:
    """Compute a template library with a redback model (cached in ``data/derived/sedcache``).

    Parameters
    ----------
    mcfg : dict
        The class's ``model`` section (redback model name, priors, grids).
    name : str
        Class name, used for the cache file.
    use_cache : bool, default True

    Returns
    -------
    TemplateLibrary
    """
    blob = json.dumps([_CACHE_VERSION, version("redback"), mcfg], sort_keys=True, default=str)
    cache = (
        DATA_DIR
        / "derived"
        / "sedcache"
        / f"redback_{name}_{hashlib.md5(blob.encode()).hexdigest()[:10]}.npz"
    )
    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        ph, wv, fl = z["phases"], z["waves"], z["fluxes"]
        params = pd.DataFrame({k[4:]: z[k] for k in z.files if k.startswith("par_")})
    else:
        ph, wv, fl, params = _build(mcfg, name)
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".tmp.npz")
            arrays: dict[str, Any] = {"phases": ph, "waves": wv, "fluxes": fl}
            arrays.update({f"par_{c}": params[c].to_numpy() for c in params})
            np.savez_compressed(tmp, **arrays)
            tmp.replace(cache)
    params = params.copy()
    params.insert(0, "file", [f"{mcfg['redback_model']}:{i}" for i in range(len(params))])
    lib = TemplateLibrary(
        name, [ph] * len(fl), [wv] * len(fl), [f.astype(float) for f in fl], params, 1.0
    )
    lib.raw_flux_scale = 1.0
    lib.compute_peak_absmag()
    return lib


def _build(mcfg: dict, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    from lightcurvelynx.models.redback_models import try_import_redback

    redback = try_import_redback()
    rname = mcfg["redback_model"]
    func = redback.model_library.all_models_dict[rname]
    n = int(mcfg.get("n_templates", 300))
    rng = np.random.default_rng(int(mcfg.get("seed", 1)))
    lo, hi = mcfg.get("phase_range", [0.1, 300.0])
    ph = np.geomspace(lo, hi, int(mcfg.get("n_phases", 120)))
    wlo, whi = mcfg.get("wave_range", [1000.0, 26000.0])
    wv = np.geomspace(wlo, whi, int(mcfg.get("n_waves", 160)))
    bright, faint = mcfg.get("peak_absmag_range", [-99.0, 99.0])  # accepted peak M_B
    uv = mcfg.get("uv_cutoff")
    fl: list[np.ndarray] = []
    rows: list[dict] = []
    tried, bad = 0, 0
    while len(fl) < n:
        if tried >= 100 * n:
            raise RuntimeError(
                f"{name}: only {len(fl)}/{n} redback templates accepted after {tried} draws"
            )
        tried += 1
        pars = {k: float(draw_prior(p, 1, rng)[0]) for k, p in mcfg["priors"].items()}
        try:
            f = _evaluate(func, rname, pars, ph, wv, mcfg.get("fixed", {}) or {})
        except (ValueError, FloatingPointError, ZeroDivisionError, RuntimeError) as err:
            logger.debug("%s: %s", name, err)
            bad += 1
            continue
        if not np.all(np.isfinite(f)) or f.max() <= 0:
            bad += 1
            continue
        if uv:  # UV line blanketing: F *= (wave / cutoff)^index below the cutoff wavelength
            f = f * np.minimum(wv / float(uv["wavelength"]), 1.0) ** float(uv.get("index", 1.0))
        f = np.clip(f, 0.0, None).astype(np.float32)
        one = TemplateLibrary(name, [ph], [wv], [f.astype(float)], pd.DataFrame([pars]), 1.0)
        one.compute_peak_absmag()
        assert one.peak_absmag_b is not None  # set by compute_peak_absmag
        if not bright <= one.peak_absmag_b[0] <= faint:
            continue
        fl.append(f)
        rows.append(pars)
    logger.info("%s: %d templates from %d draws (%d failed evaluations)", name, n, tried, bad)
    return ph, wv, np.array(fl), pd.DataFrame(rows)
