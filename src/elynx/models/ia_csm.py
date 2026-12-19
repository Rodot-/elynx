"""SN Ia-CSM templates: a normal SN Ia plus the light of ejecta hitting circumstellar gas.

SNe Ia-CSM show a diluted SN Ia spectrum with SN IIn-like emission on top (Silverman et al. 2013;
Sharma et al. 2023). Each template is the sum of

* a SALT3 SN Ia (``model.ia``: x1, c and peak M_B drawn as for normal SNe Ia), continued after the
  end of the SALT3 model with a fixed decline (``tail_mag_per_day``), and
* one template of an interaction library (``model.csm.path``, default the MOSFiT SN IIn library of
  PLAsTiCC/ELAsTiCC), scaled to a drawn peak magnitude and started near the SN Ia explosion.

``model.csm.select`` keeps only interaction templates whose rest-frame r-band decline from peak to
+100 days (``decline_100d``, mag) and time above 20% of peak flux (``duration_20``, days) lie in
the given ranges. Templates are evaluated at 10 pc in the rest frame, on the wavelengths both parts
cover, and cached in ``data/derived/sedcache`` (seeded, so a library is reproducible). The result
is an ordinary :class:`~elynx.models.templates.TemplateLibrary`.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

import numpy as np
import pandas as pd
import sncosmo

from elynx import DATA_DIR
from elynx.models.redback_lib import draw_prior
from elynx.models.templates import TemplateLibrary, load_library

_CACHE_VERSION = 1


def shape_stats(phases: np.ndarray, waves: np.ndarray, flux: np.ndarray) -> tuple[float, float]:
    """Rest-frame SDSS r decline from peak to +100 days [mag] and time above 20% of peak [days].

    Parameters
    ----------
    phases : numpy.ndarray
        Rest-frame days.
    waves : numpy.ndarray
        Wavelengths [Angstrom].
    flux : numpy.ndarray
        F_lambda on the (phase, wave) grid.

    Returns
    -------
    tuple of float
        (decline_100d, duration_20); the decline is ``inf`` when the light curve ends before +100
        d.
    """
    band = sncosmo.get_bandpass("sdssr")
    trans = np.interp(waves, band.wave, band.trans, left=0.0, right=0.0)
    lc = np.trapezoid(flux * trans * waves, waves, axis=1)
    k = int(np.argmax(lc))
    if lc[k] <= 0:
        return float("inf"), 0.0
    t100 = phases[k] + 100.0
    dec = (
        float(2.5 * np.log10(lc[k] / max(np.interp(t100, phases, lc), 1e-300)))
        if t100 <= phases[-1]
        else float("inf")
    )
    above = phases[lc >= 0.2 * lc[k]]
    return dec, float(above[-1] - above[0])


def _ia_flux(src: Any, phases: np.ndarray, waves: np.ndarray, tail: float) -> np.ndarray:
    """SALT3 flux on the grid; zero before the model starts, a fixed decline after it ends."""
    lo, hi = src.minphase(), src.maxphase()
    inside = np.clip(phases, lo, hi)
    f = np.asarray(src.flux(inside, waves), float)
    after = phases > hi
    f[after] *= 10 ** (-0.4 * tail * (phases[after] - hi))[:, None]
    f[phases < lo] = 0.0
    return np.clip(f, 0.0, None)


def _build(mcfg: dict, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    ia, csm = mcfg.get("ia", {}), mcfg["csm"]
    rng = np.random.default_rng(int(mcfg.get("seed", 1)))
    n = int(mcfg.get("n_templates", 300))
    lo, hi = map(float, mcfg.get("phase_range", [-20.0, 600.0]))
    phases = np.unique(
        np.concatenate([np.arange(lo, min(hi, 60.0), 1.0), np.arange(60.0, hi + 1, 5.0)])
    )

    # interaction library, cut to the selected shapes
    lib = load_library(csm["path"], csm.get("library_kind", "simsed"))
    sel = csm.get("select", {})
    d_lo, d_hi = sel.get("decline_100d", [-np.inf, np.inf])
    u_lo, u_hi = sel.get("duration_20", [0.0, np.inf])
    keep = []
    for k in range(len(lib)):
        dec, dur = shape_stats(lib.phases[k], lib.waves[k], lib.fluxes[k])
        if d_lo <= dec <= d_hi and u_lo <= dur <= u_hi:
            keep.append(k)
    if not keep:
        raise ValueError(f"{name}: no interaction template passes model.csm.select {sel}")
    assert lib.peak_absmag_b is not None

    src = sncosmo.get_source(ia.get("source", "salt3-nir"))
    w_lo = max(float(src.minwave()), max(float(lib.waves[k][0]) for k in keep))
    w_hi = min(float(src.maxwave()), min(float(lib.waves[k][-1]) for k in keep))
    w_lo, w_hi = (
        max(w_lo, mcfg.get("wave_range", [0, np.inf])[0]),
        min(w_hi, mcfg.get("wave_range", [0, np.inf])[1]),
    )
    waves = np.geomspace(w_lo, w_hi, int(mcfg.get("n_waves", 200)))
    bright, faint = mcfg.get("peak_absmag_range", [-99.0, 99.0])  # accepted peak M_B of the sum
    tail = float(ia.get("tail_mag_per_day", 0.015))

    fl: list[np.ndarray] = []
    rows: list[dict] = []
    tried = 0
    while len(fl) < n:
        if tried >= 100 * n:
            raise RuntimeError(
                f"{name}: only {len(fl)}/{n} templates accepted after {tried} draws"
            )
        tried += 1
        x1 = float(draw_prior(ia.get("x1", 0.0), 1, rng)[0])
        c = float(draw_prior(ia.get("c", 0.0), 1, rng)[0])
        m_ia = float(draw_prior(ia.get("peak_absmag", -19.365), 1, rng)[0])
        k = int(keep[rng.integers(len(keep))])
        m_csm = float(draw_prior(csm["peak_absmag"], 1, rng)[0])
        t_csm = float(draw_prior(csm.get("start_days", -18.0), 1, rng)[0])
        # SN Ia scaled to its peak M_B (rest-frame Bessell B, AB) at phase 0
        src.set(x0=1.0, x1=x1, c=c)
        x0 = 10 ** (-0.4 * (m_ia - float(src.bandmag("bessellb", "ab", 0.0))))
        src.set(x0=x0)
        f_ia = _ia_flux(src, phases, waves, tail)
        # interaction: template phase 0 (its explosion) at ``t_csm`` days, scaled to peak M_B
        s = 10 ** (-0.4 * (m_csm - float(lib.peak_absmag_b[k])))
        ph_k, wv_k, fl_k = lib.phases[k], lib.waves[k], lib.fluxes[k]
        on_w = np.array([np.interp(waves, wv_k, row, left=0.0, right=0.0) for row in fl_k])
        t = phases - t_csm
        f_csm = np.empty_like(f_ia)
        for j in range(len(waves)):
            f_csm[:, j] = np.interp(t, ph_k, on_w[:, j], left=0.0, right=0.0)
        f = f_ia + s * f_csm
        one = TemplateLibrary(name, [phases], [waves], [f], pd.DataFrame([{}]), 1.0)
        one.compute_peak_absmag()
        assert one.peak_absmag_b is not None
        if not bright <= one.peak_absmag_b[0] <= faint:
            continue
        fl.append(f.astype(np.float32))
        rows.append(
            {
                "x1": x1,
                "c": c,
                "MB_ia": m_ia,
                "csm_template": int(lib.params["index"].iloc[k]) if "index" in lib.params else k,
                "MB_csm": m_csm,
                "csm_start": t_csm,
            }
        )
    return phases, waves, np.array(fl), pd.DataFrame(rows)


def library_from_ia_csm(mcfg: dict, name: str, use_cache: bool = True) -> TemplateLibrary:
    """Compute (or read from the cache) an SN Ia-CSM template library.

    Parameters
    ----------
    mcfg : dict
        The class's ``model`` section.
    name : str
        Class name, used for the cache file.
    use_cache : bool, default True

    Returns
    -------
    TemplateLibrary
    """
    blob = json.dumps([_CACHE_VERSION, sncosmo.__version__, mcfg], sort_keys=True, default=str)
    cache = (
        DATA_DIR
        / "derived"
        / "sedcache"
        / f"iacsm_{name}_{hashlib.md5(blob.encode()).hexdigest()[:10]}.npz"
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
    params.insert(0, "file", [f"ia_csm:{i}" for i in range(len(params))])
    lib = TemplateLibrary(
        name, [ph] * len(fl), [wv] * len(fl), [f.astype(float) for f in fl], params, 1.0
    )
    lib.raw_flux_scale = 1.0
    lib.compute_peak_absmag()
    return lib
