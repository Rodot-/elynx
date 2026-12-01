"""Build LightCurveLynx models and per-object parameter populations from class configs.

Every class config (``configs/classes/<NAME>.yaml``) has a ``model`` block whose ``kind``
selects one of the builders below.  A builder returns a :class:`ModelSpec` that knows how
to (a) evaluate fluxes (the LightCurveLynx model) and (b) draw the class-specific
per-object parameters (``sample``).  Position, time, redshift, distance and dust are
drawn by the simulation driver and passed to the model in the same way.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from lightcurvelynx.effects.extinction import ExtinctionEffect

LABEL = "src"


@dataclass
class ModelSpec:
    name: str
    model: object
    sample: Callable  # (n, z, rng) -> dict[str, np.ndarray]
    wave_range: Callable  # (params: dict for ONE object) -> (min, max) rest-frame Angstrom
    window_rest: tuple  # (before, after) rest-frame days relative to t0
    meta: dict = field(default_factory=dict)
    param_names: list = field(default_factory=list)  # class-specific SIM_ parameters to record


def asym_gauss(rng, n, peak, sigma_minus, sigma_plus, lo=-np.inf, hi=np.inf):
    """Draw from an asymmetric Gaussian (SNANA-style), truncated to [lo, hi]."""
    out = np.empty(n)
    filled = 0
    while filled < n:
        m = 2 * (n - filled) + 10
        side = rng.uniform(size=m) < sigma_minus / (sigma_minus + sigma_plus)
        x = np.abs(rng.normal(size=m))
        v = np.where(side, peak - x * sigma_minus, peak + x * sigma_plus)
        v = v[(v >= lo) & (v <= hi)]
        take = min(len(v), n - filled)
        out[filled : filled + take] = v[:take]
        filled += take
    return out


def _time_extrapolation(cfg: dict):
    """(before, after) extrapolation beyond the model's phase range.

    Default: zero flux before the first phase and a linear-in-magnitude decline after the
    last phase (``after_mag_per_day``, ~0.02-0.03 mag/day as in the ELAsTiCC late-time model).
    """
    from lightcurvelynx.utils.extrapolate import LinearDecayOnMag, ZeroPadding

    tcfg = cfg.get("time_extrapolation", {}) or {}
    rate = tcfg.get("after_mag_per_day", 0.025)
    after = LinearDecayOnMag(decay_rate=rate) if rate and rate > 0 else ZeroPadding()
    return (ZeroPadding(), after)


def _wave_extrapolation():
    """Zero flux outside the model's wavelength range (bands must still pass the
    ``min_band_coverage`` test, so this only affects passband wings)."""
    from lightcurvelynx.utils.extrapolate import ZeroPadding

    return (ZeroPadding(), ZeroPadding())


class ClippedExtinctionEffect(ExtinctionEffect):
    """ExtinctionEffect that tolerates wavelengths outside the dust law's validity range.

    LightCurveLynx evaluates SEDs on the union wavelength grid of a whole PassbandGroup,
    so at high redshift rest-frame wavelengths can fall below 1000 A (outside CCM89/F99).
    The extinction curve is evaluated at wavelengths clipped to [wave_min, wave_max] (i.e.
    held constant beyond the edges).  Bands whose rest-frame coverage is outside the model
    range are excluded elsewhere, so this only affects unused wavelengths and band wings.
    """

    def __init__(self, *args, wave_min=1000.5, wave_max=33000.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.wave_min, self.wave_max = wave_min, wave_max

    def apply(self, flux_density, times=None, wavelengths=None, ebv=None, **kwargs):
        if self.ebv_param_name != "ebv":
            ebv = kwargs.pop(self.ebv_param_name, None)
        if ebv is None:
            raise ValueError(f"Invalid value for parameter {self.ebv_param_name}: {ebv}")
        if ebv == 0:
            return flux_density
        w = np.clip(np.asarray(wavelengths, float), self.wave_min, self.wave_max)
        factor = self._extinction_wrapper.apply(np.ones((1, len(w))), wavelengths=w, ebv=ebv)
        return flux_density * factor


def _add_dust_effects(model, host_dust: dict | None):
    model.add_effect(
        ClippedExtinctionEffect("F99", ebv=0.0, frame="observer", r_v=3.1, backend="dust_extinction", ebv_param_name="mwebv")
    )
    if host_dust:
        model.add_effect(
            ClippedExtinctionEffect(
                "CCM89",
                ebv=0.0,
                frame="rest",
                r_v=float(host_dust.get("rv", 3.1)),
                backend="dust_extinction",
                ebv_param_name="host_ebv",
            )
        )


def sample_host_av(rng, n, tau=0.0, sigma=0.0, ratio=0.0, av_min=0.0, av_max=3.0, wv07=False):
    """Draw host A_V from the SNANA distribution  P(A_V) ~ exp(-A_V/tau) + ratio * exp(-A_V^2 / 2 sigma^2).

    ``wv07=True`` uses the Wood-Vasey et al. (2007) parameters adopted by SNANA's
    ``GENAV_WV07`` option (tau = 0.334, sigma = 0.1, ratio = 3.0; approximation).
    """
    if wv07:
        tau, sigma, ratio = 0.334, 0.1, 3.0
    if tau <= 0 and sigma <= 0:
        return np.zeros(n)
    av = np.linspace(av_min, av_max, 3001)
    pdf = np.zeros_like(av)
    if tau > 0:
        pdf += np.exp(-av / tau)
    if sigma > 0:
        pdf += ratio * np.exp(-0.5 * (av / sigma) ** 2)
    cdf = np.cumsum(pdf)
    cdf /= cdf[-1]
    return np.interp(rng.uniform(size=n), cdf, av)


def _host_dust_sampler(cfg):
    """Return (draw(n, rng) -> E(B-V), host_dust_cfg or None)."""
    hd = cfg.get("host_dust") or None
    if not hd:
        return (lambda n, rng: np.zeros(n)), None
    rv = float(hd.get("rv", 3.1))
    kw = {k: hd[k] for k in ("tau", "sigma", "ratio", "av_min", "av_max", "wv07") if k in hd}

    def draw(n, rng):
        return sample_host_av(rng, n, **kw) / rv

    return draw, hd


# --------------------------------------------------------------------------- SALT3
def build_salt3(cfg: dict) -> ModelSpec:
    from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel

    mcfg = cfg["model"]
    source = mcfg.get("source", "salt3-nir")
    model = SncosmoWrapperModel(
        source,
        t0=0.0,
        x0=1e-5,
        x1=0.0,
        c=0.0,
        ra=0.0,
        dec=0.0,
        redshift=0.1,
        node_label=LABEL,
        time_extrapolation=_time_extrapolation(cfg),
        wave_extrapolation=_wave_extrapolation(),
    )
    _add_dust_effects(model, host_dust=None)
    mb_abs = mcfg.get("MB", -19.365)
    alpha, beta = mcfg.get("alpha", 0.14), mcfg.get("beta", 3.1)
    sig_int = mcfg.get("sigma_int", 0.1)
    x1c, cc = mcfg["x1"], mcfg["c"]
    wmin, wmax = model.source.minwave(), model.source.maxwave()

    def sample(n, z, rng, distmod):
        x1 = asym_gauss(rng, n, x1c["peak"], x1c["sigma_minus"], x1c["sigma_plus"], *x1c.get("range", [-3, 3]))
        c = asym_gauss(rng, n, cc["peak"], cc["sigma_minus"], cc["sigma_plus"], *cc.get("range", [-0.3, 0.5]))
        dm_int = rng.normal(0.0, sig_int, n)
        mb = mb_abs + distmod - alpha * x1 + beta * c + dm_int
        x0 = 10 ** (-0.4 * (mb - 10.635))
        return {"x1": x1, "c": c, "x0": x0, "mB": mb, "dM_int": dm_int}

    return ModelSpec(
        name=cfg["name"],
        model=model,
        sample=sample,
        wave_range=lambda p: (wmin, wmax),
        window_rest=tuple(cfg.get("window_rest", [-30, 120])),
        param_names=["x1", "c", "x0", "mB", "dM_int"],
        meta={"source": source},
    )


# --------------------------------------------------------------------------- template libraries
def build_library(cfg: dict) -> ModelSpec:
    from elynx.models.templates import ScaledTemplateModel, load_library

    mcfg = cfg["model"]
    lib = load_library(mcfg["path"], kind=mcfg["kind"])
    params = lib.params
    keep = np.ones(len(lib), bool)
    if mcfg.get("subtypes") and "subtype" in params:
        keep = params["subtype"].isin(mcfg["subtypes"]).to_numpy()
    if mcfg.get("max_peak_absmag") is not None:  # drop non-physical / extremely faint templates
        keep &= lib.peak_absmag_b < mcfg["max_peak_absmag"]
    weights = keep.astype(float)
    for par, wcfg in (mcfg.get("weights") or {}).items():
        # Gaussian weights on a SIMSED parameter (SNANA SIMSED_PARAM / GENPEAK / GENSIGMA / GENRANGE)
        x = params[par].to_numpy(float)
        weights *= np.exp(-0.5 * ((x - wcfg["mean"]) / wcfg["sigma"]) ** 2)
        if "range" in wcfg:
            weights *= (x >= wcfg["range"][0]) & (x <= wcfg["range"][1])
    non1a = mcfg.get("non1a_offsets") or {}
    magoff = np.zeros(len(lib))
    magsmear = np.zeros(len(lib))
    if non1a:
        # SNANA NON1A keys: per-template MAGOFF, MAGSMEAR (and WGT)
        dflt = non1a.get("default", [0.0, 0.0])
        by_idx = {int(k): v for k, v in (non1a.get("by_index") or {}).items()}
        only_listed = non1a.get("only_listed", False)
        for j, idx_val in enumerate(params["index"].to_numpy()):
            if only_listed and int(idx_val) not in by_idx:
                weights[j] = 0.0
                continue
            v = by_idx.get(int(idx_val), dflt)
            magoff[j], magsmear[j] = v[0], v[1]
            if len(v) > 2:
                weights[j] *= v[2]
    if weights.sum() <= 0:
        raise ValueError(f"No usable templates in {mcfg['path']}")
    weights /= weights.sum()

    model = ScaledTemplateModel(
        lib,
        t0=0.0,
        ra=0.0,
        dec=0.0,
        redshift=0.1,
        distance=1e7,
        node_label=LABEL,
        time_extrapolation=_time_extrapolation(cfg),
        wave_extrapolation=_wave_extrapolation(),
    )
    hd_draw, hd_cfg = _host_dust_sampler(cfg)
    has_hd = hd_cfg is not None
    _add_dust_effects(model, host_dust=hd_cfg)

    norm = mcfg.get("normalize")  # {mean, sigma} on peak rest-frame Bessell-B AB abs mag
    smear = mcfg.get("mag_smear", 0.0)
    subtype_norm = mcfg.get("normalize_by_subtype") or {}

    def sample(n, z, rng, distmod):
        idx = rng.choice(len(lib), size=n, p=weights)
        offset = np.zeros(n)
        target = np.full(n, np.nan)
        if norm or subtype_norm:
            for i, k in enumerate(idx):
                ncfg = subtype_norm.get(params["subtype"].iloc[k], norm) if subtype_norm else norm
                target[i] = rng.normal(ncfg["mean"], ncfg["sigma"])
            offset = target - lib.peak_absmag_b[idx]
        if non1a:
            offset = offset + magoff[idx] + rng.normal(0, 1, n) * magsmear[idx]
        if smear > 0:
            offset = offset + rng.normal(0, smear, n)
        out = {"selected_template": idx, "mag_offset": offset, "peak_absmag_B": lib.peak_absmag_b[idx] + offset}
        for par in num_params:  # record the template's physical parameters (SIM_<par>)
            out[par] = params[par].to_numpy(float)[idx]
        if has_hd:
            out["host_ebv"] = hd_draw(n, rng)
        return out

    wranges = np.array([[w[0], w[-1]] for w in lib.waves])
    num_params = [c for c in params.columns if c not in ("file", "subtype") and np.issubdtype(params[c].dtype, np.number)]

    return ModelSpec(
        name=cfg["name"],
        model=model,
        sample=sample,
        wave_range=lambda p: tuple(wranges[int(p["selected_template"])]),
        window_rest=tuple(cfg.get("window_rest", [-30, 150])),
        param_names=["selected_template", "mag_offset", "peak_absmag_B"] + (["host_ebv"] if has_hd else []) + num_params,
        meta={
            "library": lib.name,
            "n_templates": int((weights > 0).sum()),
            "template_files": params["file"].tolist(),
            "template_params": params,
            "peak_phase_b": lib.peak_phase_b,
        },
    )


_BUILDERS = {"salt3": build_salt3, "simsed": build_library, "non1a": build_library}


def build_model(class_cfg: dict) -> ModelSpec:
    kind = class_cfg["model"]["kind"]
    if kind not in _BUILDERS:
        raise ValueError(f"Unknown model kind '{kind}'. Known: {list(_BUILDERS)}")
    return _BUILDERS[kind](class_cfg)
