"""Build LightCurveLynx models and per-object parameter populations from class configs.

Every class config (``configs/classes/<NAME>.yaml``) has a ``model`` block whose ``kind``
selects one of the builders below.  A builder returns a :class:`ModelSpec` that knows how
to (a) evaluate fluxes (the LightCurveLynx model) and (b) draw the class-specific
per-object parameters (``sample``).  Position, time, redshift, distance and dust are
drawn by the simulation driver and passed to the model in the same way.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, cast

import numpy as np
from astropy import units as u
from lightcurvelynx.effects.extinction import ExtinctionEffect

if TYPE_CHECKING:
    from typing import Any

    from elynx.models.templates import TemplateLibrary

LABEL = "src"


@dataclass
class ModelSpec:
    """A class's model, ready to simulate: what :func:`build_model` returns.

    Parameters
    ----------
    name : str
        Class name.
    model : object
        The LightCurveLynx model.
    sample : callable
        ``sample(n, z, rng, ...)`` draws the parameters of ``n`` objects.
    wave_range : callable
        ``wave_range(params)`` gives the rest-frame wavelength range [Angstrom] of one object.
    window_rest : tuple of float
        (before, after) rest-frame days around t0 that are simulated.
    meta : dict, default {}
        Facts about the model, written to the README.
    param_names : list of str, default []
        Class-specific parameters to record as ``SIM_*`` columns.
    lens : dict, optional
        Strong-lensing settings (unresolved multiple images).
    clip_negative : bool, default False
        Set negative band fluxes to zero (run setting ``negative_flux: zero``).
    sed_extension : dict, optional
        Red-tail settings when the run has ``sed_extension`` (see
        :mod:`elynx.models.sed_extension`); None: off.
    model_wave_range : callable, optional
        The model's own wavelength range when ``sed_extension`` widened ``wave_range``.
    """

    name: str
    model: Any  # a LightCurveLynx model
    sample: Callable  # (n, z, rng) -> dict[str, np.ndarray]
    wave_range: Callable  # (params: dict for ONE object) -> (min, max) rest-frame Angstrom
    window_rest: tuple  # (before, after) rest-frame days relative to t0
    meta: dict = field(default_factory=dict)
    param_names: list = field(default_factory=list)  # class-specific SIM_ parameters to record
    lens: dict | None = None  # strong-lensing configuration (unresolved multiple images)
    # set negative band fluxes to zero (run setting ``negative_flux: zero``)
    clip_negative: bool = False
    # run setting ``sed_extension``: red tail past the model's range (issue #32)
    sed_extension: dict | None = None
    model_wave_range: Callable | None = None

    def flux(
        self,
        passbands: Any,
        times: np.ndarray,
        filters: np.ndarray,
        state: Any,
        params: dict | None = None,
    ) -> np.ndarray:
        """Noiseless band fluxes.

        For lensed classes: the sum over images of ``mu_k * F(t - dt_k)`` (images unresolved, as
        for ground-based surveys).

        Parameters
        ----------
        passbands : PassbandGroup
        times : numpy.ndarray
            MJDs.
        filters : array-like of str
            Filter of each time.
        state : object
            The model's sampled state.
        params : dict, optional
            This object's parameters (needed for lensing).

        Returns
        -------
        numpy.ndarray
            nJy.
        """
        if not self.lens or params is None:
            return self._band_flux(passbands, times, filters, state)
        total = np.zeros(len(times))
        for k in range(int(params["lens_nimg"])):
            mu, dt = params[f"lens_mu{k + 1}"], params[f"lens_dt{k + 1}"]
            total += mu * self._band_flux(passbands, np.asarray(times) - dt, filters, state)
        return total

    def sed(
        self,
        times: np.ndarray,
        waves: np.ndarray,
        state: Any,
        params: dict | None = None,
    ) -> np.ndarray:
        """Noiseless observed spectrum (f_nu), with lensed images summed as in :meth:`flux`.

        Parameters
        ----------
        times : numpy.ndarray
            MJDs.
        waves : numpy.ndarray
            Observed wavelengths [Angstrom].
        state : object
            The model's sampled state.
        params : dict, optional
            This object's parameters (needed for lensing).

        Returns
        -------
        numpy.ndarray
            nJy, shape (len(times), len(waves)).
        """
        times, waves = np.asarray(times, float), np.asarray(waves, float)

        def one(t):
            return np.asarray(self.model.evaluate_sed(t, waves, state), float).reshape(
                len(t), len(waves)
            )

        if not self.lens or params is None:
            return one(times)
        total = np.zeros((len(times), len(waves)))
        for k in range(int(params["lens_nimg"])):
            mu, dt = params[f"lens_mu{k + 1}"], params[f"lens_dt{k + 1}"]
            total += mu * one(times - dt)
        return total

    def _band_flux(self, passbands, times, filters, state):
        flux = self.model.evaluate_bandfluxes(passbands, times, filters, state)
        return np.clip(flux, 0.0, None) if self.clip_negative else flux


def _salt_param(
    rng: np.random.Generator, n: int, spec: dict, default_range: tuple[float, float]
) -> np.ndarray:
    """Draw a SALT x1 or c value per object.

    Parameters
    ----------
    rng : numpy.random.Generator
    n : int
        Number of values.
    spec : dict
        ``{uniform: [lo, hi]}``, or an asymmetric Gaussian ``{peak, sigma_minus, sigma_plus,
        range}``.
    default_range : tuple of float
        Range of the Gaussian when ``spec`` has none.

    Returns
    -------
    numpy.ndarray
    """
    if "uniform" in spec:
        lo, hi = map(float, spec["uniform"])
        return rng.uniform(lo, hi, n)
    return asym_gauss(
        rng,
        n,
        spec["peak"],
        spec["sigma_minus"],
        spec["sigma_plus"],
        *spec.get("range", default_range),
    )


def asym_gauss(
    rng: np.random.Generator,
    n: int,
    peak: float,
    sigma_minus: float,
    sigma_plus: float,
    lo: float = -np.inf,
    hi: float = np.inf,
) -> np.ndarray:
    """Draw from an asymmetric Gaussian (SNANA-style), truncated to [lo, hi].

    Parameters
    ----------
    rng : numpy.random.Generator
    n : int
    peak : float
    sigma_minus, sigma_plus : float
        Widths below and above the peak.
    lo, hi : float, default -inf, inf

    Returns
    -------
    numpy.ndarray
    """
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
    ``before_mag_per_day`` (optional, default 0 = zero padding) instead fades the flux
    linearly in magnitude *backwards* from the first phase, i.e. a smooth pre-phase rise.
    """
    from lightcurvelynx.utils.extrapolate import LinearDecayOnMag, ZeroPadding

    tcfg = cfg.get("time_extrapolation", {}) or {}
    rate = tcfg.get("after_mag_per_day", 0.025)
    after = LinearDecayOnMag(decay_rate=rate) if rate and rate > 0 else ZeroPadding()
    brate = tcfg.get("before_mag_per_day", 0.0)
    before = LinearDecayOnMag(decay_rate=brate) if brate and brate > 0 else ZeroPadding()
    return (before, after)


def _wave_extrapolation():
    """Zero flux outside the model's wavelength range.

    Bands must still pass the ``min_band_coverage`` test, so this only affects passband wings.
    """
    from lightcurvelynx.utils.extrapolate import ZeroPadding

    return (ZeroPadding(), ZeroPadding())


class ClippedExtinctionEffect(ExtinctionEffect):
    """An extinction effect that tolerates wavelengths outside the dust law's range.

    LightCurveLynx evaluates SEDs on the union wavelength grid of a whole PassbandGroup, so at
    high redshift rest-frame wavelengths can fall below 1000 A (outside CCM89/F99). The
    extinction curve is evaluated at wavelengths clipped to [wave_min, wave_max] (held constant
    beyond the edges). Bands whose rest-frame coverage is outside the model range are excluded
    elsewhere, so this only affects unused wavelengths and band wings.

    Parameters
    ----------
    *args, **kwargs
        As for LightCurveLynx's ``ExtinctionEffect``.
    wave_min, wave_max : float, default 1000.5, 33000.0
        Clip range [Angstrom].
    rv_param_name : str, optional
        Name of a per-object R_V parameter. When given, each object's dust curve uses its own
        R_V (same dust law); otherwise R_V is the fixed ``r_v``.
    """

    def __init__(
        self,
        *args: Any,
        wave_min: float = 1000.5,
        wave_max: float = 33000.0,
        rv_param_name: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(*args, **kwargs)
        self.wave_min, self.wave_max = wave_min, wave_max
        self._curve_cache: dict[bytes, np.ndarray] = {}
        self.rv_param_name = rv_param_name
        if rv_param_name:
            self.add_effect_parameter(rv_param_name, float(self.r_v))

    def apply(
        self,
        flux_density: np.ndarray,
        times: np.ndarray | None = None,
        wavelengths: np.ndarray | None = None,
        ebv: float | None = None,
        **kwargs: Any,
    ) -> np.ndarray:
        """Apply the extinction to a flux density.

        Parameters
        ----------
        flux_density : numpy.ndarray
        times : numpy.ndarray, optional
        wavelengths : numpy.ndarray
            Angstrom.
        ebv : float
            E(B-V); 0 leaves the flux unchanged.
        **kwargs
            May hold the E(B-V) under the effect's parameter name.

        Returns
        -------
        numpy.ndarray

        Raises
        ------
        ValueError
            If no E(B-V) is given.
        """
        if self.ebv_param_name != "ebv":
            ebv = kwargs.pop(self.ebv_param_name, None)
        if ebv is None:
            raise ValueError(f"Invalid value for parameter {self.ebv_param_name}: {ebv}")
        rv = kwargs.pop(self.rv_param_name, None) if self.rv_param_name else None
        if ebv == 0:
            return flux_density
        w = np.clip(np.asarray(wavelengths, float), self.wave_min, self.wave_max)
        ext = getattr(self._extinction_wrapper, "ext_obj", None)
        if ext is not None and rv is not None and float(rv) != float(ext.Rv.value):
            # per-object R_V: the same law with this object's R_V (not cached across objects)
            ext = type(ext)(Rv=float(rv))
            return flux_density * np.power(10.0, -0.4 * ext(w * u.angstrom) * (ext.Rv * ebv))
        if ext is None:  # another backend: no cache
            factor = self._extinction_wrapper.apply(np.ones((1, len(w))), wavelengths=w, ebv=ebv)
            return flux_density * factor
        # The dust curve A(lambda)/A(V) depends only on the wavelengths (R_V is fixed), and the
        # same wavelength grid comes back for every object (Milky Way) or every call on one
        # object (host). Building the astropy model call each time took half the run time
        # (issue #41). The factor is dust_extinction's extinguish() formula, unchanged.
        key = w.tobytes()
        axav = self._curve_cache.get(key)
        if axav is None:
            axav = ext(w * u.angstrom)
            if len(self._curve_cache) >= 16:
                self._curve_cache.pop(next(iter(self._curve_cache)))
            self._curve_cache[key] = axav
        factor = np.power(10.0, -0.4 * axav * (ext.Rv * ebv))
        return flux_density * factor


def _add_dust_effects(model, host_dust: dict | None):
    model.add_effect(
        ClippedExtinctionEffect(
            "F99",
            ebv=0.0,
            frame="observer",
            r_v=3.1,
            backend="dust_extinction",
            ebv_param_name="mwebv",
        )
    )
    if host_dust:
        rv = host_dust.get("rv", 3.1)
        per_object = isinstance(rv, dict)
        model.add_effect(
            ClippedExtinctionEffect(
                "CCM89",
                ebv=0.0,
                frame="rest",
                r_v=float(rv["mean"]) if per_object else float(rv),
                backend="dust_extinction",
                ebv_param_name="host_ebv",
                rv_param_name="host_rv" if per_object else None,
            )
        )


def sample_host_av(
    rng: np.random.Generator,
    n: int,
    tau: float = 0.0,
    sigma: float = 0.0,
    ratio: float = 0.0,
    av_min: float = 0.0,
    av_max: float = 3.0,
    wv07: bool = False,
) -> np.ndarray:
    """Draw host A_V from the SNANA distribution.

    P(A_V) ~ exp(-A_V / tau) + ratio * exp(-A_V^2 / (2 sigma^2)).

    Parameters
    ----------
    rng : numpy.random.Generator
    n : int
    tau, sigma, ratio : float, default 0.0
    av_min, av_max : float, default 0.0, 3.0
    wv07 : bool, default False
        Use the Wood-Vasey et al. (2007) parameters adopted by SNANA's ``GENAV_WV07`` option
        (tau = 0.334, sigma = 0.1, ratio = 3.0; an approximation).

    Returns
    -------
    numpy.ndarray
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


CCM89_RV_RANGE = (2.0, 6.0)  # the R_V range of dust_extinction's CCM89


def sample_host_rv(rng: np.random.Generator, n: int, rv: dict) -> np.ndarray:
    """Draw a per-object R_V from a truncated normal.

    Parameters
    ----------
    rng : numpy.random.Generator
    n : int
    rv : dict
        ``mean`` and ``sigma``; optional ``min`` and ``max`` (default: the CCM89 range, 2 to 6,
        which they may not leave).

    Returns
    -------
    numpy.ndarray

    Raises
    ------
    ValueError
        If the limits are outside the CCM89 range or empty.
    """
    lo = float(rv.get("min", CCM89_RV_RANGE[0]))
    hi = float(rv.get("max", CCM89_RV_RANGE[1]))
    if lo < CCM89_RV_RANGE[0] or hi > CCM89_RV_RANGE[1] or lo >= hi:
        raise ValueError(f"host_dust.rv limits must lie within {CCM89_RV_RANGE}: {lo}, {hi}")
    mean, sig = float(rv["mean"]), float(rv["sigma"])
    out = rng.normal(mean, sig, n)
    bad = (out < lo) | (out > hi)
    while bad.any():  # redraw outside the limits (a truncated normal)
        out[bad] = rng.normal(mean, sig, int(bad.sum()))
        bad = (out < lo) | (out > hi)
    return out


def _host_dust_sampler(cfg):
    """Return (draw(n, rng) -> {"host_ebv": ..., ["host_rv": ...]}, host_dust_cfg or None).

    ``host_dust.rv`` is a number (one R_V for the class) or ``{mean, sigma, min, max}`` (one R_V
    per object, a truncated normal; stored as ``host_rv``).
    """
    hd = cfg.get("host_dust") or None
    if not hd:
        return (lambda n, rng: {"host_ebv": np.zeros(n)}), None
    rv_cfg = hd.get("rv", 3.1)
    kw = {k: hd[k] for k in ("tau", "sigma", "ratio", "av_min", "av_max", "wv07") if k in hd}

    def draw(n, rng):
        av = sample_host_av(rng, n, **kw)
        if isinstance(rv_cfg, dict):
            rv = sample_host_rv(rng, n, rv_cfg)
            return {"host_ebv": av / rv, "host_rv": rv}
        return {"host_ebv": av / float(rv_cfg)}

    return draw, hd


# --------------------------------------------------------------------------- SALT3
def build_salt3(cfg: dict) -> ModelSpec:
    """SALT3 (or SALT2) SN Ia model via sncosmo.

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.

    Returns
    -------
    ModelSpec
    """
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
        x1 = _salt_param(rng, n, x1c, (-3.0, 3.0))
        c = _salt_param(rng, n, cc, (-0.3, 0.5))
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
def luminosity_function_weights(lib: TemplateLibrary, lf: dict) -> np.ndarray:
    """Template weights that give peak magnitudes the luminosity function dN/dL ~ L^slope.

    ``lf`` holds ``band`` (sncosmo name, default ``sdssr``), ``slope`` (of dN/dL) and ``range``
    ([bright, faint] peak absolute magnitudes; templates outside get weight 0). The library's own
    spread of peak magnitudes is divided out (histogram in ``bin_mag`` bins, default 0.5 mag), so
    the weighted templates follow dN/dM ~ 10^(-0.4 (slope + 1) M).

    Parameters
    ----------
    lib : TemplateLibrary
    lf : dict
        The class's ``model.luminosity_function`` section.

    Returns
    -------
    numpy.ndarray
        One weight per template (not normalized).
    """
    mags, _ = lib.peak_absmag(lf.get("band", "sdssr"))
    bright, faint = (float(x) for x in lf["range"])
    width = float(lf.get("bin_mag", 0.5))
    edges = np.arange(bright, faint + width, width)
    inside = (mags >= bright) & (mags <= faint)
    counts, _ = np.histogram(mags[inside], bins=edges)
    idx = np.clip(np.searchsorted(edges, mags, side="right") - 1, 0, len(counts) - 1)
    with np.errstate(divide="ignore", invalid="ignore"):
        w = 10.0 ** (-0.4 * (float(lf["slope"]) + 1.0) * (mags - faint)) / counts[idx]
    return np.where(inside & np.isfinite(w), w, 0.0)


def build_library(cfg: dict, lib: TemplateLibrary | None = None) -> ModelSpec:
    """SNANA SED template library (SIMSED or NON1A); one template is drawn per object.

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.
    lib : TemplateLibrary, optional
        Use this library instead of loading ``model.path``.

    Returns
    -------
    ModelSpec
    """
    from elynx.models.templates import ScaledTemplateModel, load_library

    mcfg = cfg["model"]
    if lib is None:
        lib = load_library(mcfg["path"], kind=mcfg["kind"])
    params = lib.params
    keep = np.ones(len(lib), bool)
    if mcfg.get("subtypes") and "subtype" in params:
        keep = params["subtype"].isin(mcfg["subtypes"]).to_numpy()
    if mcfg.get("max_peak_absmag") is not None:  # drop non-physical / extremely faint templates
        keep &= lib.peak_absmag_b < mcfg["max_peak_absmag"]
    weights = keep.astype(float)
    for par, wcfg in (mcfg.get("weights") or {}).items():
        # Gaussian weights on a SIMSED parameter (SNANA SIMSED_PARAM / GENPEAK / GENSIGMA /
        # GENRANGE)
        x = params[par].to_numpy(float)
        weights *= np.exp(-0.5 * ((x - wcfg["mean"]) / wcfg["sigma"]) ** 2)
        if "range" in wcfg:
            weights *= (x >= wcfg["range"][0]) & (x <= wcfg["range"][1])
    lf = mcfg.get("luminosity_function")
    if lf:
        weights *= luminosity_function_weights(lib, lf)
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
        raise ValueError(f"No usable templates in {mcfg.get('path', lib.name)}")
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

    # Brightest allowed peak (rest-frame Bessell-B AB abs mag); brighter objects are drawn again.
    peak_max = mcfg.get("peak_absmag_max")

    def draw_templates(n, rng):
        idx = rng.choice(len(lib), size=n, p=weights)
        offset = np.zeros(n)
        target = np.full(n, np.nan)
        if norm or subtype_norm:
            for i, k in enumerate(idx):
                ncfg = subtype_norm.get(params["subtype"].iloc[k], norm) if subtype_norm else norm
                target[i] = rng.normal(ncfg["mean"], ncfg["sigma"])
            offset = target - cast(np.ndarray, lib.peak_absmag_b)[idx]
        if non1a:
            offset = offset + magoff[idx] + rng.normal(0, 1, n) * magsmear[idx]
        if smear > 0:
            offset = offset + rng.normal(0, smear, n)
        return idx, offset

    def sample(n, z, rng, distmod):
        idx, offset = draw_templates(n, rng)
        if peak_max is not None:
            peaks = cast(np.ndarray, lib.peak_absmag_b)
            for _ in range(1000):
                bad = np.flatnonzero(peaks[idx] + offset < float(peak_max))
                if bad.size == 0:
                    break
                idx[bad], offset[bad] = draw_templates(bad.size, rng)
            else:
                raise RuntimeError(f"{cfg['name']}: could not draw peaks fainter than {peak_max}")
        out = {
            "selected_template": idx,
            "mag_offset": offset,
            "peak_absmag_B": cast(np.ndarray, lib.peak_absmag_b)[idx] + offset,
        }
        for par in num_params:  # record the template's physical parameters (SIM_<par>)
            out[par] = params[par].to_numpy(float)[idx]
        if has_hd:
            out.update(hd_draw(n, rng))
        return out

    wranges = np.array([[w[0], w[-1]] for w in lib.waves])
    num_params = [
        c
        for c in params.columns
        if c not in ("file", "subtype") and np.issubdtype(params[c].dtype, np.number)  # type: ignore[arg-type]  # pandas-stubs gap
    ]

    return ModelSpec(
        name=cfg["name"],
        model=model,
        sample=sample,
        wave_range=lambda p: tuple(wranges[int(p["selected_template"])]),
        window_rest=tuple(cfg.get("window_rest", [-30, 150])),
        param_names=["selected_template", "mag_offset", "peak_absmag_B"]
        + (["host_ebv"] if has_hd else [])
        + num_params,
        meta={
            "library": lib.name,
            "n_templates": int((weights > 0).sum()),
            "template_files": params["file"].tolist(),
            "template_params": params,
            "peak_phase_b": lib.peak_phase_b,
        },
    )


# --------------------------------------------------------------------------- sncosmo template
# sources
def build_sncosmo_templates(cfg: dict) -> ModelSpec:
    """Any set of sncosmo ``TimeSeriesSource`` models, as a template library.

    For example Nugent, Hsiao, SNANA, s11 or v19. One template is drawn per object;
    ``weights``, ``normalize``, ``mag_smear`` and ``host_dust`` work as for SNANA libraries.

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.

    Returns
    -------
    ModelSpec
    """
    from elynx.models.templates import library_from_sncosmo

    mcfg = cfg["model"]
    lib = library_from_sncosmo(
        mcfg["sources"],
        name=cfg["name"],
        phase_range=mcfg.get("phase_range"),
        wave_range=mcfg.get("wave_range"),
    )
    spec = build_library(cfg, lib=lib)
    spec.meta["sncosmo_sources"] = list(mcfg["sources"])
    return spec


# --------------------------------------------------------------------------- redback
def build_redback(cfg: dict) -> ModelSpec:
    """Template library computed with a redback model (see :mod:`elynx.models.redback_lib`).

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.

    Returns
    -------
    ModelSpec
    """
    from elynx.models.redback_lib import library_from_redback

    spec = build_library(cfg, lib=library_from_redback(cfg["model"], cfg["name"]))
    spec.meta["redback_model"] = cfg["model"]["redback_model"]
    return spec


def build_ia_csm(cfg: dict) -> ModelSpec:
    """SN Ia-CSM template library: a SALT3 SN Ia plus an interaction template.

    See :mod:`elynx.models.ia_csm`.

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.

    Returns
    -------
    ModelSpec
    """
    from elynx.models.ia_csm import library_from_ia_csm

    spec = build_library(cfg, lib=library_from_ia_csm(cfg["model"], cfg["name"]))
    spec.meta["composite"] = "ia_csm"
    return spec


def build_lrn(cfg: dict) -> ModelSpec:
    """Luminous red nova template library (Matsumoto & Metzger 2022 shell model).

    See :mod:`elynx.models.lrn`.

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.

    Returns
    -------
    ModelSpec
    """
    from elynx.models.lrn import library_from_lrn

    return build_library(cfg, lib=library_from_lrn(cfg["model"], cfg["name"]))


# --------------------------------------------------------------------------- BayeSN
def build_bayesn(cfg: dict) -> ModelSpec:
    """BayeSN SN Ia SED model (Mandel et al. 2022, M20 training) via LightCurveLynx.

    Per object: ``theta`` ~ N(0, 1), host ``Av`` ~ Exp(tau_A) (truncated), fixed ``Rv``, and the
    amplitude set from ``M_B`` ~ N(MB, sigma_int) (rest-frame Bessell-B AB peak at theta=0,
    Av=0), calibrated numerically against the model itself.

    ``model.phase_range`` (default [-10, 40], the M20 W-spline knot range) is the rest-frame
    phase range in which the SED is evaluated; outside it the class ``time_extrapolation``
    applies. LightCurveLynx's own range (-20, 85) extrapolates the W spline, which diverges in
    the blue (fluxes > 1e40 nJy at phase ~85 below 3500 A).

    Parameters
    ----------
    cfg : dict
        Class configuration (see ``configs/classes``); its ``model`` section sets the model.

    Returns
    -------
    ModelSpec
    """
    import sncosmo
    from lightcurvelynx.models.bayesn import BayesnModel

    mcfg = cfg["model"]
    ph_lo, ph_hi = map(float, mcfg.get("phase_range", [-10.0, 40.0]))

    HSIAO_WAVE = (1000.0, 25000.0)  # noqa: N806  (wavelength grid of BayeSN's Hsiao template)

    class CachedBayesnModel(BayesnModel):
        """BayesnModel with cached Hsiao-template spline derivatives.

        The derivatives do not depend on the parameters, but upstream recomputes them on every
        call (~0.9 s per band evaluation). The phase range is restricted to ``phase_range``.
        """

        def compute_sed(self, times, wavelengths, graph_state, **kwargs):
            """The upstream SED, set to 0 outside the Hsiao template's 1000-25000 A.

            Outside that range the template spline extrapolates and diverges (over 1e20 nJy at
            30000 A), and the host dust law (F99) fails below 1000 A. Only far band wings reach
            there (e.g. a very wide made-up band). Every wavelength is computed on its own, so
            values inside the range are exactly those of the upstream model.
            """
            w = np.asarray(wavelengths, float)
            inside = (w >= HSIAO_WAVE[0]) & (w <= HSIAO_WAVE[1])
            if inside.all():
                return BayesnModel.compute_sed(self, times, wavelengths, graph_state, **kwargs)
            out = np.zeros((len(np.atleast_1d(times)), len(w)))
            if inside.any():
                out[:, inside] = BayesnModel.compute_sed(
                    self, times, w[inside], graph_state, **kwargs
                )
            return out

        def minphase(self, **kwargs):
            return ph_lo

        def maxphase(self, **kwargs):
            return ph_hi

        def compute_2d_second_derivatives(self, x, y, z):
            cache = self.__dict__.setdefault("_d2_cache", {})
            key = (id(z), len(x), len(y))
            if key not in cache:
                cache[key] = BayesnModel.compute_2d_second_derivatives(self, x, y, z)
            return cache[key]

        def evaluate_natural_spline_2d_vectorized(self, x, y, z, Mx, My, xq, yq):  # noqa: N803
            """Same arithmetic as the upstream method, vectorised over both query axes."""
            xq, yq = np.atleast_1d(xq), np.atleast_1d(yq)
            xi = np.clip(np.searchsorted(x, xq) - 1, 0, len(x) - 2)
            yj = np.clip(np.searchsorted(y, yq) - 1, 0, len(y) - 2)
            hx = (x[xi + 1] - x[xi])[:, None]
            ax = (x[xi + 1] - xq)[:, None] / hx
            bx = 1 - ax
            hy = (y[yj + 1] - y[yj])[None, :]
            ay = (y[yj + 1] - yq)[None, :] / hy
            by = 1 - ay
            X0, X1 = xi[:, None], xi[:, None] + 1  # noqa: N806  (grid corners, as in the formula)
            Y0, Y1 = yj[None, :], yj[None, :] + 1  # noqa: N806

            def fx(yy):
                m0, m1 = Mx[X0, yy], Mx[X1, yy]
                return (ax**3 * m0 + bx**3 * m1) * hx / 6 + (
                    ax * (z[X0, yy] - m0 * hx**2 / 6) + bx * (z[X1, yy] - m1 * hx**2 / 6)
                )

            f0, f1 = fx(Y0), fx(Y1)
            my0, my1 = My[X0, Y0], My[X0, Y1]
            return (ay**3 * my0 + by**3 * my1) * hy / 6 + (
                ay * (f0 - my0 * hy**2 / 6) + by * (f1 - my1 * hy**2 / 6)
            )

    model = CachedBayesnModel(
        theta=0.0,
        Av=0.0,
        Rv=float(mcfg.get("Rv", 2.9)),
        t0=0.0,
        Amplitude=1.0,
        ra=0.0,
        dec=0.0,
        redshift=0.1,
        node_label=LABEL,
        time_extrapolation=_time_extrapolation(cfg),
    )
    _add_dust_effects(model, host_dust=None)
    # reference: rest-frame B AB magnitude of the Amplitude=1 model at phase 0 (no redshift /
    # distance)
    st = model.sample_parameters(num_samples=1)
    w = np.arange(3000.0, 6000.0, 2.0)
    fnu = model.compute_sed(np.array([0.0]), w, st)[0] * 1e-32  # nJy -> erg/s/cm2/Hz
    bp = sncosmo.get_bandpass("bessellb")
    tr = np.interp(w, bp.wave, bp.trans, left=0.0, right=0.0)
    m_ref = -2.5 * np.log10(np.trapezoid(fnu * tr / w, w) / np.trapezoid(tr / w, w)) - 48.6
    mb_abs, sig = float(mcfg.get("MB", -19.365)), float(mcfg.get("sigma_int", 0.1))
    tau_a = float(mcfg.get("tau_Av", 0.252))
    av_max = float(mcfg.get("Av_max", 3.0))
    th = mcfg.get("theta", {"mean": 0.0, "sigma": 1.0, "range": [-1.5, 3.0]})

    def sample(n, z, rng, distmod):
        theta = np.clip(rng.normal(th["mean"], th["sigma"], n), *th.get("range", [-3, 3]))
        av = rng.exponential(tau_a, n) if tau_a > 0 else np.zeros(n)
        av = np.where(av > av_max, rng.uniform(0, av_max, n), av)
        dm = rng.normal(0.0, sig, n)
        mb = mb_abs + dm
        amp = 10 ** (-0.4 * (mb + distmod - m_ref))
        return {"theta": theta, "Av": av, "Amplitude": amp, "MB_abs": mb, "dM_int": dm}

    return ModelSpec(
        name=cfg["name"],
        model=model,
        sample=sample,
        wave_range=lambda p: (3000.0, 18500.0),  # BayeSN M20 spline knots
        window_rest=tuple(cfg.get("window_rest", [-30, 120])),
        param_names=["theta", "Av", "Amplitude", "MB_abs", "dM_int"],
        meta={"model": "BayeSN M20", "m_ref_B": float(m_ref), "phase_range": [ph_lo, ph_hi]},
    )


# --------------------------------------------------------------------------- strong lensing
def sample_lens(lcfg: dict, n: int, rng: np.random.Generator) -> dict:
    """Unresolved strongly-lensed images: number of images, magnifications, time delays.

    The code defaults below are the original approximations; SNIa-Lensed sets its own inputs,
    calibrated so that the kept objects match Oguri & Marshall (2010) and Goldstein et al. (2019)
    (``scripts/calibrate_lensing.py``). Defaults: 80% doubles and 20% quads; total magnification
    log-normal (median 8, 0.25 dex, at least 2); doubles with a flux ratio U(0.55, 0.85) of the
    total in the first image and a delay log-normal (median 20 d, 0.4 dex); quads with Dirichlet
    flux fractions and delays U(0, dt_max), with dt_max log-normal (median 8 d, 0.4 dex).

    Parameters
    ----------
    lcfg : dict
        The class's ``lensing`` settings.
    n : int
    rng : numpy.random.Generator

    Returns
    -------
    dict
        Per-object arrays: number of images, magnification and delay of each image.
    """
    p4 = float(lcfg.get("quad_fraction", 0.2))
    mu_c = lcfg.get("mu_total", {"median": 8.0, "sigma_dex": 0.25, "min": 2.0})
    dt2 = lcfg.get("double_delay", {"median": 20.0, "sigma_dex": 0.4})
    dt4 = lcfg.get("quad_delay", {"median": 8.0, "sigma_dex": 0.4})
    nimg = np.where(rng.uniform(size=n) < p4, 4, 2)
    mu_tot = np.maximum(
        mu_c["median"] * 10 ** rng.normal(0, mu_c["sigma_dex"], n), mu_c.get("min", 1.0)
    )
    out = {"lens_nimg": nimg, "lens_mu_tot": mu_tot}
    mus, dts = np.zeros((n, 4)), np.zeros((n, 4))
    for i in range(n):
        if nimg[i] == 2:
            f = rng.uniform(0.55, 0.85)
            mus[i, :2] = mu_tot[i] * np.array([f, 1 - f])
            dts[i, 1] = dt2["median"] * 10 ** rng.normal(0, dt2["sigma_dex"])
        else:
            mus[i] = mu_tot[i] * rng.dirichlet([2.0, 2.0, 2.0, 2.0])
            dmax = dt4["median"] * 10 ** rng.normal(0, dt4["sigma_dex"])
            dts[i, 1:] = np.sort(rng.uniform(0, dmax, 3))
    for k in range(4):
        out[f"lens_mu{k + 1}"] = mus[:, k]
        out[f"lens_dt{k + 1}"] = dts[:, k]
    out["lens_dt_max"] = dts.max(axis=1)
    return out


def _add_lensing(spec: ModelSpec, lcfg: dict) -> ModelSpec:
    base = spec.sample

    def sample(n, z, rng, distmod):
        out = base(n, z, rng, distmod)
        out.update(sample_lens(lcfg, n, rng))
        return out

    spec.sample = sample
    spec.lens = dict(lcfg)
    spec.param_names = (
        spec.param_names
        + ["lens_nimg", "lens_mu_tot"]
        + [f"lens_mu{k}" for k in range(1, 5)]
        + [f"lens_dt{k}" for k in range(1, 5)]
    )
    return spec


def load_snemo_coeffs(n_comp: int) -> np.ndarray:
    """Published SNEMO shape coefficients c1..c(n-1) of the SNfactory supernovae.

    Read from Saunders et al. (2018)'s machine-readable table
    (``AllCoeffs_machinereadabletable.txt``, fetched by ``scripts/fetch_snemo_coeffs.py`` into
    ``$ELYNX_DATA_DIR/snemo``). Its first column per model is the normalisation offset (c0 minus
    its mean) and is not used: brightness is set by ``MB`` instead.

    Parameters
    ----------
    n_comp : int
        Number of SNEMO components (2, 7 or 15).

    Returns
    -------
    numpy.ndarray
        Shape (number of supernovae, n_comp - 1).
    """
    from elynx import DATA_DIR

    path = DATA_DIR / "snemo" / "AllCoeffs_machinereadabletable.txt"
    if not path.exists():
        raise FileNotFoundError(f"{path} missing: run scripts/fetch_snemo_coeffs.py")
    first = {2: 1, 7: 3, 15: 10}[n_comp]  # column of SNEMO<n>c0 after the name
    rows = [ln.split() for ln in path.read_text().splitlines() if ln.strip() and ln[0] != "#"]
    return np.array([[float(x) for x in r[first + 1 : first + n_comp]] for r in rows])


def build_snemo(cfg: dict) -> ModelSpec:
    """SNEMO SN Ia model (Saunders et al. 2018) via sncosmo, with published shape coefficients.

    Each object takes the shape coefficients c1..c(n-1) of one SNfactory supernova, drawn at
    random from the published table, so their correlations are kept. The colour term ``As`` is
    0 (the table does not give it); colour comes from the class's ``host_dust``. Brightness:
    peak rest-frame Bessell-B AB magnitude ``MB`` plus a Gaussian scatter ``sigma_int``.
    ``model.extend: salt3-nir`` (the default) joins SALT3-NIR outside SNEMO's 3305-8586 A
    (:class:`elynx.models.snemo_nir.SNEMONIRSource`); ``extend: none`` keeps it optical-only.

    Parameters
    ----------
    cfg : dict
        Class configuration; ``model.source`` is snemo2, snemo7 or snemo15.

    Returns
    -------
    ModelSpec
    """
    import sncosmo
    from lightcurvelynx.models.sncosmo_models import SncosmoWrapperModel

    mcfg = cfg["model"]
    source = mcfg.get("source", "snemo7")
    n_comp = int(source.replace("snemo", ""))
    coeffs = load_snemo_coeffs(n_comp)
    names = [f"c{i}" for i in range(1, n_comp)]
    extend = str(mcfg.get("extend", "salt3-nir"))
    if extend == "none":
        src = sncosmo.get_source(source)
    else:
        from elynx.models.snemo_nir import SNEMONIRSource

        src = SNEMONIRSource(source, extend)
    model = SncosmoWrapperModel(
        src,
        t0=0.0,
        c0=1.0,
        As=0.0,
        **{k: 0.0 for k in names},
        ra=0.0,
        dec=0.0,
        redshift=0.1,
        node_label=LABEL,
        time_extrapolation=_time_extrapolation(cfg),
        wave_extrapolation=_wave_extrapolation(),
    )
    hd_draw, hd_cfg = _host_dust_sampler(cfg)
    _add_dust_effects(model, host_dust=hd_cfg)
    # rest-frame B AB magnitude at maximum (phase 0) with c0 = 1, for every published supernova
    m_ref = np.empty(len(coeffs))
    for k, row in enumerate(coeffs):
        src.set(c0=1.0, As=0.0, **dict(zip(names, row, strict=True)))
        m_ref[k] = src.bandmag("bessellb", "ab", 0.0)
    ok = np.isfinite(m_ref)
    coeffs, m_ref = coeffs[ok], m_ref[ok]
    mb_abs, sig = float(mcfg.get("MB", -19.365)), float(mcfg.get("sigma_int", 0.1))
    wmin, wmax = src.minwave(), src.maxwave()

    def sample(n, z, rng, distmod):
        idx = rng.integers(0, len(coeffs), n)
        dm = rng.normal(0.0, sig, n)
        mb = mb_abs + dm
        out = {"snemo_index": idx, "MB_abs": mb, "dM_int": dm}
        out["c0"] = 10 ** (-0.4 * (mb + distmod - m_ref[idx]))
        for j, k in enumerate(names):
            out[k] = coeffs[idx, j]
        if hd_cfg is not None:
            out.update(hd_draw(n, rng))
        return out

    return ModelSpec(
        name=cfg["name"],
        model=model,
        sample=sample,
        wave_range=lambda p: (wmin, wmax),
        window_rest=tuple(cfg.get("window_rest", [-20, 60])),
        param_names=["snemo_index", "MB_abs", "dM_int", "c0"] + names,
        meta={"source": source, "extend": extend, "n_published": int(len(coeffs))},
    )


_BUILDERS = {
    "salt3": build_salt3,
    # same SALT parameterisation; set model.source (salt2, salt2-extended, ...)
    "salt2": build_salt3,
    "simsed": build_library,
    "non1a": build_library,
    "sncosmo_templates": build_sncosmo_templates,
    "redback": build_redback,
    "ia_csm": build_ia_csm,
    "lrn": build_lrn,
    "bayesn": build_bayesn,
    "snemo": build_snemo,
}


def build_model(class_cfg: dict) -> ModelSpec:
    """Build the model of a class.

    Parameters
    ----------
    class_cfg : dict
        Class configuration; ``model.kind`` chooses the builder (salt3, salt2, simsed, non1a,
        sncosmo_templates, redback, ia_csm, lrn, bayesn, snemo). Lensing is added if the class asks
        for it.

    Returns
    -------
    ModelSpec

    Raises
    ------
    ValueError
        For an unknown model kind.
    """
    kind = class_cfg["model"]["kind"]
    if kind not in _BUILDERS:
        raise ValueError(f"Unknown model kind '{kind}'. Known: {list(_BUILDERS)}")
    spec = _BUILDERS[kind](class_cfg)
    if class_cfg.get("lensing", {}).get("enabled", bool(class_cfg.get("lensing"))):
        spec = _add_lensing(spec, class_cfg["lensing"])
    return spec
