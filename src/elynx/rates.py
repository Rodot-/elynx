"""Volumetric rates, redshift distributions and expected yields.

Each class config may contain a ``rate`` block, e.g. ::

    rate: {model: powerlaw2, terms: [[2.5e-5, 1.5, 0.0, 1.0], [9.7e-5, -0.5, 1.0, 3.0]]}
    rate: {model: cc_s15, scale: 0.054}
    rate: {model: md14, r0: 2.3e-6}
    rate: {model: tde, r0: 1.0e-6}
    rate: {model: pisn_plk12, scale: 0.33}                # SNANA's PISN_PLK12 polynomial
    rate: {model: table, file: rates/my_rate.txt}        # columns z, R  (data/ relative)

plus the optional keys ``scale`` (multiplies the rate), ``group`` and ``group_weight``
(model variants of one physical population share the group's rate in proportion to
``group_weight``) and ``lensing`` (multiplies the rate by the probability that a source at z is
multiply imaged by a galaxy; see :func:`lensing_optical_depth`).

Rates are in events / yr / Mpc^3 (comoving, rest-frame time).  The *intrinsic* number of
events per unit redshift seen by an observer per year over solid angle Omega is::

    dN/dz = R(z) / (1 + z) * dV_c/dz * Omega / (4 pi)

The detection efficiency is not included here: the simulation's trigger applies it, so
sampling z from this distribution yields the realistic *observed* redshift distribution.
The functional forms follow the ELAsTiCC2 / SNANA ``DNDZ`` options (see docs/rates.md).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
from numpy.typing import ArrayLike

from elynx import DATA_DIR

# R(z): rate in events / yr / Mpc^3 at redshift z
RateFunction = Callable[[ArrayLike], np.ndarray]

# Strolger et al. (2015) CSFH-based core-collapse rate (SNANA CC_S15):
#   R_CC(z) = k_CC h^2 A (1+z)^C / (((1+z)/B)^D + 1)
_S15 = {"A": 0.015, "B": 1.5, "C": 5.0, "D": 6.1, "k": 0.0091, "h": 0.70}


# SNANA's PISN_PLK12 rate: a fifth-order fit to the Pan, Loeb & Kasen (2012) curve, in /yr/Gpc^3
# (snlc_sim.c; the z^2 coefficient there is 6.558). It turns negative above z = 6.6: clipped at 0.
_PLK12 = (1.98, 6.38, 6.558, -4.42, 0.8312, -0.0508)

# Early-type velocity dispersion function from SDSS (Choi, Park & Vogeley 2007), as used by
# Oguri & Marshall (2010): n* (h^3 Mpc^-3), sigma* (km/s), alpha, beta.
_CHOI07 = {"n_star": 8.0e-3, "sigma_star": 161.0, "alpha": 2.32, "beta": 2.67}
_C_KMS = 299792.458


def lensing_optical_depth(
    z: ArrayLike, cosmo: Any = None, params: dict | None = None
) -> np.ndarray:
    """Probability that a source at redshift z is multiply imaged by a galaxy.

    Singular isothermal sphere lenses with a non-evolving comoving number density in a flat
    universe (Turner, Ostriker & Gott 1984)::

        tau(z) = (16 pi^3 / 30) n* (sigma*/c)^4 Gamma((4+alpha)/beta) / Gamma(alpha/beta) D_C(z)^3

    with the early-type velocity dispersion function of Choi, Park & Vogeley (2007). For
    H0 = 70 and Om0 = 0.315 this gives 1.5e-4 at z = 1 and 5.6e-4 at z = 2. Magnification bias
    is not included: the simulation's trigger applies it.

    Parameters
    ----------
    z : array_like
        Source redshifts.
    cosmo : astropy cosmology, optional
        Defaults to flat LambdaCDM with H0 = 70, Om0 = 0.315 (elynx's default).
    params : dict, optional
        Overrides of ``n_star``, ``sigma_star``, ``alpha``, ``beta``.

    Returns
    -------
    numpy.ndarray
        The optical depth for each z.
    """
    from scipy.special import gamma

    if cosmo is None:
        from astropy.cosmology import FlatLambdaCDM

        cosmo = FlatLambdaCDM(H0=70.0, Om0=0.315)
    p = {**_CHOI07, **(params or {})}
    h = cosmo.H0.value / 100.0
    n = p["n_star"] * h**3  # Mpc^-3
    s4 = (
        (p["sigma_star"] / _C_KMS) ** 4
        * gamma((4 + p["alpha"]) / p["beta"])
        / gamma(p["alpha"] / p["beta"])
    )
    dc = cosmo.comoving_distance(np.asarray(z, float)).value  # Mpc
    return np.asarray(16 * np.pi**3 / 30 * n * s4 * dc**3, float)


def _md14_shape(z: ArrayLike) -> np.ndarray:
    """Madau & Dickinson (2014) star-formation-history shape (=1 at z=0 up to 0.25%)."""
    z = np.asarray(z, float)
    return (1 + z) ** 2.7 / (1 + ((1 + z) / 2.9) ** 5.6)


def rate_function(rcfg: dict | None, cosmo: Any = None) -> RateFunction | None:
    """Return R(z) [yr^-1 Mpc^-3] for a class ``rate`` block.

    Parameters
    ----------
    rcfg : dict or None
        The class's ``rate`` block (see the module docstring).
    cosmo : astropy cosmology, optional
        Used only by the ``lensing`` option (default flat LambdaCDM, H0 = 70, Om0 = 0.315).

    Returns
    -------
    callable or None
        R(z) for an array of redshifts; None if no rate is defined.
    """
    if not rcfg:
        return None
    model = rcfg.get("model", "powerlaw").lower()
    scale = float(rcfg.get("scale", 1.0))
    if model == "powerlaw":
        r0, alpha = float(rcfg.get("r0", 2.5e-5)), float(rcfg.get("alpha", 0.0))

        def f(z: ArrayLike) -> np.ndarray:
            return r0 * (1 + np.asarray(z, float)) ** alpha
    elif model == "powerlaw2":
        terms = [tuple(map(float, t)) for t in rcfg["terms"]]  # (r0, alpha, zmin, zmax)

        def f(z: ArrayLike) -> np.ndarray:
            z = np.asarray(z, float)
            out = np.zeros_like(z)
            for r0, a, zlo, zhi in terms:
                m = (z >= zlo) & (z < zhi)
                out = np.where(m, r0 * (1 + z) ** a, out)
            # beyond the last term: continue the last term
            r0, a, zlo, zhi = terms[-1]
            return np.where(z >= zhi, r0 * (1 + z) ** a, out)
    elif model == "md14":
        r0 = float(rcfg.get("r0", 1e-6))

        def f(z: ArrayLike) -> np.ndarray:
            return r0 * _md14_shape(np.asarray(z, float))
    elif model == "cc_s15":
        p = {**_S15, **(rcfg.get("params") or {})}

        def f(z: ArrayLike) -> np.ndarray:
            zp1 = 1 + np.asarray(z, float)
            return p["k"] * p["h"] ** 2 * p["A"] * zp1 ** p["C"] / ((zp1 / p["B"]) ** p["D"] + 1)
    elif model == "tde":
        # SNANA TDE option: R0 * 10^(-5 z / 6) (declining with z, after Kochanek 2016)
        r0 = float(rcfg.get("r0", 1e-6))

        def f(z: ArrayLike) -> np.ndarray:
            return r0 * 10 ** (-5.0 * np.asarray(z, float) / 6.0)
    elif model == "pisn_plk12":

        def f(z: ArrayLike) -> np.ndarray:
            r = np.polynomial.polynomial.polyval(np.asarray(z, float), _PLK12)
            return np.clip(r, 0.0, None) / 1e9  # /Gpc^3 -> /Mpc^3
    elif model == "table":
        tab = np.loadtxt(DATA_DIR / rcfg["file"])
        zt, rt = tab[:, 0], tab[:, 1]

        def f(z: ArrayLike) -> np.ndarray:
            return np.interp(np.asarray(z, float), zt, rt, left=rt[0], right=rt[-1])
    else:
        raise ValueError(f"Unknown rate model '{model}'")

    lens = rcfg.get("lensing")
    if lens:
        lp = dict(lens) if isinstance(lens, dict) else {}
        if lp.pop("model", "sis") != "sis":
            raise ValueError("rate.lensing: only model 'sis' is available")

        def scaled(z: ArrayLike) -> np.ndarray:
            return scale * f(z) * lensing_optical_depth(z, cosmo, lp)
    else:

        def scaled(z: ArrayLike) -> np.ndarray:
            return scale * f(z)

    return scaled


def dndz(z: ArrayLike, rfunc: RateFunction, cosmo: Any) -> np.ndarray:
    """Events / yr / unit z over the full sky: R(z)/(1+z) * dV_c/dz.

    Parameters
    ----------
    z : array-like
        Redshifts.
    rfunc : callable
        R(z), from `rate_function`.
    cosmo : astropy.cosmology.FLRW
        Cosmology for the comoving volume.

    Returns
    -------
    numpy.ndarray
        dN/dz at each redshift.
    """
    z = np.asarray(z, float)
    dvdz = 4 * np.pi * cosmo.differential_comoving_volume(z).to_value("Mpc3 / sr")
    return rfunc(z) / (1 + z) * dvdz


class RedshiftSampler:
    """Draw redshifts for one class according to ``redshift.distribution``.

    * ``uniform``: flat in [zmin, zmax].
    * ``rate``: proportional to R(z)/(1+z) dV/dz (the intrinsic, volumetric distribution;
      the trigger turns it into the observed distribution).
    * ``mixture``: a fraction ``uniform_fraction`` flat in z, the rest from ``rate``; weighted the
      same way.
    * ``rate_weighted_uniform``: flat in z, and ``weight(z) = p_rate(z) / p_uniform(z)``
      is stored per object as ``SIM_RATE_WEIGHT`` (weights average to 1).

    In every mode ``weight`` returns p_rate/p_gen (1 for ``rate``), or 1 if no rate is known.

    Parameters
    ----------
    zrange : sequence of 2 floats
        (zmin, zmax); zmin is raised to at least 0.001.
    rcfg : dict or None
        The class's ``rate`` block; without one, redshifts are drawn flat.
    cosmo : astropy.cosmology.FLRW
        Cosmology for the comoving volume.
    mode : str
        ``uniform``, ``rate``, ``mixture`` or ``rate_weighted_uniform``.
    ngrid : int
        Number of grid points for the redshift distribution.
    uniform_fraction : float
        Share drawn flat in z in the ``mixture`` mode.
    """

    pdf: np.ndarray | None

    def __init__(
        self,
        zrange: tuple[float, float] | list[float],
        rcfg: dict | None,
        cosmo: Any,
        mode: str = "rate",
        ngrid: int = 4000,
        uniform_fraction: float = 0.5,
    ) -> None:
        self.uniform_fraction = float(uniform_fraction)
        self.zmin, self.zmax = float(max(zrange[0], 1e-3)), float(zrange[1])
        self.rfunc = rate_function(rcfg, cosmo)
        self.mode = mode if self.rfunc is not None else "uniform"
        self.requested_mode = mode
        self.zgrid = np.linspace(self.zmin, max(self.zmax, self.zmin + 1e-4), ngrid)
        if self.rfunc is not None:
            pdf = np.clip(dndz(self.zgrid, self.rfunc, cosmo), 0, None)
            self.n_per_year_fullsky = float(np.trapezoid(pdf, self.zgrid))
            norm = self.n_per_year_fullsky if self.n_per_year_fullsky > 0 else 1.0
            self.pdf = pdf / norm
            cdf = np.concatenate(
                [[0.0], np.cumsum(0.5 * (self.pdf[1:] + self.pdf[:-1]) * np.diff(self.zgrid))]
            )
            self.cdf = cdf / cdf[-1]
        else:
            self.n_per_year_fullsky = float("nan")
            self.pdf = None

    def sample(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Draw redshifts.

        Parameters
        ----------
        n : int
            Number of redshifts.
        rng : numpy.random.Generator
            Random number generator.

        Returns
        -------
        numpy.ndarray
        """
        if self.mode == "rate":
            return np.interp(rng.uniform(size=n), self.cdf, self.zgrid)
        if self.mode == "mixture":
            zr = np.interp(rng.uniform(size=n), self.cdf, self.zgrid)
            return np.where(
                rng.uniform(size=n) < self.uniform_fraction,
                rng.uniform(self.zmin, self.zmax, n),
                zr,
            )
        return rng.uniform(self.zmin, self.zmax, n)

    def weight(self, z: ArrayLike) -> np.ndarray:
        """Weight that turns this sampler's redshift mix back into the rate-based mix.

        Parameters
        ----------
        z : float or array-like
            Redshifts.

        Returns
        -------
        numpy.ndarray
            1 for the ``rate`` mode (and when there is no rate).
        """
        if self.pdf is None:
            return np.ones(len(np.atleast_1d(z)))
        p_rate = np.interp(np.asarray(z, float), self.zgrid, self.pdf)
        if self.mode == "rate":
            return np.ones_like(p_rate)
        p_uni = 1.0 / (self.zmax - self.zmin)
        if self.mode == "mixture":
            return p_rate / (self.uniform_fraction * p_uni + (1 - self.uniform_fraction) * p_rate)
        return p_rate / p_uni


def sky_fraction(cfg: dict) -> float:
    """Fraction of the sphere inside the configured declination band.

    Parameters
    ----------
    cfg : dict
        Run configuration; its ``sky`` block may set ``dec_min`` and ``dec_max`` (degrees).

    Returns
    -------
    float
    """
    sky = cfg.get("sky", {})
    d0, d1 = np.radians(sky.get("dec_min", -90.0)), np.radians(sky.get("dec_max", 90.0))
    return float((np.sin(d1) - np.sin(d0)) / 2.0)


def effective_rates(class_cfgs: dict) -> dict:
    """Apply ``rate.group`` sharing: members of a group split the group's rate by ``group_weight``.

    Parameters
    ----------
    class_cfgs : dict
        {class name: class config}.

    Returns
    -------
    dict
        {class: multiplicative factor} (1 for classes without a group).
    """
    groups: dict[str, list[str]] = {}
    for name, cc in class_cfgs.items():
        g = (cc.get("rate") or {}).get("group")
        if g:
            groups.setdefault(g, []).append(name)
    out = {name: 1.0 for name in class_cfgs}
    for members in groups.values():
        w = np.array(
            [float((class_cfgs[m].get("rate") or {}).get("group_weight", 1.0)) for m in members]
        )
        for m, wi in zip(members, w / w.sum(), strict=True):
            out[m] = float(wi)
    return out


def tempered_yields(expected: dict, power: float = 0.5, groups: dict | None = None) -> dict:
    """Relative sizes ~ yield^power (1 = as expected, 0 = equal).

    With ``groups`` ({class: label}) the power law sets the size of each group, and again how the
    group's share is split over its classes.

    Parameters
    ----------
    expected : dict
        {class: expected observed yield}.
    power : float
        Exponent applied to the yields.
    groups : dict, optional
        {class: group label}.

    Returns
    -------
    dict
        {class: relative size}.
    """
    y = {k: max(float(v), 0.0) for k, v in expected.items()}
    groups = groups or {k: k for k in y}
    tot: dict[Any, float] = {}
    inner: dict[Any, float] = {}
    for k, v in y.items():
        tot[groups[k]] = tot.get(groups[k], 0.0) + v
        inner[groups[k]] = inner.get(groups[k], 0.0) + (v**power if v > 0 else 0.0)
    return {
        k: (tot[groups[k]] ** power * v**power / inner[groups[k]] if v > 0 else 0.0)
        for k, v in y.items()
    }


def allocate_class_sizes(
    expected: dict,
    n_total: int,
    min_per_class: int = 100,
    max_per_class: int | None = None,
    fixed: dict | None = None,
) -> dict:
    """Split ``n_total`` objects over classes in proportion to ``expected`` observed yields.

    ``fixed`` classes keep their given size (and are not counted in the proportional split).
    Every other class gets at least ``min_per_class`` (and at most ``max_per_class``).

    Parameters
    ----------
    expected : dict
        {class: expected observed yield}.
    n_total : int
        Total number of objects.
    min_per_class : int
        Smallest size of a class that is not fixed.
    max_per_class : int, optional
        Largest size of a class that is not fixed.
    fixed : dict, optional
        {class: size} for classes with a given size.

    Returns
    -------
    dict
        {class: number of objects}.
    """
    fixed = dict(fixed or {})
    free = {k: max(float(v), 0.0) for k, v in expected.items() if k not in fixed}
    budget = max(n_total - sum(fixed.values()), 0)
    sizes = dict(fixed)
    if not free:
        return sizes
    # iterative: classes below the floor are pinned at the floor and removed from the split
    pinned: dict[str, int] = {}
    for _ in range(len(free) + 1):
        rest = {k: v for k, v in free.items() if k not in pinned}
        tot = sum(rest.values())
        left = budget - sum(pinned.values())
        alloc = {
            k: (left * v / tot if tot > 0 else left / max(len(rest), 1)) for k, v in rest.items()
        }
        low = {k for k, a in alloc.items() if a < min_per_class}
        if not low:
            break
        for k in low:
            pinned[k] = min_per_class
    for k, a in {**alloc, **pinned}.items():
        a = max(int(round(a)), min_per_class)
        if max_per_class:
            a = min(a, int(max_per_class))
        sizes[k] = a
    return sizes
