"""Luminous red novae (stellar-merger ejecta): the Matsumoto & Metzger (2022) light-curve model.

The ejecta (mass ``M_ej``, mean velocity ``v_E``, launched from radius ``R0``) are split into thin
velocity shells with the exponential profile M(>v) = M_ej exp(-(v / v_ej)^3) of their Eq. (8),
between 0.1 and 3 ``v_E``. Each shell starts at t0 = R0 / v with internal energy equal to its
kinetic energy and then expands freely (R = v t). Its internal energy E (gas, radiation and the
ionization energy of H and He, Saha equation, their Eq. 1) changes as

    dE/dt = -P dV/dt - L,    L = a T^4 V / (t_d + t_lc),    t_d = kappa M(>v) / (4 pi c R),

(their Eqs. 2, 5, 6, with the first law written as in their Appendix Eq. A3). The opacity is their
Eq. (7) (electron scattering, H-minus, Kramers and a 0.1 Z molecular floor; X = 0.74, Z = 0.02).
The light curve is the sum over shells. The spectrum is a blackbody at T_eff = (L / (4 pi sigma
R_lum^2))^(1/4) (their Eq. 19), with R_lum the radius of the shell giving most of the light.

Hydrogen recombination at T ~ 5000-10^4 K releases its energy slowly and makes the plateau; the
early peak is the cooling of the hot outer shells. Dust formation is not included (as in the
paper), so the late, infrared-bright phase of real LRNe is not modelled.
"""

from __future__ import annotations

import hashlib
import json
import logging
from functools import lru_cache
from typing import Any

import numpy as np
import pandas as pd

from elynx import DATA_DIR
from elynx.models.templates import TemplateLibrary

logger = logging.getLogger(__name__)

_CACHE_VERSION = 1

# cgs constants
A_RAD = 7.5657e-15
C_LIGHT = 2.99792458e10
K_B = 1.380649e-16
M_P = 1.67262192e-24
M_E = 9.1093837e-28
H_PL = 6.62607015e-27
SIGMA_SB = 5.670374e-5
SIGMA_T = 6.6524587e-25
EV = 1.602176634e-12
MSUN = 1.98847e33
RSUN = 6.957e10
DAY = 86400.0
PC = 3.0856775814913673e18

X_H, Z_MET = 0.74, 0.02  # Matsumoto & Metzger: solar metallicity throughout
Y_HE = 1.0 - X_H - Z_MET
NUC_PER_GRAM = (X_H + Y_HE / 4.0) / M_P  # H and He nuclei per gram
A_H = X_H / (X_H + Y_HE / 4.0)  # number fractions of the nuclei
A_HE = 1.0 - A_H
EPS_H, EPS_HE = 13.6 * EV, 24.6 * EV  # single ionization (He II is neglected, as in the paper)


def _ionization(rho: np.ndarray, temp: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Saha ionization of H and He (single), solved for the electron fraction by bisection.

    Parameters
    ----------
    rho, temp : numpy.ndarray
        Density [g cm^-3] and temperature [K] (broadcast together).

    Returns
    -------
    xbar, x_h, x_he : numpy.ndarray
        Electrons per nucleus and the H and He ionized fractions.
    """
    n = rho * NUC_PER_GRAM
    q = (2.0 * np.pi * M_E * K_B * temp / H_PL**2) ** 1.5
    with np.errstate(under="ignore", over="ignore"):
        s_h = 1.0 * q * np.exp(-EPS_H / (K_B * temp))  # g = 2 g+ / g0 = 1 for H
        s_he = 4.0 * q * np.exp(-EPS_HE / (K_B * temp))  # = 4 for He I -> He II
    lo = np.zeros(np.broadcast(rho, temp).shape)
    hi = np.ones_like(lo)
    for _ in range(60):  # sum_i A_i x_i(xbar) - xbar falls as xbar grows
        mid = 0.5 * (lo + hi)
        ne = np.maximum(mid * n, 1e-300)
        g = A_H * s_h / (ne + s_h) + A_HE * s_he / (ne + s_he) - mid
        lo = np.where(g > 0, mid, lo)
        hi = np.where(g > 0, hi, mid)
    xbar = 0.5 * (lo + hi)
    ne = np.maximum(xbar * n, 1e-300)
    return xbar, s_h / (ne + s_h), s_he / (ne + s_he)


def _opacity(rho: np.ndarray, temp: np.ndarray, xbar: np.ndarray) -> np.ndarray:
    """Rosseland-like opacity of Matsumoto & Metzger (2022), Eq. (7) [cm^2 g^-1].

    Parameters
    ----------
    rho, temp, xbar : numpy.ndarray
        Density [g cm^-3], temperature [K] and electrons per nucleus.

    Returns
    -------
    numpy.ndarray
    """
    k_m = 0.1 * Z_MET
    k_es = SIGMA_T * xbar * NUC_PER_GRAM  # = 0.4 xbar / mu with mu = 1.25
    with np.errstate(over="ignore", divide="ignore"):
        k_hm = 1.1e-25 * Z_MET**0.5 * rho**0.5 * temp**7.7
        k_kr = 1.2e26 * Z_MET * (1.0 + X_H) * rho * temp**-3.5
        k_mix = 1.0 / (1.0 / k_hm + 1.0 / k_kr)
    return k_m + k_es + k_mix


class _EOS:
    """Tabulated equation of state on (log rho, log T), inverted for T(rho, u)."""

    def __init__(self) -> None:
        self.lr = np.arange(-24.0, 2.0001, 0.05)
        self.lt = np.arange(2.5, 9.5001, 0.004)
        rho = 10.0 ** self.lr[:, None]
        temp = 10.0 ** self.lt[None, :]
        xbar, x_h, x_he = _ionization(rho, temp)
        n = rho * NUC_PER_GRAM
        e_vol = 1.5 * (1.0 + xbar) * n * K_B * temp + A_RAD * temp**4
        e_vol = e_vol + n * (A_H * x_h * EPS_H + A_HE * x_he * EPS_HE)
        self.log_u = np.log10(e_vol / rho)  # specific internal energy, rises with T at fixed rho
        self.log_p_rho = np.log10(((1.0 + xbar) * n * K_B * temp + A_RAD * temp**4 / 3.0) / rho)
        self.xbar = xbar
        self.log_kappa = np.log10(_opacity(rho, temp, xbar))
        lu_lo, lu_hi = float(self.log_u.min()), float(self.log_u.max())
        self.lu = np.linspace(lu_lo, lu_hi, 4000)
        self.lt_of_u = np.empty((len(self.lr), len(self.lu)))
        for i in range(len(self.lr)):
            u_row = np.maximum.accumulate(self.log_u[i])  # guard against round-off
            self.lt_of_u[i] = np.interp(self.lu, u_row, self.lt)

    @staticmethod
    def _bilerp(tab: np.ndarray, x0: float, dx: float, y0: float, dy: float, x, y) -> np.ndarray:
        fx = np.clip((x - x0) / dx, 0.0, tab.shape[0] - 1.000001)
        fy = np.clip((y - y0) / dy, 0.0, tab.shape[1] - 1.000001)
        i, j = fx.astype(int), fy.astype(int)
        wx, wy = fx - i, fy - j
        return (
            tab[i, j] * (1 - wx) * (1 - wy)
            + tab[i + 1, j] * wx * (1 - wy)
            + tab[i, j + 1] * (1 - wx) * wy
            + tab[i + 1, j + 1] * wx * wy
        )

    def state(self, rho: np.ndarray, u: np.ndarray) -> tuple[np.ndarray, ...]:
        """Temperature, pressure / rho, opacity and electrons per nucleus from (rho, u).

        Parameters
        ----------
        rho, u : numpy.ndarray
            Density [g cm^-3] and specific internal energy [erg g^-1].

        Returns
        -------
        temp, p_over_rho, kappa, xbar : numpy.ndarray
        """
        lr = np.log10(rho)
        lt = self._bilerp(
            self.lt_of_u, self.lr[0], 0.05, self.lu[0], self.lu[1] - self.lu[0], lr, np.log10(u)
        )
        args = (self.lr[0], 0.05, self.lt[0], 0.004, lr, lt)
        p_rho = 10.0 ** self._bilerp(self.log_p_rho, *args)
        kappa = 10.0 ** self._bilerp(self.log_kappa, *args)
        xbar = self._bilerp(self.xbar, *args)
        return 10.0**lt, p_rho, kappa, xbar


@lru_cache(maxsize=1)
def _eos() -> _EOS:
    return _EOS()


def lrn_lightcurve(
    m_ej: float,
    v_e: float,
    r0: float,
    t_end_days: float = 1000.0,
    n_shells: int = 60,
    n_steps: int = 4000,
    r_lum_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bolometric light curve of one LRN (Matsumoto & Metzger 2022 shell model).

    Parameters
    ----------
    m_ej : float
        Ejecta mass [Msun].
    v_e : float
        Mean ejecta velocity [km/s], defined by M_ej v_E^2 / 2 = kinetic energy.
    r0 : float
        Launching radius [Rsun].
    t_end_days : float, default 1000
    n_shells, n_steps : int
        Velocity shells and (log-spaced) time steps.
    r_lum_scale : float, default 1.0
        Multiplies the emitting radius used for the blackbody temperature (1 = the paper's Eq. 19).
        The luminosity is unchanged, so the temperature scales as ``r_lum_scale ** -0.5``.

    Returns
    -------
    t_days, lum, t_eff, r_lum : numpy.ndarray
        Time since launch [d], luminosity [erg/s], blackbody temperature [K] and radius [cm].
    """
    eos = _eos()
    m_tot = m_ej * MSUN
    vbar = v_e * 1e5
    v_ej = vbar / np.sqrt(1.5045055)  # <v^2> = v_ej^2 Gamma(5/3) for exp(-(v/v_ej)^3)
    edges = np.geomspace(0.1, 3.0, n_shells + 1) * vbar
    m_gt = m_tot * np.exp(-((edges / v_ej) ** 3))
    dm = m_gt[:-1] - m_gt[1:]
    v = np.sqrt(edges[:-1] * edges[1:])
    dv = np.diff(edges)
    m_out = m_tot * np.exp(-((v / v_ej) ** 3))  # mass outside each shell's centre
    keep = dm > 1e-12 * m_tot
    dm, v, dv, m_out = dm[keep], v[keep], dv[keep], m_out[keep]
    t0 = r0 * RSUN / v
    energy = 0.5 * dm * v**2
    e_floor = 1e-6 * energy  # below this a shell has radiated its energy and stays dark
    alive = np.ones(len(dm), bool)
    t_grid = np.geomspace(t0.min(), t_end_days * DAY, n_steps)
    lum = np.zeros(n_steps)
    r_lum = np.zeros(n_steps)
    for k in range(1, n_steps):
        t_a, t_b = t_grid[k - 1], t_grid[k]
        dt = t_b - t_a
        act = (t0 <= t_a) & alive
        if not act.any():
            continue
        tm = np.sqrt(t_a * t_b)
        rad = v[act] * tm
        vol = 4.0 * np.pi * rad**2 * dv[act] * tm
        rho = dm[act] / vol
        e = energy[act]
        temp, p_rho, kappa, _ = eos.state(rho, e / dm[act])
        e_rad = np.minimum(A_RAD * temp**4 * vol, e)
        t_d = kappa * m_out[act] / (4.0 * np.pi * C_LIGHT * rad)
        rate_rad = e_rad / (t_d + rad / C_LIGHT) / e
        rate_ad = 3.0 * p_rho * dm[act] / (e * tm)  # P dV/dt / E with V ~ t^3
        tot = rate_rad + rate_ad
        lost = e * -np.expm1(-tot * dt)
        l_shell = lost * (rate_rad / tot) / dt
        energy[act] = e - lost
        idx = np.flatnonzero(act)
        alive[idx[energy[idx] < e_floor[idx]]] = False
        lum[k] = l_shell.sum()
        r_lum[k] = rad[np.argmax(l_shell)]
    if r_lum_scale <= 0:
        raise ValueError(f"r_lum_scale must be > 0, got {r_lum_scale}")
    r_lum = r_lum * r_lum_scale
    with np.errstate(divide="ignore", invalid="ignore"):
        t_eff = np.where(r_lum > 0, (lum / (4.0 * np.pi * SIGMA_SB * r_lum**2)) ** 0.25, 0.0)
    return t_grid / DAY, lum, t_eff, r_lum


def blackbody_flux_10pc(waves: np.ndarray, lum: np.ndarray, t_eff: np.ndarray) -> np.ndarray:
    """F_lambda at 10 pc [erg s^-1 cm^-2 A^-1] of a blackbody of luminosity L and temperature T.

    Parameters
    ----------
    waves : numpy.ndarray
        Wavelengths [Angstrom].
    lum, t_eff : numpy.ndarray
        Luminosity [erg/s] and temperature [K] per phase.

    Returns
    -------
    numpy.ndarray
        [phase, wave] flux.
    """
    lam = waves[None, :] * 1e-8
    tt = np.maximum(t_eff[:, None], 1.0)
    with np.errstate(over="ignore"):
        b = 2.0 * H_PL * C_LIGHT**2 / lam**5 / np.expm1(H_PL * C_LIGHT / (lam * K_B * tt))
    shape = np.pi * b / (SIGMA_SB * tt**4)  # integrates to 1 over wavelength [per cm]
    f = lum[:, None] * shape / (4.0 * np.pi * (10.0 * PC) ** 2) * 1e-8
    return np.where(t_eff[:, None] > 0, f, 0.0)


def band_absmag(waves: np.ndarray, flux: np.ndarray, band: str) -> np.ndarray:
    """AB absolute magnitude per phase in a rest-frame SDSS band (from 10-pc F_lambda).

    Parameters
    ----------
    waves : numpy.ndarray
    flux : numpy.ndarray
        [phase, wave] F_lambda at 10 pc.
    band : str
        sncosmo band name, for example ``sdssr``.

    Returns
    -------
    numpy.ndarray
    """
    import sncosmo

    bp = sncosmo.get_bandpass(band)
    tr = np.interp(waves, bp.wave, bp.trans, left=0.0, right=0.0)
    num = np.trapezoid(flux * tr * waves, waves, axis=1)
    den = np.trapezoid(tr / waves * 2.99792458e18 * 3631e-23, waves)
    with np.errstate(divide="ignore"):
        return -2.5 * np.log10(np.maximum(num / den, 1e-300))


def _build(mcfg: dict, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame]:
    from elynx.models.redback_lib import draw_prior

    n = int(mcfg.get("n_templates", 300))
    rng = np.random.default_rng(int(mcfg.get("seed", 1)))
    lo, hi = mcfg.get("phase_range", [0.3, 800.0])
    ph = np.geomspace(lo, hi, int(mcfg.get("n_phases", 140)))
    wlo, whi = mcfg.get("wave_range", [1000.0, 26000.0])
    wv = np.geomspace(wlo, whi, int(mcfg.get("n_waves", 160)))
    bright, faint = mcfg.get("peak_absmag_range", [-99.0, 99.0])  # accepted peak M_r
    fl: list[np.ndarray] = []
    rows: list[dict] = []
    tried = 0
    while len(fl) < n:
        if tried >= 100 * n:
            raise RuntimeError(f"{name}: only {len(fl)}/{n} LRN templates after {tried} draws")
        tried += 1
        pars = {k: float(draw_prior(p, 1, rng)[0]) for k, p in mcfg["priors"].items()}
        t, lum, teff, _ = lrn_lightcurve(
            pars["mej"],
            pars["vej"],
            pars["r0"],
            t_end_days=hi,
            r_lum_scale=float(mcfg.get("emitting_radius_scale", 1.0)),
        )
        good = lum > 0
        lum_p = np.interp(ph, t[good], lum[good], left=0.0, right=0.0)
        teff_p = np.interp(ph, t[good], teff[good], left=0.0, right=0.0)
        f = blackbody_flux_10pc(wv, lum_p, teff_p)
        if not np.all(np.isfinite(f)) or f.max() <= 0:
            continue
        mr = band_absmag(wv, f, "sdssr")
        peak_r = float(mr.min())
        if not bright <= peak_r <= faint:
            continue
        above = ph[mr <= peak_r + 0.75]  # time above half of peak flux
        pars.update(peak_absmag_r=peak_r, t_half=float(above.max() - above.min()))
        fl.append(f.astype(np.float32))
        rows.append(pars)
    logger.info("%s: %d LRN templates from %d draws", name, n, tried)
    return ph, wv, np.array(fl), pd.DataFrame(rows)


def library_from_lrn(mcfg: dict, name: str, use_cache: bool = True) -> TemplateLibrary:
    """Compute (or load from ``data/derived/sedcache``) an LRN template library.

    Parameters
    ----------
    mcfg : dict
        The class's ``model`` section (priors on ``mej`` [Msun], ``vej`` [km/s] and ``r0``
        [Rsun], grids, accepted peak M_r range, ``emitting_radius_scale``).
    name : str
        Class name, used for the cache file.
    use_cache : bool, default True

    Returns
    -------
    TemplateLibrary
    """
    blob = json.dumps([_CACHE_VERSION, mcfg], sort_keys=True, default=str)
    key = hashlib.md5(blob.encode()).hexdigest()[:10]
    cache = DATA_DIR / "derived" / "sedcache" / f"lrn_{name}_{key}.npz"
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
    params.insert(0, "file", [f"lrn:{i}" for i in range(len(params))])
    lib = TemplateLibrary(
        name, [ph] * len(fl), [wv] * len(fl), [f.astype(float) for f in fl], params, 1.0
    )
    lib.compute_peak_absmag()
    return lib
