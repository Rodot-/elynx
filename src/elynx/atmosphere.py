"""Atmospheric transmission for made-up ground surveys (issue #55).

The atmosphere is fixed for each survey (one airmass and one water vapour column), not per visit.
It is built from two published models (``scripts/fetch_atmosphere.py`` downloads them):

* **Optical** (below 9500 Angstrom): the Rubin standard atmosphere at airmass 1.0 (MODTRAN,
  D. Burke 2010; ``lsst/throughputs``), scaled to other airmasses as ``T(X) = T(1) ** X``. Its
  water vapour is fixed.
* **Near infrared** (above 10500 Angstrom, to 5.6 micron): Gemini's ATRAN curves for Cerro Pachon
  (Lord 1992), interpolated in water vapour (2.3 to 10 mm) and airmass (1.0 to 2.0; ``log T`` is
  linear in airmass). Values outside the grid are clipped to its edges.

Between 9500 and 10500 Angstrom the two are blended linearly. Beyond 5.6 micron the transmission
is 0.

A filter curve that already includes the atmosphere (LSST, PS1, DECam, SDSS, 2MASS, HSC, VISTA and
SkyMapper curves from SVO, ...) is not multiplied again: see :func:`curve_includes_atmosphere`.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from elynx import DATA_DIR

ATMOS_DIR = DATA_DIR / "passbands" / "atmosphere"
GEMINI_WATER_MM = (2.3, 4.3, 7.6, 10.0)
GEMINI_AIRMASS = (1.0, 1.5, 2.0)
BLEND_A = (9500.0, 10500.0)
GEMINI_MAX_A = 56000.0

# SVO filter families whose curves include the atmosphere (SVO "components" field, checked
# 2026-12-11). Other SVO filters are the filter and instrument only.
SVO_WITH_ATMOSPHERE = (
    "CTIO/DECam.",
    "SLOAN/SDSS.",
    "SkyMapper/",
    "Subaru/HSC.",
    "Paranal/VISTA.",
    "2MASS/",
    "PAN-STARRS/PS1.",
)


def curve_includes_atmosphere(spec: dict) -> bool:
    """Whether a made-up band's curve already includes the atmosphere.

    ``includes_atmosphere`` in the band wins. Otherwise: real LSST curves (``lsst`` key) and SVO
    filters in :data:`SVO_WITH_ATMOSPHERE` do; made shapes (top-hat, Gaussian, tilted), files and
    all other real filters don't.

    Parameters
    ----------
    spec : dict
        One band of a made-up survey (see :func:`elynx.surveys.custom.filter_curve`).

    Returns
    -------
    bool
    """
    if "includes_atmosphere" in spec:
        return bool(spec["includes_atmosphere"])
    if spec.get("shape") != "real":
        return False
    if "lsst" in spec:
        return True
    if "svo" in spec:
        return str(spec["svo"]).startswith(SVO_WITH_ATMOSPHERE)
    return False


def _missing() -> FileNotFoundError:
    return FileNotFoundError(
        f"atmosphere curves not found in {ATMOS_DIR}; run python scripts/fetch_atmosphere.py"
    )


@cache
def _rubin() -> tuple[np.ndarray, np.ndarray]:
    p = ATMOS_DIR / "rubin_atmos_10.dat"
    if not p.exists():
        raise _missing()
    tab = np.loadtxt(p)
    return tab[:, 0] * 10.0, np.clip(tab[:, 1], 0.0, 1.0)  # nm -> Angstrom


@cache
def _gemini(water: float, airmass: float) -> tuple[np.ndarray, np.ndarray]:
    p = ATMOS_DIR / f"gemini_cp_{round(water * 10)}_{round(airmass * 10)}.dat"
    if not p.exists():
        raise _missing()
    tab = np.loadtxt(p)
    return tab[:, 0], np.clip(tab[:, 1], 0.0, 1.0)


def _bracket(x: float, grid: tuple[float, ...]) -> tuple[float, float, float]:
    """Grid neighbours of x (clipped to the grid) and the weight of the upper one."""
    x = float(np.clip(x, grid[0], grid[-1]))
    k = min(int(np.searchsorted(grid, x, side="right")) - 1, len(grid) - 2)
    lo, hi = grid[k], grid[k + 1]
    return lo, hi, (x - lo) / (hi - lo)


def _gemini_at(wave: np.ndarray, water: float, airmass: float) -> np.ndarray:
    w0, w1, fw = _bracket(water, GEMINI_WATER_MM)
    x0, x1, fx = _bracket(airmass, GEMINI_AIRMASS)
    out = np.zeros_like(wave)
    for w, a in ((w0, 1 - fw), (w1, fw)):
        if a == 0:
            continue
        logs = []
        for x in (x0, x1):
            gw, gt = _gemini(w, x)
            logs.append(np.log(np.clip(np.interp(wave, gw, gt, left=1.0, right=0.0), 1e-12, 1)))
        out += a * np.exp((1 - fx) * logs[0] + fx * logs[1])
    out[wave > GEMINI_MAX_A] = 0.0
    return out


def transmission(wave_a: np.ndarray, airmass: float = 1.2, pwv_mm: float = 4.3) -> np.ndarray:
    """Fraction of light that gets through the atmosphere.

    Parameters
    ----------
    wave_a : numpy.ndarray
        Wavelengths [Angstrom].
    airmass : float, default 1.2
    pwv_mm : float, default 4.3
        Precipitable water vapour [mm]; only changes the near infrared (see the module notes).

    Returns
    -------
    numpy.ndarray
        Transmission (0-1) at each wavelength.
    """
    wave = np.asarray(wave_a, float)
    rw, rt = _rubin()
    opt = np.interp(wave, rw, rt, left=0.0, right=0.0) ** float(airmass)
    lo, hi = BLEND_A
    ir_part = wave > lo
    out = opt.copy()
    if np.any(ir_part):
        ir = _gemini_at(wave[ir_part], pwv_mm, airmass)
        f = np.clip((wave[ir_part] - lo) / (hi - lo), 0.0, 1.0)
        out[ir_part] = (1 - f) * opt[ir_part] + f * ir
    return np.clip(out, 0.0, 1.0)


def survey_atmosphere(cfg: dict) -> dict | None:
    """The atmosphere of a made-up survey, or None.

    Space surveys, and surveys with no ``atmosphere`` key or ``atmosphere: none`` (all surveys made
    before issue #55, such as sets A and B), have none.

    Parameters
    ----------
    cfg : dict
        A made-up survey configuration.

    Returns
    -------
    dict or None
        ``{"airmass": float, "pwv_mm": float}``.
    """
    atm = cfg.get("atmosphere")
    if cfg.get("site", "ground") != "ground" or atm in (None, "none", False):
        return None
    return {"airmass": float(atm.get("airmass", 1.2)), "pwv_mm": float(atm.get("pwv_mm", 4.3))}


def apply(tab: np.ndarray, atm: dict | None, spec: dict | None = None) -> np.ndarray:
    """A filter curve times the atmosphere (unchanged if there is none or it is already included).

    Parameters
    ----------
    tab : numpy.ndarray
        [n, 2]: wavelength [Angstrom] and throughput.
    atm : dict or None
        From :func:`survey_atmosphere`.
    spec : dict, optional
        The band, to check :func:`curve_includes_atmosphere`.

    Returns
    -------
    numpy.ndarray
    """
    if atm is None or (spec is not None and curve_includes_atmosphere(spec)):
        return tab
    tab = np.asarray(tab, float)
    # sample at least every 5 Angstrom so narrow absorption lines aren't skipped
    wave = np.union1d(tab[:, 0], np.arange(tab[0, 0], tab[-1, 0], 5.0))
    thr = np.interp(wave, tab[:, 0], tab[:, 1])
    return np.column_stack([wave, thr * transmission(wave, atm["airmass"], atm["pwv_mm"])])
