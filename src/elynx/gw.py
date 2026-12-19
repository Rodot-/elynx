"""Gravitational-wave selection for classes found after a GW alert (``gw_detection`` in a class file).

Objects of such a class (for example KN-GW) don't need to pass the optical trigger: an object is kept
when its binary would be detected by the GW detectors. The signal-to-noise ratio of a binary neutron
star at luminosity distance ``d`` is (Finn & Chernoff 1993; Schutz 2011)::

    SNR = 8 * (d_horizon / d) * Theta / 4,    d_horizon = 2.2643 * range,

where ``range`` is the detector's sky- and orientation-averaged BNS range (the number observing runs
quote, defined at SNR 8) and ``Theta`` (0 to 4) holds the antenna pattern for a random sky position
and polarization and the binary's inclination::

    Theta = 2 * sqrt(F+^2 (1 + cos^2 i)^2 + 4 Fx^2 cos^2 i).

Face-on binaries (cos i = +-1) are seen up to the horizon, edge-on ones about 2.8 times closer, so the
kept objects favour small viewing angles. The detector network is treated as one equivalent
detector with the given range. The inclination is the kilonova's viewing angle, so the light curve
and the GW selection agree.
"""

from __future__ import annotations

from typing import Any

import numpy as np

#: d_horizon / range for an optimally oriented source (Finn & Chernoff 1993: 1 / 0.4416).
HORIZON_OVER_RANGE = 2.2643


def gw_settings(class_cfg: dict) -> dict | None:
    """The class's ``gw_detection`` settings with defaults, or None.

    Parameters
    ----------
    class_cfg : dict
        The class configuration.

    Returns
    -------
    dict or None
        ``range_mpc`` (default 280, the O5 LIGO BNS range in Andreoni et al. 2024),
        ``snr_threshold`` (8) and ``cos_inclination_param`` (``COSTHETA``, the template parameter
        with |cos i|); None when the class has no ``gw_detection``.

    Raises
    ------
    ValueError
        For a non-positive range or threshold.
    """
    g = class_cfg.get("gw_detection")
    if not g:
        return None
    g = {} if g is True else dict(g)
    out = {
        "range_mpc": float(g.get("range_mpc", 280.0)),
        "snr_threshold": float(g.get("snr_threshold", 8.0)),
        "cos_inclination_param": str(g.get("cos_inclination_param", "COSTHETA")),
    }
    if out["range_mpc"] <= 0 or out["snr_threshold"] <= 0:
        raise ValueError(f"gw_detection: range_mpc and snr_threshold must be > 0, got {g}")
    return out


def horizon_mpc(settings: dict) -> float:
    """Largest distance at which a binary can reach the SNR threshold [Mpc].

    Parameters
    ----------
    settings : dict
        From :func:`gw_settings`.

    Returns
    -------
    float
    """
    return HORIZON_OVER_RANGE * settings["range_mpc"] * 8.0 / settings["snr_threshold"]


def antenna_theta(cos_i: Any, rng: np.random.Generator) -> np.ndarray:
    """Theta (0 to 4) for random sky positions and polarizations and the given inclinations.

    Parameters
    ----------
    cos_i : array_like
        Cosine of the inclination (its sign doesn't matter).
    rng : numpy.random.Generator
        Draws, in order: cos(sky polar angle), sky azimuth, polarization angle.

    Returns
    -------
    numpy.ndarray
    """
    ci = np.asarray(cos_i, float)
    n = ci.size
    cth = rng.uniform(-1.0, 1.0, n)
    phi = rng.uniform(0.0, 2.0 * np.pi, n)
    psi = rng.uniform(0.0, np.pi, n)
    a = 0.5 * (1.0 + cth**2) * np.cos(2 * phi)
    b = cth * np.sin(2 * phi)
    fp = a * np.cos(2 * psi) - b * np.sin(2 * psi)
    fx = a * np.sin(2 * psi) + b * np.cos(2 * psi)
    return 2.0 * np.sqrt(fp**2 * (1.0 + ci**2) ** 2 + 4.0 * fx**2 * ci**2)


def gw_snr(
    dist_mpc: Any, cos_i: Any, settings: dict, rng: np.random.Generator
) -> np.ndarray:
    """GW signal-to-noise ratio of binaries at the given distances and inclinations.

    Parameters
    ----------
    dist_mpc : array_like
        Luminosity distances [Mpc].
    cos_i : array_like
        Cosine of the inclination.
    settings : dict
        From :func:`gw_settings`.
    rng : numpy.random.Generator
        For the sky position and polarization (:func:`antenna_theta`).

    Returns
    -------
    numpy.ndarray
    """
    d_h = HORIZON_OVER_RANGE * settings["range_mpc"]
    theta = antenna_theta(cos_i, rng)
    return 8.0 * (d_h / np.asarray(dist_mpc, float)) * theta / 4.0
