"""Extend model spectra past their red edge, so infrared bands are kept (run option).

Without this option a band is dropped for an object when the model covers less than
``min_band_coverage`` of it at the object's redshift. With ``sed_extension`` in the run file,
the spectrum beyond the model's last wavelength is a power-law tail matched to the model's mean
flux over the last ~100 Angstrom::

    f_nu(lambda) = f_nu(edge) * (lambda / edge) ** (-index)

``index: 2`` (the default) is the Rayleigh-Jeans tail of a blackbody. Bands are then kept when
enough of them lies inside [model's blue edge, ``max_wavelength``] (rest frame), and each point
of PHOT gets ``SIM_SEDEXT``: the share of the band's transmission that fell past the model's red
edge (0 = all inside the model). The blue edge is unchanged.

Off by default; run files without the key give exactly the same results as before.
"""

from __future__ import annotations

from typing import Any

import numpy as np
from lightcurvelynx.utils.extrapolate import FluxExtrapolationModel

#: Points averaged at the red edge (LightCurveLynx adds them 10 Angstrom apart).
N_EDGE_POINTS = 11


class RedPowerLawTail(FluxExtrapolationModel):
    """Power-law tail in f_nu beyond the model's red edge.

    Parameters
    ----------
    index : float
        f_nu falls as ``lambda ** -index``; 2 is the Rayleigh-Jeans tail.
    nfit : int
        Number of points next to the edge (10 Angstrom apart) whose mean flux sets the tail.
    """

    def __init__(self, index: float = 2.0, nfit: int = N_EDGE_POINTS):
        super().__init__()
        self.index = float(index)
        self.nfit = int(nfit)

    def _extrapolate(
        self, last_values: Any, last_fluxes: np.ndarray, query_values: np.ndarray
    ) -> np.ndarray:
        """Tail fluxes at the query wavelengths.

        Parameters
        ----------
        last_values : float or numpy.ndarray
            The last valid wavelength(s) [Angstrom], increasing.
        last_fluxes : numpy.ndarray
            N x L fluxes at those wavelengths (or N for one wavelength) [nJy].
        query_values : numpy.ndarray
            M wavelengths past the edge [Angstrom].

        Returns
        -------
        numpy.ndarray
            N x M fluxes [nJy]; never negative.
        """
        edge = float(np.max(last_values))
        flux = np.asarray(last_fluxes, float)
        anchor = flux.mean(axis=1) if flux.ndim == 2 else flux.reshape(-1)
        anchor = np.clip(anchor, 0.0, None)
        ratio = (np.asarray(query_values, float) / edge) ** (-self.index)
        return anchor[:, np.newaxis] * ratio[np.newaxis, :]


def sed_extension_settings(cfg: dict) -> dict | None:
    """The run's ``sed_extension`` settings, with defaults filled in.

    Parameters
    ----------
    cfg : dict
        The full run configuration (or a dataset's stored fingerprint).

    Returns
    -------
    dict or None
        ``{"index": float, "max_wavelength": float or None}``, or None when the option is off.

    Raises
    ------
    ValueError
        For unknown keys or values that make no sense.
    """
    raw = cfg.get("sed_extension")
    if raw is None or raw is False:
        return None
    if raw is True:
        raw = {}
    if not isinstance(raw, dict):
        raise ValueError(f"sed_extension must be true, false or a mapping, not {raw!r}")
    unknown = set(raw) - {"index", "max_wavelength"}
    if unknown:
        raise ValueError(f"sed_extension: unknown keys {sorted(unknown)}")
    index = float(raw.get("index", 2.0))
    if index <= 0:
        raise ValueError("sed_extension.index must be positive (the tail must fall)")
    wmax = raw.get("max_wavelength")
    return {"index": index, "max_wavelength": None if wmax is None else float(wmax)}


def apply_sed_extension(spec: Any, cfg: dict) -> None:
    """Give a built model the red tail and the wider band test, if the run asks for it.

    Sets ``spec.sed_extension`` (the settings) and ``spec.model_wave_range`` (the model's own
    range, used for ``SIM_SEDEXT``); ``spec.wave_range`` then reaches ``max_wavelength``.

    Parameters
    ----------
    spec : ModelSpec
        A model from :func:`elynx.models.factory.build_model`.
    cfg : dict
        The full run configuration.

    Returns
    -------
    None
    """
    settings = sed_extension_settings(cfg)
    if settings is None:
        return
    spec.model._wave_extrap_after = RedPowerLawTail(settings["index"])
    own = spec.wave_range
    top = settings["max_wavelength"] or np.inf

    def wave_range(p: dict) -> tuple[float, float]:
        lo, hi = own(p)
        return (lo, max(hi, top))

    spec.model_wave_range = own
    spec.wave_range = wave_range
    spec.sed_extension = settings


def extended_share(pb: Any, z: float, red_edge: float) -> float:
    """Share of a band's transmission past the model's red edge at redshift ``z``.

    Weighted as in :func:`elynx.simulate.passband_rest_ok`.

    Parameters
    ----------
    pb : Passband
    z : float
    red_edge : float
        The model's last rest-frame wavelength [Angstrom].

    Returns
    -------
    float
        From 0 (band inside the model) to 1.
    """
    waves = pb.waves
    trans = pb.normalized_system_response[:, 1]
    tot = np.trapezoid(trans, waves)
    if tot <= 0:
        return 0.0
    past = waves / (1.0 + z) > red_edge
    return float(np.trapezoid(trans * past, waves) / tot)
