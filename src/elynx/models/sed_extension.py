"""Extend model spectra past their red edge, so infrared bands are kept (run option).

Without this option a band is dropped for an object when the model covers less than
``min_band_coverage`` of it at the object's redshift. With ``sed_extension`` in the run file,
the spectrum beyond the model's last wavelength is a power-law tail matched to the model's mean
flux over the last ~100 Angstrom::

    f_nu(lambda) = f_nu(edge) * (lambda / edge) ** (-index)

``index: 2`` (the default) is the Rayleigh-Jeans tail of a blackbody; ``index: 1.2`` matches
real Type II supernovae at 3-5 micron in their first two months (issue #124). Bands are then
kept when enough of them lies inside [model's blue edge, ``max_wavelength``] (rest frame), and
each point of PHOT gets ``SIM_SEDEXT``: the share of the band's transmission that fell past the
model's red edge (0 = all inside the model). The blue edge is unchanged.

With ``late_shape`` (issue #124), supernovae get a measured late-phase shape past 2 micron on top
of the tail: the median JWST NIRSpec spectrum of SN 2021aefx (SN Ia) or of three Type II SNe at
250-400 days (``late_ir_shapes.csv``, from ``scripts/build_late_ir_shapes.py``), blended in from
``late_start`` to ``late_full`` rest-frame days after the model's t0. The tail's power law is
kept as the reference, so the shape only adds the lines and bumps a smooth tail misses.

Off by default; run files without the key give exactly the same results as before.
"""

from __future__ import annotations

import re
from functools import lru_cache
from importlib import resources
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


#: The shape's reference wavelength [Angstrom]: the shapes are 1 there, and nothing changes bluer.
LATE_REF = 20000.0
#: Default late-shape ramp, rest-frame days after t0.
LATE_START, LATE_FULL = 100.0, 230.0
#: Which classes get which shape. Interacting SNe (IIn, Ibn, Icn, CSM) and non-SN classes get none.
LATE_CLASSES = (
    ("Ia", re.compile(r"^SNIa(?!.*CSM)|^SNIax")),
    ("II", re.compile(r"^SNI(?:I|b|c)(?!n)(?!.*CSM)")),
)


@lru_cache(maxsize=1)
def late_shapes() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The late-phase shapes shipped with elynx.

    Returns
    -------
    dict
        Shape name ("Ia", "II") -> (rest wavelength [Angstrom], f_nu relative to 2 micron).
    """
    text = resources.files("elynx.models").joinpath("late_ir_shapes.csv").read_text()
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    head = rows[0].split(",")
    data = np.array([[float(v) for v in ln.split(",")] for ln in rows[1:]])
    return {name: (data[:, 0], data[:, i]) for i, name in enumerate(head) if i > 0}


def late_shape_name(class_name: str) -> str | None:
    """The late-phase shape a class gets, or None.

    Parameters
    ----------
    class_name : str

    Returns
    -------
    str or None
        "Ia", "II" or None.
    """
    for shape, pattern in LATE_CLASSES:
        if pattern.search(class_name):
            return shape
    return None


def late_excess(shape: str, index: float, waves: np.ndarray, ref: float) -> np.ndarray:
    """How much brighter the late shape is than the power-law tail, relative to ``ref``.

    Parameters
    ----------
    shape : str
        "Ia" or "II".
    index : float
        The tail's power-law index.
    waves : ndarray
        Rest wavelengths [Angstrom].
    ref : float
        Where the factor is 1: the larger of the model's red edge and 2 micron [Angstrom].

    Returns
    -------
    ndarray
        Factor for each wavelength: 1 at and below ``ref``; past the shape's last wavelength it
        stays at its last value (the tail's power law continues).
    """
    w, f = late_shapes()[shape]

    def e(x: np.ndarray) -> np.ndarray:
        x = np.clip(x, LATE_REF, w[-1])
        return np.interp(x, w, f) / (x / LATE_REF) ** (-index)

    waves = np.asarray(waves, float)
    out = e(waves) / e(np.array([ref]))
    return np.where(waves > ref, out, 1.0)


class LateShapeSED:
    """``compute_sed_with_extrapolation`` with the late-phase shape on the red tail.

    Parameters
    ----------
    model : object
        The LightCurveLynx model (its own method is kept and called first).
    shape : str
        "Ia" or "II".
    index : float
        The tail's power-law index.
    start, full : float
        Rest-frame days after t0 where the shape starts to blend in and where it is fully in.
    """

    def __init__(self, model: Any, shape: str, index: float, start: float, full: float):
        self.model = model
        self.inner = model.compute_sed_with_extrapolation
        self.shape, self.index, self.start, self.full = shape, index, start, full

    def __call__(self, times: Any, wavelengths: Any, graph_state: Any, **kwargs: Any) -> Any:
        """The model's SED, with the late shape past max(red edge, 2 micron).

        Parameters
        ----------
        times : ndarray
            Rest-frame times [MJD].
        wavelengths : ndarray
            Rest-frame wavelengths [Angstrom].
        graph_state : GraphState
        **kwargs
            Passed on.

        Returns
        -------
        ndarray
            T x N fluxes [nJy].
        """
        flux = self.inner(times, wavelengths, graph_state, **kwargs)
        edge = self.model.maxwave(graph_state=graph_state)
        waves = np.asarray(wavelengths, float)
        if edge is None or not np.any(waves > max(edge, LATE_REF)):
            return flux
        t0 = self.model.get_local_params(graph_state).get("t0") or 0.0
        phase = np.asarray(times, float) - float(t0)
        weight = np.clip((phase - self.start) / max(self.full - self.start, 1e-9), 0.0, 1.0)
        if not np.any(weight > 0):
            return flux
        excess = late_excess(self.shape, self.index, waves, max(float(edge), LATE_REF))
        return flux * (1.0 + weight[:, None] * (excess[None, :] - 1.0))


def sed_extension_settings(cfg: dict) -> dict | None:
    """The run's ``sed_extension`` settings, with defaults filled in.

    Parameters
    ----------
    cfg : dict
        The full run configuration (or a dataset's stored fingerprint).

    Returns
    -------
    dict or None
        ``{"index": float, "max_wavelength": float or None}``, plus ``late_shape``
        (``{"start": days, "full": days}``) when that is on; None when the option is off.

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
    unknown = set(raw) - {"index", "max_wavelength", "late_shape"}
    if unknown:
        raise ValueError(f"sed_extension: unknown keys {sorted(unknown)}")
    index = float(raw.get("index", 2.0))
    if index <= 0:
        raise ValueError("sed_extension.index must be positive (the tail must fall)")
    wmax = raw.get("max_wavelength")
    out: dict[str, Any] = {"index": index, "max_wavelength": None if wmax is None else float(wmax)}
    late = raw.get("late_shape")
    if late is not None and late is not False:
        # only added when on, so the settings (part of the dataset's fingerprint) of earlier
        # runs are unchanged
        late = {} if late is True else late
        if not isinstance(late, dict) or set(late) - {"start", "full"}:
            raise ValueError("sed_extension.late_shape must be true or {start: days, full: days}")
        start, full = float(late.get("start", LATE_START)), float(late.get("full", LATE_FULL))
        if full < start:
            raise ValueError("sed_extension.late_shape: full must not be before start")
        out["late_shape"] = {"start": start, "full": full}
    return out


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
    late = settings.get("late_shape")
    shape = late_shape_name(spec.name) if late else None
    if late and shape and hasattr(spec.model, "compute_sed_with_extrapolation"):
        spec.model.compute_sed_with_extrapolation = LateShapeSED(
            spec.model, shape, settings["index"], late["start"], late["full"]
        )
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
