"""Loading of SNANA SED libraries (SIMSED and NON1ASED) into LightCurveLynx models.

Both formats store, per template, a 3-column table (rest-frame phase [days], rest-frame
wavelength [A], F_lambda).  SIMSED libraries list templates and their physical
parameters in ``SED.INFO`` (with a global ``FLUX_SCALE``); NON1ASED libraries list
templates and their sub-type in ``NON1A.LIST``.

Parsing hundreds of gzipped ASCII files is slow, so each library is cached once as a
compressed ``.npz`` in ``data/derived/sedcache``.
"""

from __future__ import annotations

import gzip
import inspect
import logging
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import sncosmo
from astropy import units as u
from lightcurvelynx.astro_utils.unit_utils import flam_to_fnu
from lightcurvelynx.models.sed_template_model import MultiSEDTemplateModel, SEDTemplate
from scipy.interpolate import RectBivariateSpline

from elynx import DATA_DIR

if TYPE_CHECKING:
    from typing import Any

logger = logging.getLogger(__name__)

_C_AA_S = 2.99792458e18  # speed of light in Angstrom / s


@dataclass
class TemplateLibrary:
    """A set of SED templates: rest frame, F_lambda at 10 pc after ``flux_scale``.

    Parameters
    ----------
    name : str
    phases : list of numpy.ndarray
        Rest-frame days of each template.
    waves : list of numpy.ndarray
        Wavelengths [Angstrom] of each template.
    fluxes : list of numpy.ndarray
        [phase, wave] flux of each template.
    params : pandas.DataFrame
        One row of parameters per template.
    flux_scale : float, default 1.0
    peak_absmag_b, peak_phase_b : numpy.ndarray, optional
        Filled by :meth:`compute_peak_absmag`.
    raw_flux_scale : float, default 1.0
        The FLUX_SCALE the files asked for. Kept for reference only: the stored fluxes are
        already multiplied by it.
    """

    name: str
    phases: list  # list of 1-D arrays
    waves: list  # list of 1-D arrays
    fluxes: list  # list of 2-D arrays (phase x wave)
    params: pd.DataFrame
    flux_scale: float = 1.0
    peak_absmag_b: np.ndarray | None = None
    peak_phase_b: np.ndarray | None = None
    raw_flux_scale: float = 1.0

    def __len__(self):
        return len(self.fluxes)

    @property
    def wave_range(self) -> tuple[float, float]:
        """(shortest, longest) wavelength [Angstrom] over all templates."""
        return float(min(w[0] for w in self.waves)), float(max(w[-1] for w in self.waves))

    def sed_templates(self) -> list[SEDTemplate]:
        """The templates as LightCurveLynx SED templates (linear interpolation).

        Returns
        -------
        list of SEDTemplate
        """
        return [
            grid_sed_template(ph, wv, fl)
            for ph, wv, fl in zip(self.phases, self.waves, self.fluxes, strict=True)
        ]

    def compute_peak_absmag(self, band: str = "bessellb") -> None:
        """Peak rest-frame AB magnitude of each template, at 10 pc after ``flux_scale``.

        Sets ``peak_absmag_b`` and ``peak_phase_b``.

        Parameters
        ----------
        band : str, default "bessellb"
            sncosmo band name.
        """
        self.peak_absmag_b, self.peak_phase_b = self.peak_absmag(band)

    def peak_absmag(self, band: str) -> tuple[np.ndarray, np.ndarray]:
        """Peak rest-frame AB magnitude (at 10 pc) and its phase for each template, in any band.

        Parameters
        ----------
        band : str
            sncosmo band name.

        Returns
        -------
        mags, phases : numpy.ndarray
        """
        bp = sncosmo.get_bandpass(band)
        mags, phs = [], []
        for ph, wv, fl in zip(self.phases, self.waves, self.fluxes, strict=True):
            trans = np.interp(wv, bp.wave, bp.trans, left=0.0, right=0.0)
            num = np.trapezoid(fl * self.flux_scale * trans * wv, wv, axis=1)
            den = np.trapezoid(trans * _C_AA_S / wv, wv)
            with np.errstate(divide="ignore", invalid="ignore"):
                m = -2.5 * np.log10(num / den) - 48.6
            m[~np.isfinite(m)] = 99.0
            k = int(np.argmin(m))
            mags.append(m[k])
            phs.append(ph[k])
        return np.array(mags), np.array(phs)


def _direct_constructor() -> bool:
    """Whether ``SEDTemplate`` takes a (phase x wavelength) grid itself (LightCurveLynx > 0.8.5).

    LightCurveLynx PR #1123 (from elynx's request, their issue #1122) lets the constructor take
    ``times`` and ``wavelengths`` with a value grid, without the three-column round trip.
    """
    return "wavelengths" in inspect.signature(SEDTemplate.__init__).parameters


def grid_sed_template(phases: np.ndarray, waves: np.ndarray, flux: np.ndarray) -> SEDTemplate:
    """A LightCurveLynx ``SEDTemplate`` (linear, not periodic) built straight from a grid.

    Gives the template the three-column ``SEDTemplate`` constructor gives, without its round
    trip through a three-column table. In LightCurveLynx 0.8.3 and 0.8.4 that round trip looked
    up every grid cell's row and column one at a time, which took 6-15 minutes for the largest
    libraries (KN_K17, SNIax; issue #41). 0.8.5 vectorized it (their PR #1112) but still sorts
    every cell three times: building all SNIax templates takes 42 s there against 3.9 s here,
    KN_K17 136 s against 9.9 s (issue #102).

    With a LightCurveLynx whose constructor takes the grid itself (their PR #1123, after 0.8.5)
    that constructor is used. With older versions this sets the attributes ``SEDTemplate``'s
    constructor sets (checked in ``tests/test_fast_templates.py``, which fails if LightCurveLynx
    changes them).

    Parameters
    ----------
    phases, waves : numpy.ndarray
        Rest-frame days and wavelengths [Angstrom].
    flux : numpy.ndarray
        [phase, wave] values.

    Axes that are not strictly increasing are sorted; for a repeated phase or wavelength the
    first one is kept, with a warning (as LightCurveLynx's three-column constructor does).

    Returns
    -------
    SEDTemplate

    Raises
    ------
    ValueError
        If the grid has the wrong shape.
    """
    phases, waves = np.asarray(phases, float), np.asarray(waves, float)
    flux = np.asarray(flux, float)
    if flux.shape != (len(phases), len(waves)):
        raise ValueError(f"flux shape {flux.shape} does not match ({len(phases)}, {len(waves)})")
    if np.any(np.diff(phases) <= 0) or np.any(np.diff(waves) <= 0):
        # sorted, first of any repeated value (np.unique gives each value's first position)
        up, ip = np.unique(phases, return_index=True)
        uw, iw = np.unique(waves, return_index=True)
        if len(up) < len(phases) or len(uw) < len(waves):
            warnings.warn(
                "Duplicate phase/wavelength pairs found; keeping the first value.",
                UserWarning,
                stacklevel=2,
            )
        phases, waves, flux = up, uw, flux[np.ix_(ip, iw)]
    if _direct_constructor():
        return SEDTemplate(
            flux, times=phases, wavelengths=waves, interpolation_type="linear", periodic=False
        )
    tpl = SEDTemplate.__new__(SEDTemplate)
    # the attributes SEDTemplate.__init__ sets (sed_data_t0 = 0, no baseline, not periodic)
    tpl.phases, tpl.wavelengths = phases, waves
    tpl.times = phases - 0.0
    tpl.baseline = None
    tpl.baseline_interp = None  # read by evaluate_sed after LightCurveLynx PR #1123
    tpl.period = None
    tpl._interpolation_type = "linear"
    tpl.interp = RectBivariateSpline(phases, waves, flux, kx=1, ky=1)
    return tpl


def _read_table(path: Path) -> np.ndarray:
    if not path.exists() and path.with_suffix(path.suffix + ".gz").exists():
        path = path.with_suffix(path.suffix + ".gz")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt") as fh:
        data = np.loadtxt(fh, comments="#", usecols=(0, 1, 2))
    return data


def _to_grid(data: np.ndarray):
    phases = np.unique(data[:, 0])
    waves = np.unique(data[:, 1])
    grid = np.zeros((len(phases), len(waves)))
    ip = np.searchsorted(phases, data[:, 0])
    iw = np.searchsorted(waves, data[:, 1])
    grid[ip, iw] = data[:, 2]
    return phases, waves, grid


def _parse_simsed_info(path: Path):
    files, rows, flux_scale, parnames = [], [], 1.0, None
    with open(path) as fh:
        for line in fh:
            line = line.split("#")[0].strip()
            if not line:
                continue
            key, _, rest = line.partition(":")
            key = key.strip().upper()
            toks = rest.split()
            if key == "FLUX_SCALE":
                flux_scale = float(toks[0])
            elif key == "PARNAMES":
                parnames = toks
            elif key == "SED":
                files.append(toks[0])
                rows.append([float(t) for t in toks[1:]])
    ncol = max(len(r) for r in rows) if rows else 0
    if parnames is None or len(parnames) != ncol:
        parnames = (parnames or []) + [f"PAR{i}" for i in range(len(parnames or []), ncol)]
        parnames = parnames[:ncol]
    params = pd.DataFrame(rows, columns=parnames)
    params.insert(0, "file", files)
    return files, params, flux_scale


def _parse_non1a_list(path: Path):
    files, rows = [], []
    with open(path) as fh:
        for line in fh:
            toks = line.split()
            if len(toks) >= 4 and toks[0].upper().startswith("NON1A"):
                files.append(toks[3])
                rows.append({"file": toks[3], "index": int(toks[1]), "subtype": toks[2]})
    return files, pd.DataFrame(rows), 1.0


def load_library(rel_path: str, kind: str = "simsed", use_cache: bool = True) -> TemplateLibrary:
    """Load an SNANA SED library from ``data/<rel_path>`` (cached after the first read).

    Parameters
    ----------
    rel_path : str
        Folder of the library, relative to ``data/``.
    kind : {"simsed", "non1a"}, default "simsed"
    use_cache : bool, default True

    Returns
    -------
    TemplateLibrary
    """
    lib_dir = DATA_DIR / rel_path
    name = lib_dir.name
    cache = DATA_DIR / "derived" / "sedcache" / f"{name}.npz"
    if kind == "simsed":
        files, params, flux_scale = _parse_simsed_info(lib_dir / "SED.INFO")
    elif kind == "non1a":
        files, params, flux_scale = _parse_non1a_list(lib_dir / "NON1A.LIST")
    else:
        raise ValueError(f"Unknown library kind {kind}")

    if use_cache and cache.exists():
        z = np.load(cache, allow_pickle=False)
        n = int(z["n"])
        phases = [z[f"p{i}"] for i in range(n)]
        waves = [z[f"w{i}"] for i in range(n)]
        fluxes = [z[f"f{i}"] for i in range(n)]
    else:
        phases, waves, fluxes = [], [], []
        for i, f in enumerate(files):
            p, w, g = _to_grid(_read_table(lib_dir / f))
            phases.append(p)
            waves.append(w)
            # apply FLUX_SCALE before down-casting (raw MOSFiT values overflow float32)
            fluxes.append((g * flux_scale).astype(np.float32))
            if (i + 1) % 100 == 0:
                logger.info(f"{name}: parsed {i + 1}/{len(files)} templates")
        if use_cache:
            cache.parent.mkdir(parents=True, exist_ok=True)
            arrays: dict[str, Any] = {"n": len(files)}
            for i in range(len(files)):
                arrays[f"p{i}"], arrays[f"w{i}"], arrays[f"f{i}"] = phases[i], waves[i], fluxes[i]
            np.savez_compressed(cache, **arrays)

    # fluxes are stored already multiplied by FLUX_SCALE
    lib = TemplateLibrary(name, phases, waves, [f.astype(float) for f in fluxes], params, 1.0)
    lib.raw_flux_scale = flux_scale
    lib.compute_peak_absmag()
    return lib


class ScaledTemplateModel(MultiSEDTemplateModel):
    """SED-template model with a per-object magnitude offset.

    Template fluxes are rest-frame F_lambda at 10 pc (times the library ``flux_scale``).
    Per-object parameters: ``selected_template`` (template index), ``mag_offset`` (magnitudes
    added to the template; 0 = the library's physical value), ``distance`` (luminosity distance
    [pc]), ``redshift``, ``t0`` (template phase 0), ``ra`` and ``dec``.

    Parameters
    ----------
    library : TemplateLibrary
    **kwargs
        As for LightCurveLynx's ``MultiSEDTemplateModel``.
    """

    def __init__(self, library: TemplateLibrary, **kwargs: Any):
        self.library_name = library.name
        self.flux_scale = library.flux_scale
        super().__init__(library.sed_templates(), **kwargs)
        self.add_parameter(
            "mag_offset", 0.0, allow_gradient=False, description="Magnitude offset."
        )

    def compute_sed(
        self, times: np.ndarray, wavelengths: np.ndarray, graph_state: Any
    ) -> np.ndarray:
        """The SED at some times and wavelengths, scaled by the offset and distance.

        Parameters
        ----------
        times, wavelengths : numpy.ndarray
            Rest-frame days and Angstrom.
        graph_state : GraphState
            The objects' parameters.

        Returns
        -------
        numpy.ndarray
            f_nu [nJy].
        """
        flam = super().compute_sed(times, wavelengths, graph_state)
        dist = self.get_param(graph_state, "distance")
        scale = (
            self.flux_scale
            * 10 ** (-0.4 * self.get_param(graph_state, "mag_offset"))
            * (10.0 / dist) ** 2
        )
        return flam_to_fnu(
            flux_flam=flam * scale,
            wavelengths=wavelengths,
            wave_unit=u.AA,
            flam_unit=u.erg / u.s / u.cm**2 / u.AA,
            fnu_unit=u.nJy,
        )


def library_from_sncosmo(
    sources: list[str],
    name: str = "sncosmo",
    phase_range: tuple[float, float] | None = None,
    wave_range: tuple[float, float] | None = None,
) -> TemplateLibrary:
    """A template library from sncosmo ``TimeSeriesSource`` models.

    The normalisation is arbitrary: use the class ``normalize`` option to set the luminosity
    function.

    Parameters
    ----------
    sources : list of str
        sncosmo source names; ``name@version`` picks a version (for example ``snana-2004hx@2.0``,
        Pierel et al. 2018).
    name : str, default "sncosmo"
    phase_range, wave_range : tuple of float, optional
        Cut the templates to these ranges.

    Returns
    -------
    TemplateLibrary
    """
    reg = sncosmo.registry._get_registry(sncosmo.Source).get_loaders_metadata()
    types = {m["name"]: m.get("type", "") for m in reg}
    phases, waves, fluxes, rows = [], [], [], []
    for k, src_name in enumerate(sources):
        base, _, version = src_name.partition("@")
        src = sncosmo.get_source(base, version=version or None)
        ph = np.asarray(src._phase, float)
        wv = np.asarray(src._wave, float)
        if phase_range is not None:
            ph = ph[(ph >= phase_range[0]) & (ph <= phase_range[1])]
        if wave_range is not None:
            wv = wv[(wv >= wave_range[0]) & (wv <= wave_range[1])]
        fl = np.clip(np.asarray(src.flux(ph, wv), float), 0.0, None)
        peak = fl.max()
        phases.append(ph)
        waves.append(wv)
        fluxes.append(fl / peak if peak > 0 else fl)  # arbitrary units: rescaled by ``normalize``
        rows.append({"file": src_name, "index": k, "subtype": str(types.get(base, src_name))})
    lib = TemplateLibrary(name, phases, waves, fluxes, pd.DataFrame(rows), 1.0)
    lib.raw_flux_scale = 1.0
    lib.compute_peak_absmag()
    return lib
