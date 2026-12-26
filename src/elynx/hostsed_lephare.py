"""Host-galaxy spectra rebuilt from LePhare's BC03 best fits in COSMOS2020 (issue #115).

COSMOS2020 (Weaver et al. 2022) derived stellar masses with LePhare and a library of 12
Bruzual & Charlot (2003) templates with a Chabrier IMF, "the same configuration as COSMOS2015"
(Laigle et al. 2016): exponentially declining and delayed star-formation histories, solar and
sub-solar metallicity, 43 ages, two dust laws (Calzetti et al. 2000 and a lambda^-0.9 curve,
Arnouts et al. 2013) with E(B-V) up to 0.7, and emission lines from the UV light (Ilbert et al.
2009, LePhare's ``EMP_UV``). The catalogue gives each galaxy's best fit: ``lp_model``,
``lp_age``, ``lp_dust`` (E(B-V)) and ``lp_attenuation`` (the law). This module rebuilds that
spectrum.

Templates and dust laws come from the LePhare data repository
(``scripts/fetch_lephare_bc03.py``, into ``$ELYNX_DATA_DIR/lephare``).

Units: :func:`rest_fnu` gives the rest-frame f_nu [microjansky] at 10 pc of one solar mass of
stars formed. A galaxy's observed spectrum is ``scale * rest_fnu(lambda_obs / (1 + z))`` times
the intergalactic transmission, where ``scale`` = mass x (1 + z) x (10 pc / D_L)^2 is fitted to
its photometry (``scripts/fit_host_seds_lephare.py``). This is the same convention as the EAZY
weights in :mod:`elynx.hostsed`, so moving a host to another redshift scales it the same way.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

#: Template list of COSMOS2020's BC03 library; ``lp_model`` = 1 + its index here.
LIST_FILE = "BC03COMB_MOD.list"
#: Dust laws by ``lp_attenuation``: 0 Calzetti et al. 2000, 1 Arnouts et al. 2013 (lambda^-0.9).
LAW_FILES = {0: "SB_calzetti.dat", 1: "extlaw_0.9.dat"}
#: Columns of a LePhare host spectrum, in HEAD and in the fit file.
PARAM_COLUMNS = ("model", "age", "ebv", "law", "scale")
HEAD_COLUMNS = tuple(f"SIM_HOSTSED_LP_{c.upper()}" for c in PARAM_COLUMNS)

_C_AA = 2.99792458e18  # speed of light [Angstrom/s]
_LSUN = 3.826e33  # erg/s, as LePhare
_PC_CM = 3.08568e18
_FLUX10 = _LSUN / (4.0 * np.pi * (10.0 * _PC_CM) ** 2)  # Lsun/A -> erg/s/cm2/A at 10 pc

# Emission lines (LePhare src/lib/emission_lines.h, MIT licence): rest wavelength [A] and
# flux relative to H-beta (``empirical_ratio``: Ilbert et al. 2009, updated by I. Davidzon 2017).
_LINES = np.array(
    [
        (1215.67, 22.2),  # Ly-alpha
        (3726.04, 1.425),  # [OII]
        (3728.8, 1.425),  # [OII]
        (4861.352, 1.0),  # H-beta
        (4958.911, 0.38),  # [OIII]
        (5006.843, 1.14),  # [OIII]
        (6562.787, 2.85),  # H-alpha
        (6583.461, 0.86),  # [NII]
    ]
)


def data_dir() -> Path:
    """Folder with the LePhare templates and dust laws.

    Returns
    -------
    Path
        ``$ELYNX_DATA_DIR/lephare``.
    """
    from elynx import DATA_DIR

    return DATA_DIR / "lephare"


def model_files(folder: str | None = None) -> list[str]:
    """Template file names in ``lp_model`` order (1-based in the catalogue).

    Parameters
    ----------
    folder : str or None, default None
        Template folder; None: :func:`data_dir`.

    Returns
    -------
    list of str
    """
    d = Path(folder) if folder else data_dir()
    path = d / LIST_FILE
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/fetch_lephare_bc03.py first")
    out = []
    for line in path.read_text().splitlines():
        if line.strip() and not line.startswith("#"):
            out.append(Path(line.split()[0]).name)
    return out


@lru_cache(maxsize=16)
def load_template(model: int, folder: str | None = None) -> tuple:
    """One BC03 template (LePhare's ASCII ``.ised`` format).

    Parameters
    ----------
    model : int
        ``lp_model`` (1-12).
    folder : str or None, default None
        Template folder; None: :func:`data_dir`.

    Returns
    -------
    ages : numpy.ndarray
        Ages [yr], shape (n_age,).
    wave : numpy.ndarray
        Rest-frame wavelengths [Angstrom], shape (n_wave,).
    flam : numpy.ndarray
        L_lambda [L_sun / Angstrom] per solar mass formed, shape (n_age, n_wave).
    mstar : numpy.ndarray
        Mass in stars (living stars and remnants) at each age [M_sun] per solar mass formed,
        the mass LePhare reports, shape (n_age,).
    """
    d = Path(folder) if folder else data_dir()
    lines = (d / model_files(folder)[int(model) - 1]).read_text().splitlines()
    n_age = int(lines[0].split()[0])
    # header text lines (model description) end before the wavelength block
    last = max(i for i, s in enumerate(lines) if re.search(r"[A-DF-Za-df-z]", s))
    ages = np.array(" ".join(lines[: last + 1]).split()[1 : 1 + n_age], float)
    nums = np.array(" ".join(lines[last + 1 :]).split(), float)
    n_wave = int(nums[0])
    wave = nums[1 : 1 + n_wave]
    p = 1 + n_wave
    flam = np.empty((n_age, n_wave))
    for a in range(n_age):
        n = int(nums[p])
        flam[a] = nums[p + 1 : p + 1 + n]
        p += 1 + n
        p += 1 + int(nums[p])  # extra values per age (not used)
    # tables per age after the spectra: bolometric luminosity, then mass in stars, ...
    p += 1 + int(nums[p])
    mstar = nums[p + 1 : p + 1 + n_age].copy()
    return ages, wave, flam, mstar


@lru_cache(maxsize=4)
def dust_curve(law: int, folder: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """A dust law k(lambda) = A_lambda / E(B-V).

    Parameters
    ----------
    law : int
        ``lp_attenuation`` (0 or 1, :data:`LAW_FILES`).
    folder : str or None, default None
        Folder; None: :func:`data_dir`.

    Returns
    -------
    wave, k : numpy.ndarray
        Wavelength [Angstrom] and k(lambda).
    """
    d = Path(folder) if folder else data_dir()
    t = np.loadtxt(d / LAW_FILES[int(law)])
    order = np.argsort(t[:, 0])
    return t[order, 0], t[order, 1]


def _continuum(model: int, age: float, folder: str | None) -> tuple[np.ndarray, np.ndarray]:
    """Dust-free L_lambda [L_sun/A per M_sun] at ``age``, interpolated in log age."""
    ages, wave, flam, _ = load_template(model, folder)
    la = np.log10(np.clip(ages, 1.0, None))
    x = np.log10(max(float(age), 1.0))
    j = int(np.clip(np.searchsorted(la, x) - 1, 0, len(la) - 2))
    f = float(np.clip((x - la[j]) / (la[j + 1] - la[j]), 0.0, 1.0))
    return wave, (1.0 - f) * flam[j] + f * flam[j + 1]


def stellar_mass(model: int, age: float, folder: str | None = None) -> float:
    """Mass in stars [M_sun] per solar mass formed, at ``age`` (log-age interpolation).

    A galaxy's stellar mass is ``scale`` / ((1 + z) (10 pc / D_L)^2) times this.

    Parameters
    ----------
    model : int
        ``lp_model`` (1-12).
    age : float
        Age [yr].
    folder : str or None, default None
        Template folder; None: :func:`data_dir`.

    Returns
    -------
    float
    """
    ages, _, _, mstar = load_template(model, folder)
    la = np.log10(np.clip(ages, 1.0, None))
    return float(np.interp(np.log10(max(float(age), 1.0)), la, mstar))


def _band_mean(wave: np.ndarray, flam: np.ndarray, lo: float, hi: float) -> float:
    """Integral of f_lambda between lo and hi [A] (LePhare's ``integrate``)."""
    g = np.linspace(lo, hi, 200)
    return float(np.trapezoid(np.interp(g, wave, flam), g))


def line_fluxes(wave: np.ndarray, flam10: np.ndarray) -> np.ndarray:
    """Emission-line fluxes from the dust-free continuum (LePhare ``EMP_UV``).

    Parameters
    ----------
    wave : numpy.ndarray
        Rest wavelengths [Angstrom].
    flam10 : numpy.ndarray
        Dust-free f_lambda [erg/s/cm2/A] at 10 pc.

    Returns
    -------
    numpy.ndarray
        Line fluxes [erg/s/cm2] at 10 pc, in the order of the internal line list; zeros for
        galaxies with NUV - r >= 4.
    """
    conv = 4.0 * np.pi * 100.0 * _PC_CM**2  # LePhare's fluxconv
    luv = _band_mean(wave, flam10, 2100.0, 2500.0) * 2300.0**2 / 400.0 / _C_AA * conv
    lopt = _band_mean(wave, flam10, 5500.0, 6500.0) * 6000.0**2 / 1000.0 / _C_AA * conv
    if luv <= 0 or lopt <= 0:
        return np.zeros(len(_LINES))
    m_nuv = -2.5 * np.log10(luv) + 51.59
    nuvr = -2.5 * (np.log10(luv) - np.log10(lopt))
    if nuvr >= 4:
        return np.zeros(len(_LINES))
    hbeta = 10 ** (-0.4 * m_nuv - 6.224) / 2.85
    return hbeta * _LINES[:, 1]


def _add_lines(wave: np.ndarray, flam: np.ndarray, fluxes: np.ndarray) -> np.ndarray:
    """Add lines as narrow peaks on the template grid, keeping each line's flux."""
    out = flam.copy()
    width = np.gradient(wave)
    for (lam, _), f in zip(_LINES, fluxes, strict=True):
        if f > 0 and wave[0] < lam < wave[-1]:
            i = int(np.argmin(np.abs(wave - lam)))
            out[i] += f / width[i]
    return out


def rest_flam(
    model: int, age: float, ebv: float, law: int, lines: bool = True, folder: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """A LePhare best-fit spectrum in the rest frame, at 10 pc, per solar mass formed.

    Parameters
    ----------
    model : int
        ``lp_model`` (1-12).
    age : float
        ``lp_age`` [yr].
    ebv : float
        ``lp_dust``, E(B-V).
    law : int
        ``lp_attenuation`` (0: Calzetti, 1: lambda^-0.9).
    lines : bool, default True
        Add emission lines (LePhare ``EMP_UV``).
    folder : str or None, default None
        Template folder; None: :func:`data_dir`.

    Returns
    -------
    wave : numpy.ndarray
        Rest wavelengths [Angstrom].
    flam : numpy.ndarray
        f_lambda [erg/s/cm2/A] at 10 pc.
    """
    wave, lsun = _continuum(model, age, folder)
    flam = lsun * _FLUX10
    fl = line_fluxes(wave, flam) if lines else np.zeros(len(_LINES))
    if ebv > 1e-20:
        kw, k = dust_curve(law, folder)
        flam = flam * 10 ** (-0.4 * ebv * np.interp(wave, kw, k, left=0.0, right=0.0))
        k_line = np.interp(_LINES[:, 0], kw, k, left=0.0, right=0.0)
        fl = fl * 10 ** (-0.4 * ebv * k_line)
        fl[0] *= 0.445 * 10 ** (-0.4 * ebv * 13.8)  # Ly-alpha escape (Hayes et al. 2011)
    return wave, _add_lines(wave, flam, fl)


@lru_cache(maxsize=4096)
def _rest_fnu_cached(
    model: int, age: float, ebv: float, law: int, lines: bool, folder: str | None
) -> tuple[np.ndarray, np.ndarray]:
    wave, flam = rest_flam(model, age, ebv, law, lines, folder)
    return wave, flam * wave**2 / _C_AA * 1e29


def rest_fnu(
    model: int, age: float, ebv: float, law: int, lines: bool = True, folder: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`rest_flam` as f_nu [microjansky] at 10 pc per solar mass formed (cached).

    Parameters
    ----------
    model, age, ebv, law, lines, folder
        As :func:`rest_flam`.

    Returns
    -------
    wave : numpy.ndarray
        Rest wavelengths [Angstrom].
    fnu : numpy.ndarray
        f_nu [microjansky].
    """
    return _rest_fnu_cached(int(model), float(age), round(float(ebv), 4), int(law), lines, folder)


def host_sed(
    params: dict | tuple,
    z: float,
    wave: np.ndarray | None = None,
    frame: str = "observed",
    igm: bool = True,
    folder: str | None = None,
) -> np.ndarray:
    """A host galaxy's observed spectrum from its LePhare parameters.

    Parameters
    ----------
    params : dict or tuple
        ``model``, ``age``, ``ebv``, ``law`` and ``scale`` (:data:`PARAM_COLUMNS` order for a
        tuple). ``scale`` already includes the distance and redshift (see the module notes).
    z : float
        The host's redshift.
    wave : numpy.ndarray or None, default None
        Wavelengths [Angstrom] in the frame given by ``frame``; None:
        :data:`elynx.hostsed.SPECTRUM_WAVE`.
    frame : {"observed", "rest"}, default "observed"
        Whether ``wave`` is observed or rest-frame. The flux is always the observed f_nu.
    igm : bool, default True
        Apply intergalactic absorption blueward of Lyman alpha.
    folder : str or None, default None
        Template folder; None: :func:`data_dir`.

    Returns
    -------
    numpy.ndarray
        Observed f_nu [microjansky]; NaN when a parameter is missing.
    """
    from elynx.hostsed import SPECTRUM_WAVE, igm_transmission

    if frame not in ("observed", "rest"):
        raise ValueError("frame must be 'observed' or 'rest'")
    p = dict(zip(PARAM_COLUMNS, params, strict=True)) if not isinstance(params, dict) else params
    wave = SPECTRUM_WAVE if wave is None else np.asarray(wave, float)
    vals = [float(p[c]) for c in PARAM_COLUMNS]
    if not all(np.isfinite(vals)) or vals[0] < 1 or vals[4] <= 0:
        return np.full(wave.shape, np.nan)
    rest = wave if frame == "rest" else wave / (1.0 + z)
    tw, fnu = rest_fnu(int(vals[0]), vals[1], vals[2], int(vals[3]), True, folder)
    model = vals[4] * np.interp(rest, tw, fnu, left=0.0, right=0.0)
    if igm:
        model = model * igm_transmission(rest * (1.0 + z), z)
    return model


# ---------------------------------------------------------------------------------------------
# Per-object columns in datasets
# ---------------------------------------------------------------------------------------------

#: Fit file in ``$ELYNX_DATA_DIR/hosts`` (``scripts/fit_host_seds_lephare.py``).
FIT_FILE = "cosmos2020_lephare_seds.parquet"


@lru_cache(maxsize=2)
def load_fit(path: str | None = None) -> pd.DataFrame:
    """The rebuilt LePhare fits of the host-library galaxies.

    Parameters
    ----------
    path : str or None, default None
        Fit file; None: ``$ELYNX_DATA_DIR/hosts/cosmos2020_lephare_seds.parquet``.

    Returns
    -------
    pandas.DataFrame
        Indexed by host-library ``id``: ``z``, ``model``, ``age``, ``ebv``, ``law``, ``scale``,
        ``chi2``, ``nbands``, ``logmass``.
    """
    import pandas as pd

    from elynx import DATA_DIR

    p = Path(path) if path is not None else DATA_DIR / "hosts" / FIT_FILE
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found: run scripts/fetch_lephare_bc03.py and "
            "scripts/fit_host_seds_lephare.py first (docs/hosts.md)"
        )
    return pd.read_parquet(p).set_index("id")


def object_columns(
    head: pd.DataFrame, ids: np.ndarray, cosmo: object, fit: pd.DataFrame | None = None
) -> pd.DataFrame:
    """HEAD columns with each object's LePhare host spectrum (``SIM_HOSTSED_LP_*``).

    The host is the library galaxy moved to the object's true redshift, as for the EAZY
    weights (:func:`elynx.hostsed.object_columns`): ``scale`` is multiplied by
    (D_L,lib / D_L)^2 (1 + z) / (1 + z_lib). Objects without a host or a LePhare fit get -999.

    Parameters
    ----------
    head : pandas.DataFrame
        HEAD rows with ``SIM_REDSHIFT_CMB``.
    ids : numpy.ndarray
        Host-library ids of the rows' hosts (-1 or less: none).
    cosmo : astropy.cosmology.FLRW
        The dataset's cosmology.
    fit : pandas.DataFrame or None, default None
        :func:`load_fit`; None: the default file.

    Returns
    -------
    pandas.DataFrame
        :data:`HEAD_COLUMNS`, in the order of ``head``.
    """
    import pandas as pd

    fit = load_fit() if fit is None else fit
    n = len(head)
    vals = np.full((n, len(PARAM_COLUMNS)), -999.0)
    have = ids >= 0
    rows = fit.reindex(ids[have])
    ok = (rows["scale"] > 0).to_numpy() & rows[list(PARAM_COLUMNS)].notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(have)[ok]
    if len(idx):
        r = rows[ok]
        zlib = np.clip(r["z"].to_numpy(float), 1e-4, None)
        zobj = np.clip(head["SIM_REDSHIFT_CMB"].to_numpy(float)[idx], 1e-4, None)
        dl_lib = np.asarray(cosmo.luminosity_distance(zlib).value)  # type: ignore[attr-defined]
        dl_obj = np.asarray(cosmo.luminosity_distance(zobj).value)  # type: ignore[attr-defined]
        move = (dl_lib / dl_obj) ** 2 * (1 + zobj) / (1 + zlib)
        vals[idx] = r[list(PARAM_COLUMNS)].to_numpy(float)
        vals[idx, -1] *= move
    return pd.DataFrame(vals, columns=list(HEAD_COLUMNS), index=head.index)


def has_params(row: Mapping[str, Any]) -> bool:
    """Whether a HEAD row (dict or Series) has a valid LePhare host spectrum.

    Parameters
    ----------
    row : mapping
        HEAD values.

    Returns
    -------
    bool
    """
    try:
        v = [float(row[c]) for c in HEAD_COLUMNS]
    except (KeyError, TypeError, ValueError):
        return False
    return all(np.isfinite(v)) and v[0] >= 1 and v[-1] > 0


def row_params(row: Mapping[str, Any]) -> tuple:
    """The (model, age, ebv, law, scale) of a HEAD row.

    Parameters
    ----------
    row : mapping
        HEAD values with :data:`HEAD_COLUMNS`.

    Returns
    -------
    tuple of float
    """
    return tuple(float(row[c]) for c in HEAD_COLUMNS)
