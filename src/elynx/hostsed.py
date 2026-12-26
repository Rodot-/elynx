"""Host-galaxy spectra (SEDs) from EAZY templates fitted to COSMOS2020 photometry (issue #78).

Every host galaxy in the COSMOS2020 host library is fitted with EAZY's 13 ``corr_sfhz_13``
templates (Brammer et al. 2008; FSPS templates with redshift-dependent star-formation
histories) at its catalogue redshift, using its photometry in up to 37 bands from the far UV
to 4.5 microns (``scripts/fit_host_seds.py``).  The fit gives 13 non-negative weights per
galaxy.  :func:`host_sed` turns the weights back into the galaxy's spectrum on any wavelength
grid, observed or rest frame.

Units: :func:`host_sed` returns the observed flux density f_nu in microjansky (the units of the
COSMOS2020 fluxes), corrected for Milky Way dust and before any host dust is added by elynx.
The weights multiply the templates' f_nu as returned by :func:`template_fnu`.

The templates are downloaded once from EAZY's public GitHub repository into
``$ELYNX_DATA_DIR/hosts/eazy_sfhz``.
"""

from __future__ import annotations

import urllib.request
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    import pandas as pd

#: Name of the template set; stored in A_DATASET.json with the weights.
TEMPLATE_SET = "eazy-photoz templates/sfhz/corr_sfhz_13"
#: Template files, in weight order (``corr_sfhz_13.param``).
TEMPLATE_FILES = (
    "corr_sfhz_13_bin0_av0.01.fits",
    "corr_sfhz_13_bin0_av0.25.fits",
    "corr_sfhz_13_bin0_av0.50.fits",
    "corr_sfhz_13_bin0_av1.00.fits",
    "corr_sfhz_13_bin1_av0.01.fits",
    "corr_sfhz_13_bin1_av0.25.fits",
    "corr_sfhz_13_bin1_av0.50.fits",
    "corr_sfhz_13_bin1_av1.00.fits",
    "corr_sfhz_13_bin2_av0.01.fits",
    "corr_sfhz_13_bin2_av0.50.fits",
    "corr_sfhz_13_bin2_av1.00.fits",
    "corr_sfhz_13_bin3_av0.01.fits",
    "corr_sfhz_13_bin3_av0.50.fits",
)
N_TEMPLATES = len(TEMPLATE_FILES)
#: Truth-table column names of the weights.
WEIGHT_COLUMNS = tuple(f"SIM_HOSTSED_C{i:02d}" for i in range(N_TEMPLATES))
TEMPLATE_URL = "https://raw.githubusercontent.com/gbrammer/eazy-photoz/master/templates/sfhz/"

#: COSMOS2020 band (catalogue column prefix) -> SVO filter ID.
COSMOS2020_FILTERS = {
    "cfht_u": "CFHT/MegaCam.u",
    "cfht_ustar": "CFHT/MegaCam.u_1",
    "hsc_g": "Subaru/HSC.g",
    "hsc_r": "Subaru/HSC.r",
    "hsc_i": "Subaru/HSC.i",
    "hsc_z": "Subaru/HSC.z",
    "hsc_y": "Subaru/HSC.Y",
    "uvista_y": "Paranal/VISTA.Y",
    "uvista_j": "Paranal/VISTA.J",
    "uvista_h": "Paranal/VISTA.H",
    "uvista_ks": "Paranal/VISTA.Ks",
    "uvista_nb118": "Paranal/VISTA.NB118",
    "sc_b": "Subaru/Suprime.B",
    "sc_gp": "Subaru/Suprime.g",
    "sc_v": "Subaru/Suprime.V",
    "sc_rp": "Subaru/Suprime.r",
    "sc_ip": "Subaru/Suprime.i",
    "sc_zp": "Subaru/Suprime.z",
    "sc_zpp": "Subaru/Suprime.z_FD",
    "sc_ib427": "Subaru/Suprime.IB427",
    "sc_ib464": "Subaru/Suprime.IB464",
    "sc_ia484": "Subaru/Suprime.IB484",
    "sc_ib505": "Subaru/Suprime.IB505",
    "sc_ia527": "Subaru/Suprime.IB527",
    "sc_ib574": "Subaru/Suprime.IB574",
    "sc_ia624": "Subaru/Suprime.IB624",
    "sc_ia679": "Subaru/Suprime.IB679",
    "sc_ib709": "Subaru/Suprime.IB709",
    "sc_ia738": "Subaru/Suprime.IB738",
    "sc_ia767": "Subaru/Suprime.IB767",
    "sc_ib827": "Subaru/Suprime.IB827",
    "sc_nb711": "Subaru/Suprime.NB711",
    "sc_nb816": "Subaru/Suprime.NB816",
    "irac_ch1": "Spitzer/IRAC.I1",
    "irac_ch2": "Spitzer/IRAC.I2",
    "galex_fuv": "GALEX/GALEX.FUV",
    "galex_nuv": "GALEX/GALEX.NUV",
}
#: The 10 bands whose magnitudes are stored in the host library (fit option "stored").
STORED_BANDS = (
    "cfht_u",
    "hsc_g",
    "hsc_r",
    "hsc_i",
    "hsc_z",
    "hsc_y",
    "uvista_y",
    "uvista_j",
    "uvista_h",
    "uvista_ks",
)

#: Default wavelength grid of the stored spectra [Angstrom, observed frame]: 250 points,
#: evenly spaced in log wavelength from 1000 A to 5 microns.
SPECTRUM_WAVE = np.geomspace(1000.0, 50000.0, 250)


def template_dir() -> Path:
    """Folder holding the EAZY templates.

    Returns
    -------
    Path
        ``$ELYNX_DATA_DIR/hosts/eazy_sfhz``.
    """
    from elynx import DATA_DIR

    return DATA_DIR / "hosts" / "eazy_sfhz"


def download_templates(folder: Path | None = None) -> Path:
    """Download the 13 templates once (about 15 MB), skipping files already present.

    Parameters
    ----------
    folder : Path or None, default None
        Where to put them; None: :func:`template_dir`.

    Returns
    -------
    Path
        The folder.
    """
    folder = Path(folder) if folder is not None else template_dir()
    folder.mkdir(parents=True, exist_ok=True)
    for name in TEMPLATE_FILES:
        path = folder / name
        if path.exists():
            continue
        req = urllib.request.Request(
            TEMPLATE_URL + name, headers={"User-Agent": "elynx-research-sim"}
        )
        with urllib.request.urlopen(req, timeout=300) as resp:
            data = resp.read()
        tmp = path.with_suffix(".part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return folder


@lru_cache(maxsize=2)
def load_templates(folder: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The templates' rest wavelengths, redshift grid and f_lambda.

    Parameters
    ----------
    folder : str or None, default None
        Template folder; None: :func:`template_dir` (downloaded if missing).

    Returns
    -------
    wave : numpy.ndarray
        Rest-frame wavelengths [Angstrom], shape (n_wave,).
    zgrid : numpy.ndarray
        Redshifts at which the templates are tabulated, shape (n_z,).
    flam : numpy.ndarray
        Rest-frame f_lambda [L_sun / Angstrom per unit template], shape
        (N_TEMPLATES, n_z, n_wave).
    """
    from astropy.io import fits

    path = Path(folder) if folder is not None else download_templates()
    wave = None
    zgrid = None
    flam = []
    for name in TEMPLATE_FILES:
        with fits.open(path / name) as hdul:
            d = hdul[1].data
            h = hdul[1].header
            w = np.asarray(d["wave"], float)
            f = np.asarray(d["flux"], float).T  # (n_z, n_wave)
            z = np.array([h[f"Z{j}"] for j in range(f.shape[0])], float)
        if wave is None:
            wave, zgrid = w, z
        elif not (np.array_equal(w, wave) and np.allclose(z, zgrid)):
            raise ValueError(f"{name}: wavelength or redshift grid differs from the others")
        flam.append(f)
    assert wave is not None and zgrid is not None
    return wave, zgrid, np.stack(flam)


def template_fnu(z: float, folder: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The 13 templates as rest-frame f_nu at redshift z (linear in z between grid points).

    Parameters
    ----------
    z : float
        Redshift; the templates' star-formation histories depend on it (clipped to the grid).
    folder : str or None, default None
        Template folder; None: :func:`template_dir`.

    Returns
    -------
    wave : numpy.ndarray
        Rest-frame wavelengths [Angstrom], shape (n_wave,).
    fnu : numpy.ndarray
        f_nu per template (arbitrary units, as EAZY's ``flux_fnu``), shape
        (N_TEMPLATES, n_wave).
    """
    wave, zgrid, flam = load_templates(folder)
    z = float(np.clip(z, zgrid[0], zgrid[-1]))
    j = int(np.clip(np.searchsorted(zgrid, z) - 1, 0, len(zgrid) - 2))
    frac = (z - zgrid[j]) / (zgrid[j + 1] - zgrid[j])
    f = (1.0 - frac) * flam[:, j, :] + frac * flam[:, j + 1, :]
    return wave, f * wave**2 / 2.99792458e18


def igm_transmission(wave_obs: np.ndarray, z: float) -> np.ndarray:
    """Intergalactic-medium transmission (Madau 1995, as in synphot).

    Parameters
    ----------
    wave_obs : numpy.ndarray
        Observed wavelengths [Angstrom].
    z : float
        Source redshift.

    Returns
    -------
    numpy.ndarray
        Transmission between 0 and 1 at each wavelength.
    """
    wave_obs = np.asarray(wave_obs, float)
    if z <= 0:
        return np.ones_like(wave_obs)
    from synphot.reddening import etau_madau

    out = np.ones_like(wave_obs)
    lya = 1216.0 * (1.0 + z)
    blue = wave_obs < lya
    if blue.any():
        # evaluate on a fixed fine grid (synphot needs several points), then interpolate
        grid = np.linspace(min(float(wave_obs[blue].min()), lya - 1.0), lya, 2000)
        tr = np.asarray(etau_madau(grid, z)(grid).value, float)
        out[blue] = np.clip(np.interp(wave_obs[blue], grid, tr), 0.0, 1.0)
    return out


def host_sed(
    weights: np.ndarray,
    z: float,
    wave: np.ndarray | None = None,
    frame: str = "observed",
    igm: bool = True,
    folder: str | None = None,
    z_template: float | None = None,
) -> np.ndarray:
    """A host galaxy's spectrum from its 13 template weights.

    Parameters
    ----------
    weights : numpy.ndarray
        The 13 weights (``SIM_HOSTSED_C00`` .. ``C12``), shape (13,).
    z : float
        The host's redshift (the one used in the fit).
    wave : numpy.ndarray or None, default None
        Wavelengths [Angstrom], in the frame given by ``frame``; None: :data:`SPECTRUM_WAVE`.
    frame : {"observed", "rest"}, default "observed"
        Whether ``wave`` is observed or rest-frame.  The flux is always the observed f_nu.
    igm : bool, default True
        Apply intergalactic absorption blueward of Lyman alpha.
    folder : str or None, default None
        Template folder; None: :func:`template_dir`.
    z_template : float or None, default None
        Redshift at which to take the templates (their star-formation histories depend on
        it): the redshift of the fit (``SIM_HOSTSED_ZTEMPL``). None: ``z``.

    Returns
    -------
    numpy.ndarray
        Observed f_nu [microjansky] at each wavelength; NaN where the weights are missing.
    """
    if frame not in ("observed", "rest"):
        raise ValueError("frame must be 'observed' or 'rest'")
    weights = np.asarray(weights, float)
    wave = SPECTRUM_WAVE if wave is None else np.asarray(wave, float)
    if weights.shape != (N_TEMPLATES,):
        raise ValueError(f"expected {N_TEMPLATES} weights, got shape {weights.shape}")
    if not np.all(np.isfinite(weights)):
        return np.full(wave.shape, np.nan)
    rest = wave if frame == "rest" else wave / (1.0 + z)
    twave, fnu = template_fnu(z if z_template is None else z_template, folder)
    model = np.interp(rest, twave, weights @ fnu, left=0.0, right=0.0)
    if igm:
        model = model * igm_transmission(rest * (1.0 + z), z)
    return model


def band_matrix(
    z: float,
    filters: dict[str, tuple[np.ndarray, np.ndarray]],
    igm: bool = True,
    folder: str | None = None,
) -> np.ndarray:
    """Each template's mean f_nu through each filter at redshift z (photon-counting).

    Parameters
    ----------
    z : float
        Redshift.
    filters : dict of str to (numpy.ndarray, numpy.ndarray)
        Band name -> (observed wavelength [Angstrom], transmission).
    igm : bool, default True
        Apply intergalactic absorption.
    folder : str or None, default None
        Template folder; None: :func:`template_dir`.

    Returns
    -------
    numpy.ndarray
        Shape (n_bands, N_TEMPLATES), in the units of :func:`template_fnu`.
    """
    twave, fnu = template_fnu(z, folder)
    out = np.empty((len(filters), N_TEMPLATES))
    for k, (w, t) in enumerate(filters.values()):
        rest = w / (1.0 + z)
        f = np.array([np.interp(rest, twave, row) for row in fnu])
        if igm:
            f = f * igm_transmission(w, z)
        kern = t / w
        out[k] = np.trapezoid(f * kern, w, axis=1) / np.trapezoid(kern, w)
    return out


def load_filters(bands: tuple[str, ...] | list[str]) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """COSMOS2020 filter curves from SVO, cached like the survey passbands.

    Parameters
    ----------
    bands : sequence of str
        Keys of :data:`COSMOS2020_FILTERS`.

    Returns
    -------
    dict of str to (numpy.ndarray, numpy.ndarray)
        Band -> (wavelength [Angstrom], transmission), with zero-transmission ends trimmed.
    """
    return svo_filters({b: COSMOS2020_FILTERS[b] for b in bands}, "COSMOS2020")


def svo_filters(
    ids: dict[str, str], label: str = "SVO"
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Any filter curves from SVO, cached like the survey passbands.

    Parameters
    ----------
    ids : dict of str to str
        Band name -> SVO filter ID, e.g. ``{"r": "PAN-STARRS/PS1.r"}``.
    label : str, default "SVO"
        Label passed to the downloader (only used in its messages).

    Returns
    -------
    dict of str to (numpy.ndarray, numpy.ndarray)
        Band -> (wavelength [Angstrom], transmission), with zero-transmission ends trimmed.
    """
    from astropy.table import Table

    from elynx import DATA_DIR
    from elynx.surveys.base import svo_passbands

    # downloads and caches any missing curve
    svo_passbands(label, dict(ids), None, None)
    out = {}
    for b, svo_id in ids.items():
        t = Table.read(DATA_DIR / "passbands" / "svo" / f"{svo_id.replace('/', '__')}.ecsv")
        w = np.asarray(t["wavelength_AA"], float)
        tr = np.asarray(t["transmission"], float)
        ok = np.isfinite(w) & np.isfinite(tr)
        w, tr = w[ok], np.clip(tr[ok], 0.0, None)
        order = np.argsort(w)
        w, tr = w[order], tr[order]
        nz = np.flatnonzero(tr > 0)
        lo, hi = max(nz[0] - 1, 0), min(nz[-1] + 2, len(w))
        out[b] = (w[lo:hi], tr[lo:hi])
    return out


# ---------------------------------------------------------------------------------------------
# Per-object spectra in datasets
# ---------------------------------------------------------------------------------------------

#: HEAD column with the redshift at which the templates were taken (the library galaxy's own).
ZTEMPLATE_COLUMN = "SIM_HOSTSED_ZTEMPL"
#: HEAD column with the object's true redshift, at which its host is placed.
REDSHIFT_COLUMN = "SIM_REDSHIFT_CMB"
#: Fit file in ``$ELYNX_DATA_DIR/hosts`` (``scripts/fit_host_seds.py``).
FIT_FILE = "cosmos2020_seds.parquet"
#: Template weights of the NSA host galaxies (``scripts/build_nsa_hosts.py``).
NSA_FIT_FILE = "nsa_seds.parquet"
#: Version of the HOSTSED columns and files.
VERSION = 1


def host_id_column(head: pd.DataFrame) -> str:
    """The HEAD column with the host's COSMOS2020 id.

    Parameters
    ----------
    head : pandas.DataFrame
        HEAD rows.

    Returns
    -------
    str
        ``HOSTGAL_OBJID``, or ``SIM_HOST_OBJID`` in datasets made with ``hosts.safe_columns``.
    """
    for c in ("HOSTGAL_OBJID", "SIM_HOST_OBJID"):
        if c in head:
            return c
    raise KeyError("HEAD has no HOSTGAL_OBJID or SIM_HOST_OBJID column")


@lru_cache(maxsize=2)
def load_fit(path: str | None = None) -> pd.DataFrame:
    """The fitted weights of every host-library galaxy.

    Parameters
    ----------
    path : str or None, default None
        Fit file; None: ``$ELYNX_DATA_DIR/hosts/cosmos2020_seds.parquet``.

    Returns
    -------
    pandas.DataFrame
        Indexed by host-library ``id``: ``z`` (fit redshift), ``c00``..``c12``, ``chi2``,
        ``nbands``. With the default path, the NSA galaxies' weights (``nsa_seds.parquet``,
        from ``scripts/build_nsa_hosts.py``) are added when that file exists.
    """
    import pandas as pd

    from elynx import DATA_DIR

    p = Path(path) if path is not None else DATA_DIR / "hosts" / FIT_FILE
    if not p.exists():
        raise FileNotFoundError(
            f"{p} not found: run scripts/fetch_cosmos2020_photometry.py and "
            "scripts/fit_host_seds.py first (docs/hosts.md)"
        )
    fit = pd.read_parquet(p)
    near = DATA_DIR / "hosts" / NSA_FIT_FILE
    if path is None and near.exists():
        nsa = pd.read_parquet(near)
        fit = pd.concat([fit, nsa[[c for c in fit.columns if c in nsa]]], ignore_index=True)
    return fit.set_index("id")


def fit_info(path: str | None = None) -> dict:
    """How the fit file was made: bands, error floor and zero-point corrections.

    Parameters
    ----------
    path : str or None, default None
        Fit file; None: ``$ELYNX_DATA_DIR/hosts/cosmos2020_seds.parquet``.

    Returns
    -------
    dict
        The ``elynx_hostsed`` metadata written by ``scripts/fit_host_seds.py`` (empty if
        the file has none).
    """
    import json

    import pyarrow.parquet as pq

    from elynx import DATA_DIR

    p = Path(path) if path is not None else DATA_DIR / "hosts" / FIT_FILE
    raw = (pq.read_schema(p).metadata or {}).get(b"elynx_hostsed")
    return json.loads(raw) if raw else {}


def object_columns(
    head: pd.DataFrame,
    cosmo: object,
    fit: pd.DataFrame | None = None,
    model: str = "eazy",
) -> pd.DataFrame:
    """HEAD columns with each object's host spectrum: 13 weights and the template redshift.

    The host is the library galaxy moved to the object's true redshift (``SIM_REDSHIFT_CMB``): its
    rest-frame spectrum is kept and its flux scaled by (D_L,lib / D_L)^2 (1+z) / (1+z_lib),
    the change of distance and redshift. The weights include that scale, so
    ``host_sed(weights, SIM_REDSHIFT_CMB, z_template=SIM_HOSTSED_ZTEMPL)`` gives the observed
    spectrum. Objects without a host (or whose galaxy has no fit) get -999.

    Parameters
    ----------
    head : pandas.DataFrame
        HEAD rows with ``HOSTGAL_OBJID`` or ``SIM_HOST_OBJID`` (``SIM_HOST_TRUE_OBJID`` is
        preferred when present: the true host of objects reported as hostless) and
        ``SIM_REDSHIFT_CMB``.
    cosmo : astropy.cosmology.FLRW
        The dataset's cosmology.
    fit : pandas.DataFrame or None, default None
        Fitted weights (:func:`load_fit`); None: the default file.
    model : {"eazy", "lephare"}, default "eazy"
        ``lephare`` also adds the ``SIM_HOSTSED_LP_*`` columns: the host's LePhare BC03 best
        fit from COSMOS2020 (:mod:`elynx.hostsed_lephare`, issue #115), used for the spectrum
        where present. The EAZY columns are always written (hosts without a LePhare fit, such as
        the NSA galaxies, use them).

    Returns
    -------
    pandas.DataFrame
        ``SIM_HOSTSED_C00``..``C12`` and ``SIM_HOSTSED_ZTEMPL`` (and, with ``lephare``,
        ``SIM_HOSTSED_LP_*``), in the order of ``head``.
    """
    if model not in ("eazy", "lephare"):
        raise ValueError(f"hosts.sed_model must be 'eazy' or 'lephare', not {model!r}")
    import pandas as pd

    fit = load_fit() if fit is None else fit
    n = len(head)
    ids = head[host_id_column(head)].to_numpy(np.int64).copy()
    if "SIM_HOST_TRUE_OBJID" in head:
        true_id = head["SIM_HOST_TRUE_OBJID"].to_numpy(np.int64)
        ids = np.where(true_id >= 0, true_id, ids)
    z = head[REDSHIFT_COLUMN].to_numpy(float)
    weights = np.full((n, N_TEMPLATES), -999.0)
    ztempl = np.full(n, -999.0)
    have = ids >= 0
    rows = fit.reindex(ids[have])
    ok = rows[[f"c{k:02d}" for k in range(N_TEMPLATES)]].notna().all(axis=1).to_numpy()
    idx = np.flatnonzero(have)[ok]
    if len(idx):
        r = rows[ok]
        zlib = np.clip(r["z"].to_numpy(float), 1e-4, None)
        zobj = np.clip(z[idx], 1e-4, None)
        dl_lib = np.asarray(cosmo.luminosity_distance(zlib).value)  # type: ignore[attr-defined]
        dl_obj = np.asarray(cosmo.luminosity_distance(zobj).value)  # type: ignore[attr-defined]
        scale = (dl_lib / dl_obj) ** 2 * (1 + zobj) / (1 + zlib)
        weights[idx] = (
            r[[f"c{k:02d}" for k in range(N_TEMPLATES)]].to_numpy(float) * scale[:, None]
        )
        ztempl[idx] = r["z"].to_numpy(float)
    out = pd.DataFrame(weights, columns=list(WEIGHT_COLUMNS), index=head.index)
    out[ZTEMPLATE_COLUMN] = ztempl
    if model == "lephare":
        from elynx import hostsed_lephare

        all_ids = np.where(have, ids, -1)
        lp = hostsed_lephare.object_columns(head, all_ids, cosmo)
        out = pd.concat([out, lp], axis=1)
    return out


def row_spectrum(row: Mapping[str, Any], wave: np.ndarray | None = None) -> np.ndarray | None:
    """One object's observed host spectrum from its HEAD values.

    Uses the LePhare columns (``SIM_HOSTSED_LP_*``) when the object has them, otherwise the
    EAZY weights.

    Parameters
    ----------
    row : mapping
        HEAD values (dict or Series) with ``SIM_REDSHIFT_CMB`` and the HOSTSED columns.
    wave : numpy.ndarray or None, default None
        Observed wavelengths [Angstrom]; None: :data:`SPECTRUM_WAVE`.

    Returns
    -------
    numpy.ndarray or None
        f_nu [microjansky], or None if the object has no host spectrum.
    """
    from elynx import hostsed_lephare

    z = float(row[REDSHIFT_COLUMN])
    if hostsed_lephare.has_params(row):
        return hostsed_lephare.host_sed(hostsed_lephare.row_params(row), z, wave)
    zt = float(row.get(ZTEMPLATE_COLUMN, -999))
    w = np.array([float(row.get(c, -999)) for c in WEIGHT_COLUMNS])
    if zt <= -900 or not np.all(w > -900):
        return None
    return host_sed(w, z, wave, z_template=zt)


def object_spectra(head: pd.DataFrame, wave: np.ndarray | None = None) -> np.ndarray:
    """Observed host spectra of the objects in a HEAD table with HOSTSED columns.

    Parameters
    ----------
    head : pandas.DataFrame
        HEAD rows with ``SIM_HOSTSED_C00``..``C12``, ``SIM_HOSTSED_ZTEMPL`` and
        ``SIM_REDSHIFT_CMB``; the LePhare columns (``SIM_HOSTSED_LP_*``) are used instead of the
        weights where present.
    wave : numpy.ndarray or None, default None
        Observed wavelengths [Angstrom]; None: :data:`SPECTRUM_WAVE`.

    Returns
    -------
    numpy.ndarray
        float32 f_nu [microjansky], shape (n_objects, n_wave); NaN for objects without a host.
    """
    from elynx import hostsed_lephare

    wave = SPECTRUM_WAVE if wave is None else np.asarray(wave, float)
    w = head[list(WEIGHT_COLUMNS)].to_numpy(float)
    zt = head[ZTEMPLATE_COLUMN].to_numpy(float)
    z = head[REDSHIFT_COLUMN].to_numpy(float)
    out = np.full((len(head), len(wave)), np.nan, dtype=np.float32)
    lp = np.zeros(len(head), bool)
    if all(c in head for c in hostsed_lephare.HEAD_COLUMNS):
        v = head[list(hostsed_lephare.HEAD_COLUMNS)].to_numpy(float)
        lp = (v[:, 0] >= 1) & (v[:, -1] > 0)
        for i in np.flatnonzero(lp):
            out[i] = hostsed_lephare.host_sed(tuple(v[i]), z[i], wave)
    for i in np.flatnonzero((zt > -900) & np.all(w > -900, axis=1) & ~lp):
        out[i] = host_sed(w[i], z[i], wave, z_template=zt[i])
    return out


def write_spectra(head: pd.DataFrame, path: Path, wave: np.ndarray | None = None) -> None:
    """Write the host spectra of one chunk (``<stem>_HOSTSED.parquet``).

    Parameters
    ----------
    head : pandas.DataFrame
        HEAD rows with the HOSTSED columns.
    path : Path
        Output file.
    wave : numpy.ndarray or None, default None
        Observed wavelengths [Angstrom]; None: :data:`SPECTRUM_WAVE`.
    """
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    wave = SPECTRUM_WAVE if wave is None else np.asarray(wave, float)
    spec = object_spectra(head, wave)
    flat = pa.array(spec.reshape(-1), type=pa.float32())
    table = pa.table(
        {
            "SNID": pa.array(head["SNID"].astype(str).to_numpy()),
            "FNU_UJY": pa.FixedSizeListArray.from_arrays(flat, len(wave)),
        }
    )
    meta = {
        "wave_angstrom": [float(x) for x in wave],
        "units": "observed f_nu, microjansky",
        "template_set": TEMPLATE_SET,
        "version": VERSION,
    }
    table = table.replace_schema_metadata({b"elynx_hostsed": json.dumps(meta).encode()})
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(table, tmp)
    tmp.replace(path)


def read_spectra(path: Path) -> tuple[np.ndarray, pd.Series, np.ndarray]:
    """Read a ``<stem>_HOSTSED.parquet`` file.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    wave : numpy.ndarray
        Observed wavelengths [Angstrom].
    snid : pandas.Series
        Object IDs, one per row.
    fnu : numpy.ndarray
        f_nu [microjansky], shape (n_objects, n_wave).
    """
    import json

    import pyarrow.parquet as pq

    t = pq.read_table(path)
    meta = json.loads((t.schema.metadata or {})[b"elynx_hostsed"])
    wave = np.asarray(meta["wave_angstrom"], float)
    fnu = np.asarray(t.column("FNU_UJY").combine_chunks().flatten(), np.float32)
    return wave, t.column("SNID").to_pandas(), fnu.reshape(len(t), len(wave))


def _rewrite_head_parquet(path: Path, cols: pd.DataFrame) -> None:
    """Replace or add the HOSTSED columns in a Parquet HEAD file, keeping its metadata."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    t = pq.read_table(path)
    meta = t.schema.metadata
    for c in cols.columns:
        if c in t.column_names:
            t = t.drop_columns([c])
        t = t.append_column(c, pa.array(cols[c].to_numpy()))
    tmp = path.with_name(path.name + ".tmp")
    pq.write_table(t.replace_schema_metadata(meta), tmp)
    tmp.replace(path)


def _rewrite_head_fits(path: Path, cols: pd.DataFrame) -> None:
    """Replace or add the HOSTSED columns in a FITS HEAD file, keeping its header keys."""
    from astropy.io import fits
    from astropy.table import Table

    with fits.open(path) as hdul:
        t = Table(hdul[1].data)
        header = hdul[1].header.copy()
    for c in cols.columns:
        if c in t.colnames:
            t.remove_column(c)
        t[c] = cols[c].to_numpy()
    hdu = fits.BinTableHDU(t, name="HEAD")
    skip = ("XTENSION", "BITPIX", "NAXIS", "PCOUNT", "GCOUNT", "TFIELDS", "EXTNAME")
    for key, value in header.items():
        if not key.startswith(("TTYPE", "TFORM", "TUNIT", "TDIM", "TNULL", "TDISP")) and (
            key not in skip and not key.startswith("NAXIS")
        ):
            hdu.header[key] = value
    tmp = path.with_name(path.name + ".tmp.gz")
    fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(tmp, overwrite=True)
    tmp.replace(path)


def add_host_seds(
    dataset: Path,
    classes: list[str] | None = None,
    fit_path: Path | None = None,
    log: Callable[[str], object] = print,
    model: str = "eazy",
) -> dict:
    """Add each object's host spectrum to an existing dataset (no other value changes).

    Adds ``SIM_HOSTSED_C00``..``C12`` and ``SIM_HOSTSED_ZTEMPL`` to every HEAD file (FITS and
    Parquet) and the DUMP, and writes ``parquet/<stem>_HOSTSED.parquet`` with the spectrum of
    each object's host on :data:`SPECTRUM_WAVE`. Running it again replaces them.

    Parameters
    ----------
    dataset : Path
        Dataset folder (holds ``A_DATASET.json``).
    classes : list of str, optional
        Only these classes (default: all).
    fit_path : Path or None, default None
        Fitted weights; None: ``$ELYNX_DATA_DIR/hosts/cosmos2020_seds.parquet``.
    log : callable, default print
        Progress messages.
    model : {"eazy", "lephare"}, default "eazy"
        ``lephare`` also adds the ``SIM_HOSTSED_LP_*`` columns and makes the spectra from them
        where a host has a LePhare fit (:mod:`elynx.hostsed_lephare`, issue #115). With ``eazy``,
        LePhare columns left by an earlier run are set to -999.

    Returns
    -------
    dict
        Counts and timing.
    """
    import datetime
    import json
    import time

    import pandas as pd
    from astropy.cosmology import FlatLambdaCDM

    from elynx import recipe
    from elynx.io import chunk_format, chunk_stems, read_chunk, write_dump

    t0 = time.time()
    ddir = Path(dataset)
    meta_file = ddir / "A_DATASET.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"{ddir} is not an elynx dataset (no A_DATASET.json)")
    meta = json.loads(meta_file.read_text())
    cfg = meta.get("config") or meta["fingerprint"]
    cosmo = FlatLambdaCDM(H0=cfg["cosmology"]["H0"], Om0=cfg["cosmology"]["Om0"])
    fit = load_fit(str(fit_path) if fit_path is not None else None)
    prefix = meta["genversion"]
    n_obj = n_host = 0
    done = {}
    from elynx import runs

    mdirs = [
        p
        for p in sorted(ddir.iterdir())
        if p.is_dir()
        and p.name.startswith(prefix + "_")
        and (not classes or p.name[len(prefix) + 1 :] in classes)
    ]
    for i_class, mdir in enumerate(mdirs, 1):
        cname = mdir.name[len(prefix) + 1 :]
        runs.step(cname, i_class, len(mdirs))
        heads = []
        for stem in chunk_stems(mdir):
            head = read_chunk(mdir, stem)["head"]
            cols = object_columns(head, cosmo, fit, model=model)
            if model == "eazy":
                from elynx.hostsed_lephare import HEAD_COLUMNS as LP_COLUMNS

                for c in LP_COLUMNS:
                    if c in head:
                        cols[c] = -999.0
            fmt = chunk_format(mdir, stem)
            if fmt in ("both", "parquet"):
                _rewrite_head_parquet(mdir / "parquet" / f"{stem}_HEAD.parquet", cols)
            if fmt in ("both", "fits"):
                _rewrite_head_fits(mdir / f"{stem}_HEAD.FITS.gz", cols)
            head = pd.concat(
                [head.drop(columns=list(cols.columns), errors="ignore"), cols], axis=1
            )
            write_spectra(head, mdir / "parquet" / f"{stem}_HOSTSED.parquet")
            heads.append(head)
        if not heads:
            continue
        hdf = pd.concat(heads, ignore_index=True)
        write_dump(
            hdf.drop(columns=["PTROBS_MIN", "PTROBS_MAX"], errors="ignore"), mdir, mdir.name
        )
        k = int((hdf[ZTEMPLATE_COLUMN] > -900).sum())
        done[cname] = len(hdf)
        n_obj += len(hdf)
        n_host += k
        log(f"  {cname}: {len(hdf)} objects, {k} with a host spectrum")
    made = datetime.datetime.now().isoformat(timespec="seconds")
    summary = {
        "version": VERSION,
        "made": made,
        "template_set": TEMPLATE_SET,
        "sed_model": model,
        "fit_file": FIT_FILE if fit_path is None else str(Path(fit_path).name),
        "fit": {
            k: v
            for k, v in fit_info(str(fit_path) if fit_path is not None else None).items()
            if k != "units"
        },
        "n_objects": n_obj,
        "n_with_host": n_host,
        "classes": sorted(done),
        "seconds": round(time.time() - t0, 1),
    }
    meta.setdefault("host_seds", []).append(summary)
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    with open(ddir / "A_HISTORY.TXT", "a") as fh:
        fh.write(
            f"{made} add-host-seds: {n_host} of {n_obj} objects with a host spectrum "
            f"({TEMPLATE_SET}, {model}, version {VERSION})\n"
        )
    recipe.record_done(
        ddir,
        "host_seds",
        {"classes": classes, "fit_file": summary["fit_file"], "version": VERSION, "model": model},
        made=done,
        log=log,
    )
    return summary
