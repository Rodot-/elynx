"""Common survey infrastructure.

A :class:`SurveySetup` bundles everything the simulation driver needs for one survey:
the LightCurveLynx ObsTable (pointings + noise columns), the PassbandGroup, the noise
model, and a few flags (e.g. whether the survey is *location free*, meaning its
pointing pattern is re-centred on every object, as for Roman HLTDS or PS1-MDS).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.mag_flux import mag2flux
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.obstable.obs_table import ObsTable

if TYPE_CHECKING:
    from typing import Any

    from lightcurvelynx.astro_utils.passbands import PassbandGroup


@dataclass
class SurveySetup:
    """Everything needed to simulate one survey.

    Attributes
    ----------
    name : str
        Survey label used in outputs (e.g. ``"LSST"``, ``"ZTF"``, ``"PS1"``, ``"ROMAN"``).
    obstable : ObsTable
        LightCurveLynx ObsTable with ``time`` (native survey MJD), ``ra``, ``dec``,
        ``filter`` and all columns needed by ``noise_model``.
    passbands : PassbandGroup
        Passbands, keyed by the same filter names used in ``obstable``.
    noise_model : FluxNoiseModel
        Noise model applied to noiseless band fluxes.
    location_free : bool
        If True the pointing positions are ignored and the object is placed in one of the
        survey's ``field`` groups (column ``field_group``) chosen with ``field_weights``.
    field_weights : dict
        Relative weight of each ``field_group`` value (location-free surveys only).
    snr_detect : float
        S/N threshold that defines a detection (PHOTFLAG 4096).
    min_visits : int
        Minimum number of pointings (over the full survey) covering a position for it to
        be considered inside the footprint (spatial surveys only).
    meta : dict
        Extra information (source, and for made-up surveys ``made_up`` and per-band
        ``pixel_scale``).
    kind : str
        ``survey``, ``followup`` (observed after a trigger) or ``truth`` (TRUEGRID bands only).
    truegrid : bool
        Write daily noiseless fluxes (TRUEGRID) in this survey's bands. Off for made-up surveys
        by default.
    detection : elynx.detection.DetectionEfficiency or None
        Detection probability against S/N (the ``detection`` section); None keeps the hard cut
        at ``snr_detect``.
    visit_atmosphere : elynx.visit_atmosphere.VisitAtmosphere or None
        A different atmosphere per visit (made-up ground surveys #57; LSST and ZTF #172).
    bogus : elynx.bogus.BogusDetections or None
        False detections (run file's ``bogus`` section, #90); None: none.
    rb_score : elynx.rb_score.RBScore or None
        Real/bogus scores of detections (run file's ``rb_score`` section, #176); None: none.
    """

    name: str
    obstable: ObsTable
    passbands: PassbandGroup
    noise_model: Any  # a LightCurveLynx noise model
    location_free: bool = False
    field_weights: dict = field(default_factory=dict)
    snr_detect: float = 5.0
    min_visits: int = 1
    meta: dict = field(default_factory=dict)
    # survey | followup (observed after a trigger) | truth (noiseless TRUEGRID bands only)
    kind: str = "survey"
    truegrid: bool = True
    detection: Any = None
    # a different atmosphere per visit (made-up ground surveys #57; LSST and ZTF #172)
    visit_atmosphere: Any = None
    # false (bogus) detections (elynx.bogus, #90)
    bogus: Any = None
    # real/bogus score of every detection (elynx.rb_score, #176)
    rb_score: Any = None

    # ------------------------------------------------------------------ helpers
    def plain_text_columns(self) -> None:
        """Store the visit table's text columns as plain NumPy object arrays (issue #41).

        With pandas 3, category and string columns are backed by Arrow, so every
        ``to_numpy()`` rebuilds the whole column. LightCurveLynx does that for each object
        (``compute_saturation``, ``get_value_per_row``), which took a third of the run time.
        Object columns hold the same strings and convert at no cost.
        """
        table = getattr(self.obstable, "_table", None)
        if table is None:
            return
        for col in ("filter", "field_group"):
            if col in table.columns and table[col].dtype != object:
                values = np.asarray(table[col].to_numpy(), dtype=object)
                table[col] = pd.Series(values, index=table.index, dtype=object)

    @property
    def times(self) -> np.ndarray:
        """Native survey MJD of every observation."""
        if "_times" not in self.meta:
            self.meta["_times"] = self.obstable["time"].to_numpy(dtype=float)
        return self.meta["_times"]

    @property
    def filters(self) -> np.ndarray:
        """Filter name of every observation."""
        if "_filters" not in self.meta:
            self.meta["_filters"] = self.obstable["filter"].to_numpy(dtype=str)
        return self.meta["_filters"]

    @property
    def time_range(self) -> tuple[float, float]:
        """(first, last) observation MJD."""
        return float(self.times.min()), float(self.times.max())

    @property
    def filter_names(self) -> list[str]:
        """The survey's filter names, as in its passbands."""
        return list(self.passbands.filters)

    def depth_per_filter(self, quantile: float = 0.95) -> dict:
        """Single-epoch 5-sigma depth per filter.

        Parameters
        ----------
        quantile : float, default 0.95
            Quantile of the single-observation depths (0.95: the deep end).

        Returns
        -------
        dict of str to float
            {filter: AB mag}.
        """
        if "maglim" in self.obstable:
            maglim = self.obstable["maglim"].to_numpy(dtype=float)
        else:
            maglim = self.meta.get("maglim_estimate")
        out = {}
        for f in np.unique(self.filters):
            m = maglim[self.filters == f]
            m = m[np.isfinite(m)]
            if len(m):
                out[f] = float(np.quantile(m, quantile))
        return out

    def field_groups(self) -> np.ndarray:
        """The ``field_group`` of every observation (location-free surveys)."""
        if "_field_groups" not in self.meta:
            self.meta["_field_groups"] = self.obstable["field_group"].to_numpy(dtype=str)
        return self.meta["_field_groups"]

    def coverage_counts(self, ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
        """Number of pointings (whole survey) whose field of view covers each position.

        Parameters
        ----------
        ra, dec : numpy.ndarray
            Degrees.

        Returns
        -------
        numpy.ndarray
        """
        if self.location_free:
            return np.full(len(ra), len(self.obstable))
        from lightcurvelynx.astro_utils.coordinate_utils import ra_dec_to_cartesian

        x, y, z = ra_dec_to_cartesian(np.asarray(ra, float), np.asarray(dec, float))
        radius = self.obstable.radius
        adjusted = 2.0 * np.sin(0.5 * np.radians(radius))
        return np.asarray(
            self.obstable._spatial_data.query_ball_point(
                np.array([x, y, z]).T, adjusted, return_length=True
            )
        )


def svo_passbands(
    survey: str,
    filters: dict,
    delta_wave: float | None = 10.0,
    trim_quantile: float | None = 1e-3,
) -> PassbandGroup:
    """Passbands from SVO filter curves, cached in ``data/passbands/svo`` (downloaded once).

    Parameters
    ----------
    survey : str
        Survey label.
    filters : dict of str to str
        elynx band name -> SVO filter ID, e.g. ``{"VIS": "Euclid/VIS.vis"}``.
    delta_wave : float or None, default 10.0
        Wavelength step [Angstrom]; None keeps the file's wavelengths.
    trim_quantile : float or None, default 0.001
        Trim this share of the transmission from each end of a curve; None: no trimming.

    Returns
    -------
    PassbandGroup
    """
    from astropy.table import Table
    from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup

    from elynx import DATA_DIR

    out = []
    for band, svo_id in filters.items():
        path = DATA_DIR / "passbands" / "svo" / f"{svo_id.replace('/', '__')}.ecsv"
        if not path.exists():
            import astropy.units as u
            from astroquery.svo_fps import SvoFps

            d = SvoFps.get_transmission_data(svo_id)
            w = d["Wavelength"]
            w = (w.to(u.AA) if w.unit is not None else w * u.AA).value
            t = Table(
                {
                    "wavelength_AA": np.asarray(w, float),
                    "transmission": np.asarray(d["Transmission"], float),
                }
            )
            t.meta.update({"svo_name": svo_id, "source": "SVO Filter Profile Service"})
            path.parent.mkdir(parents=True, exist_ok=True)
            t.write(path, overwrite=True)
        t = Table.read(path)
        tab = np.column_stack([t["wavelength_AA"], t["transmission"]])
        tab = tab[np.isfinite(tab).all(axis=1)]
        out.append(
            Passband(
                tab, survey, band, delta_wave=delta_wave, trim_quantile=trim_quantile, units="A"
            )
        )
    return PassbandGroup(given_passbands=out)


class MaglimObsTable(ObsTable):
    """ObsTable for surveys described by per-exposure 5-sigma limiting magnitudes.

    Required columns: ``time``, ``ra``, ``dec``, ``filter``, ``maglim`` (5 sigma, AB),
    ``seeing`` (PSF FWHM, arcsec) and ``exptime`` (s).  Survey values must include
    ``pixel_scale`` (arcsec/pix), ``read_noise`` (e-), ``dark_current`` (e-/s/pix) and
    ``zp_per_sec`` (dict: AB mag giving 1 e-/s per filter).

    The noise columns needed by LightCurveLynx's ``PoissonFluxNoiseModel`` are derived as:

    * ``zp``  : nJy per electron for the exposure, from ``zp_per_sec`` and ``exptime``.
    * ``psf_footprint`` : effective PSF area in pixels (Gaussian PSF).
    * ``sky_bg_e`` : sky electrons per pixel chosen so that a point source at ``maglim``
      has S/N = 5 exactly (background + read + dark + source Poisson noise).
    """

    _default_survey_values = {
        **ObsTable._default_survey_values,
        "nexposure": 1,
        "zp_err_mag": 0.0,
    }

    def _derive_noise_columns(self) -> None:
        if "zp" in self and "sky_bg_e" in self and "psf_footprint" in self:
            return
        filters = self._table["filter"].astype(str).to_numpy()
        exptime = np.broadcast_to(np.asarray(self["exptime"], dtype=float), (len(self._table),))
        zp_per_sec = self.survey_values["zp_per_sec"]
        zp_mag_e = np.array([zp_per_sec[f] for f in filters], dtype=float) + 2.5 * np.log10(
            exptime
        )
        zp_njy_per_e = mag2flux(zp_mag_e)
        self.add_column("zp_mag_e", zp_mag_e, overwrite=True)
        self.add_column("zp", zp_njy_per_e, overwrite=True)

        n_eff = (
            GAUSS_EFF_AREA2FWHM_SQ
            * (self._table["seeing"].to_numpy(float) / self.survey_values["pixel_scale"]) ** 2
        )
        self.add_column("psf_footprint", n_eff, overwrite=True)

        f5 = 10.0 ** (-0.4 * (self._table["maglim"].to_numpy(float) - zp_mag_e))  # electrons
        read = self.survey_values["read_noise"] ** 2
        dark = self.survey_values["dark_current"] * exptime
        sky = (f5**2 / 25.0 - f5) / n_eff - read - dark
        self.add_column("sky_bg_e", np.clip(sky, 1e-3, None), overwrite=True)


def fibonacci_sphere(
    spacing_deg: float, dec_min: float = -90.0, dec_max: float = 90.0
) -> pd.DataFrame:
    """Quasi-uniform field centres on the sphere with about the given spacing.

    Parameters
    ----------
    spacing_deg : float
    dec_min, dec_max : float, default -90.0, 90.0

    Returns
    -------
    pandas.DataFrame
        Columns ra and dec [deg].
    """
    n = int(round(41253.0 / spacing_deg**2))
    i = np.arange(n) + 0.5
    dec = np.degrees(np.arcsin(1 - 2 * i / n))
    ra = np.degrees(np.mod(np.pi * (1 + 5**0.5) * i, 2 * np.pi))
    keep = (dec >= dec_min) & (dec <= dec_max)
    return pd.DataFrame({"ra": ra[keep], "dec": dec[keep]})


def sun_ra_deg(mjd: float | np.ndarray) -> np.ndarray:
    """Approximate right ascension of the Sun (low precision).

    Parameters
    ----------
    mjd : float or array-like

    Returns
    -------
    numpy.ndarray
        Degrees.
    """
    n = np.asarray(mjd) - 51544.5
    L = np.radians((280.460 + 0.9856474 * n) % 360)  # noqa: N806  (mean longitude)
    g = np.radians((357.528 + 0.9856003 * n) % 360)
    lam = L + np.radians(1.915) * np.sin(g) + np.radians(0.020) * np.sin(2 * g)
    eps = np.radians(23.439)
    return np.degrees(np.arctan2(np.cos(eps) * np.sin(lam), np.cos(lam))) % 360
