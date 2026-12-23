"""SkyMapper: the real exposures of the SkyMapper Southern Survey DR4 (2014-2021).

``scripts/fetch_skymapper_visits.py`` downloads the public DR4 image table (Main Survey and
Shallow Survey images): one row per exposure with the pointing, filter, exposure time, seeing,
sky level and zero point (Onken et al. 2024, arXiv:2402.02015). Each exposure's 5-sigma depth
is worked out from those measured values:

* electrons = counts / gain, with the DR4 gain of 0.75 ADU per electron;
* sky noise in the PSF: effective PSF area (Gaussian, from the measured FWHM) times the sky
  level, plus the read noise (10 e-, as in LightCurveLynx's SkyMapper table);
* ``zpapprox`` is the AB magnitude that gives one count in the whole exposure.

The depths then go into :class:`~elynx.surveys.base.MaglimObsTable`, as for ZTF and PS1.
Filter curves: SVO ``SkyMapper/SkyMapper.{u,v,g,r,i,z}``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.mag_flux import mag2flux
from lightcurvelynx.consts import GAUSS_EFF_AREA2FWHM_SQ
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from numpy.typing import ArrayLike

from elynx import DATA_DIR
from elynx.surveys.base import MaglimObsTable, SurveySetup, svo_passbands

SKYMAPPER_FILTERS = ["u", "v", "g", "r", "i", "z"]
SKYMAPPER_SVO = {b: f"SkyMapper/SkyMapper.{b}" for b in SKYMAPPER_FILTERS}
PIXEL_SCALE = 0.497  # arcsec / pixel
GAIN_ADU_PER_E = 0.75  # Onken et al. 2024, section 2.1
READ_NOISE = 10.0  # e-
# saturation (AB) for Main Survey images, as in LightCurveLynx's SkyMapper table
SATURATION = {"u": 10.0, "v": 10.5, "g": 13.0, "r": 13.0, "i": 11.0, "z": 10.5}


def exposure_depth(
    zpapprox: ArrayLike, background: ArrayLike, fwhm: ArrayLike
) -> tuple[np.ndarray, np.ndarray]:
    """5-sigma point-source depth of SkyMapper exposures from their measured values.

    Parameters
    ----------
    zpapprox : array-like
        AB magnitude giving one count (ADU) in the whole exposure.
    background : array-like
        Sky level [ADU per pixel].
    fwhm : array-like
        Seeing [arcsec].

    Returns
    -------
    maglim : numpy.ndarray
        5-sigma depth [AB].
    zp_e : numpy.ndarray
        AB magnitude giving one electron in the exposure.
    """
    zp_e = np.asarray(zpapprox, float) + 2.5 * np.log10(1.0 / GAIN_ADU_PER_E)
    sky_e = np.asarray(background, float) / GAIN_ADU_PER_E
    n_eff = GAUSS_EFF_AREA2FWHM_SQ * (np.asarray(fwhm, float) / PIXEL_SCALE) ** 2
    noise_floor = n_eff * (sky_e + READ_NOISE**2)
    # S/N = 5:  f^2 / 25 = f + noise_floor
    f5 = 12.5 * (1.0 + np.sqrt(1.0 + 4.0 * noise_floor / 25.0))
    return zp_e - 2.5 * np.log10(f5), zp_e


def skymapper_table(visits: pd.DataFrame, filters: list[str] | None = None) -> pd.DataFrame:
    """Turn the downloaded DR4 image table into a visit table for :class:`MaglimObsTable`.

    Parameters
    ----------
    visits : pandas.DataFrame
        Rows from ``skymapper_dr4_visits.parquet``.
    filters : list of str, optional
        Keep only these filters.

    Returns
    -------
    pandas.DataFrame
        time (mid-exposure MJD), ra, dec, filter, maglim, seeing, exptime, zp_mag_e, survey_part,
        airmass (recorded; NaN where the table has none).
    """
    v = visits
    ok = (
        v["zpapprox"].notna()
        & (v["background"] > 0)
        & (v["fwhm_mean"] > 0)
        & (v["exp_time"] > 0)
        & v["filter"].isin(filters or SKYMAPPER_FILTERS)
    )
    v = v[ok]
    maglim, zp_e = exposure_depth(v["zpapprox"], v["background"], v["fwhm_mean"])
    return pd.DataFrame(
        {
            "time": v["date"].to_numpy(float) + v["exp_time"].to_numpy(float) / 2.0 / 86400.0,
            "ra": v["ra"].to_numpy(float),
            "dec": v["decl"].to_numpy(float),
            "filter": v["filter"].astype(str).to_numpy(),
            "maglim": maglim,
            "seeing": v["fwhm_mean"].to_numpy(float),
            "exptime": v["exp_time"].to_numpy(float),
            "zp_mag_e": zp_e,
            "survey_part": np.where(v["image_type"].to_numpy() == "ms", "main", "shallow"),
            "airmass": (
                v["airmass"].to_numpy(float) if "airmass" in v else np.full(len(v), np.nan)
            ),
        }
    )


class SkyMapperMaglimObsTable(MaglimObsTable):
    """Maglim ObsTable with the SkyMapper camera values and each exposure's own zero point.

    The zero point changes from exposure to exposure (clouds, airmass), so the measured one
    (column ``zp_mag_e``) is used instead of one value per filter. The sky is then exactly the
    measured sky level, because the depth was worked out from it.
    """

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": PIXEL_SCALE,
        "read_noise": READ_NOISE,
        "dark_current": 0.0,
        "radius": 1.2,  # 2.3 deg x 2.3 deg mosaic
        "zp_err_mag": 0.01,
        "survey_name": "SkyMapper",
    }

    def _derive_noise_columns(self) -> None:
        if "zp" in self and "sky_bg_e" in self and "psf_footprint" in self:
            return
        zp_mag_e = self._table["zp_mag_e"].to_numpy(float)
        self.add_column("zp", mag2flux(zp_mag_e), overwrite=True)
        fwhm_pix = self._table["seeing"].to_numpy(float) / PIXEL_SCALE
        n_eff = GAUSS_EFF_AREA2FWHM_SQ * fwhm_pix**2
        self.add_column("psf_footprint", n_eff, overwrite=True)
        f5 = 10.0 ** (-0.4 * (self._table["maglim"].to_numpy(float) - zp_mag_e))  # electrons
        sky = (f5**2 / 25.0 - f5) / n_eff - READ_NOISE**2  # no dark current
        self.add_column("sky_bg_e", np.clip(sky, 1e-3, None), overwrite=True)


def build_skymapper(cfg: dict) -> SurveySetup:
    """Build the SkyMapper survey from the downloaded DR4 exposure list.

    Parameters
    ----------
    cfg : dict
        The survey configuration (``visits``: path inside the data folder).

    Returns
    -------
    SurveySetup
    """
    path = DATA_DIR / cfg.get("visits", "skymapper/skymapper_dr4_visits.parquet")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run scripts/fetch_skymapper_visits.py first")
    table = skymapper_table(pd.read_parquet(path), cfg.get("filters"))
    parts = cfg.get("parts", ["main", "shallow"])
    table = table[table["survey_part"].isin(parts)].sort_values("time").reset_index(drop=True)
    bands = [b for b in SKYMAPPER_FILTERS if b in set(table["filter"])]
    obstable = SkyMapperMaglimObsTable(table, saturation_mags={b: SATURATION[b] for b in bands})
    passbands = svo_passbands(
        cfg.get("label", "SKYMAPPER"),
        {b: SKYMAPPER_SVO[b] for b in bands},
        delta_wave=cfg.get("delta_wave", 10.0),
    )
    return SurveySetup(
        name=cfg.get("label", "SKYMAPPER"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        snr_detect=cfg.get("snr_detect", 5.0),
        min_visits=cfg.get("min_visits", 1),
        meta={"source": "SkyMapper DR4 image table (real exposures, 2014-2021)"},
    )
