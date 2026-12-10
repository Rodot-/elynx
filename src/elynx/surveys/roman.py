"""Synthetic Roman High Latitude Time Domain Survey (HLTDS).

Follows the reference HLTDS design (Rose et al. 2021, arXiv:2111.03081; Rose et al. 2025):
a 2-year core survey visited every 5 days with a *wide* tier (F062, F087, F106, F129) and
a *deep* tier (F106, F129, F158, F184).  The HLTDS covers only ~20 deg^2, so the survey is
*location free*: each object is placed in the wide or deep tier with probability
proportional to the tier area, and its observations are the tier's visit sequence.

Noise uses LightCurveLynx's Roman model (zodiacal + thermal background, Roman zero points
and PSF effective areas from the public roman-technical-information tables, and the
MultiAccum read-noise law of Rose et al. 2025, eq. 9).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from lightcurvelynx.astro_utils.mag_flux import mag2flux
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.obstable.obs_table import ObsTable
from lightcurvelynx.obstable.roman_obstable import (
    RomanObsTable,
    RomanPoissonFluxNoiseModel,
    _get_roman_char,
)
from lightcurvelynx.utils.data_download import download_data_file_if_needed

from elynx import DATA_DIR
from elynx.surveys.base import SurveySetup

if TYPE_CHECKING:
    from typing import Any

# LightCurveLynx 0.8.x downloads the Roman effective areas from a path the
# roman-technical-information repository no longer serves (404); fetch them from the new path
# into the file LightCurveLynx looks for, so its own download is skipped.
_EFFAREA_URL = (
    "https://raw.githubusercontent.com/RomanSpaceTelescope/roman-technical-information/main/"
    "roman_technical_information/data/WideFieldInstrument/Imaging/EffectiveAreas/"
    "Roman_effarea_v8_SCA01_20240301.ecsv"
)

DEFAULT_TIERS = {
    "wide": {
        "area_deg2": 19.04,
        "filters": {"F062": 160.0, "F087": 100.0, "F106": 100.0, "F129": 100.0},
    },
    "deep": {
        "area_deg2": 4.20,
        "filters": {"F106": 300.0, "F129": 300.0, "F158": 300.0, "F184": 900.0},
    },
}


class HLTDSObsTable(RomanObsTable):
    """A RomanObsTable built directly from a synthetic visit table.

    The upstream constructor needs an APT file and a MultiAccum table that are not shipped with
    the conda package; only the noise tables are needed here.

    Parameters
    ----------
    table : pandas.DataFrame
        The visit table (from :func:`make_hltds_table`).
    **kwargs
        As for LightCurveLynx's ``RomanObsTable``.
    """

    def __init__(self, table: pd.DataFrame, **kwargs: Any) -> None:
        char = _get_roman_char()
        zp_tab, psf_tab = char["zp_table"], char["psf_table"]
        thermal_tab, zodi_tab = char["thermal_table"], char["zodiacal_min_table"]
        table = table.copy()
        for col in ("zp_abmag", "N_Eff_Pix", "zodi_countrate_min", "thermal_countrate"):
            table[col] = 0.0
        for f in table["filter"].unique():
            m = table["filter"] == f
            table.loc[m, "zp_abmag"] = zp_tab.loc[zp_tab.element == f, "ABMag"].to_numpy()[0]
            table.loc[m, "N_Eff_Pix"] = psf_tab.loc[
                psf_tab["Filter"] == f, "N_Eff_Pix"
            ].to_numpy()[0]
            table.loc[m, "zodi_countrate_min"] = zodi_tab.loc[
                zodi_tab["filter"] == f, "rate"
            ].to_numpy()[0]
            table.loc[m, "thermal_countrate"] = thermal_tab.loc[
                thermal_tab["filter"] == f, "rate"
            ].to_numpy()[0]
        table["zp"] = mag2flux(table["zp_abmag"])  # nJy per (e-/s)
        ObsTable.__init__(self, table, **kwargs)


def make_hltds_table(cfg: dict, rng: np.random.Generator) -> pd.DataFrame:
    """Synthetic HLTDS visit table: every tier visited every ``cadence_days``.

    Parameters
    ----------
    cfg : dict
        The survey configuration (``tiers``, ``start_mjd``, ``duration_days``,
        ``cadence_days``, ``missed_visit_fraction``).
    rng : numpy.random.Generator

    Returns
    -------
    pandas.DataFrame
        One row per visit and filter.
    """
    tiers = cfg.get("tiers", DEFAULT_TIERS)
    start = cfg.get("start_mjd", 61406.0)  # 2027-01-01
    duration = cfg.get("duration_days", 730.0)
    cadence = cfg.get("cadence_days", 5.0)
    miss = cfg.get("missed_visit_fraction", 0.05)
    rows = []
    for t in np.arange(start, start + duration, cadence):
        for tier, info in tiers.items():
            if rng.uniform() < miss:
                continue
            tv = t + rng.uniform(0, 0.5)
            for k, (f, exptime) in enumerate(info["filters"].items()):
                rows.append((tv + k * 0.01, 0.0, 0.0, f, float(exptime), tier))
    return pd.DataFrame(rows, columns=["time", "ra", "dec", "filter", "exptime", "field_group"])


def build_roman(cfg: dict) -> SurveySetup:
    """Build the Roman HLTDS survey (location free: each object is placed in one tier).

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    seed = cfg.get("cadence_seed", 2027)
    rng = np.random.default_rng(seed)
    table = make_hltds_table(cfg, rng)
    obstable = HLTDSObsTable(table, radius=0.3)
    filters = sorted(table["filter"].unique())
    effarea = DATA_DIR / "passbands" / "Roman" / "roman_wfi_filters.ecsv"
    if not download_data_file_if_needed(effarea, _EFFAREA_URL):
        raise RuntimeError(f"Failed to download the Roman effective areas from {_EFFAREA_URL}.")
    passbands = PassbandGroup.from_preset(
        "Roman",
        table_dir=DATA_DIR / "passbands",
        filters=filters,
        delta_wave=cfg.get("delta_wave", 20.0),
        trim_quantile=cfg.get("trim_quantile", 1e-3),
    )
    tiers = cfg.get("tiers", DEFAULT_TIERS)
    weights = {k: v["area_deg2"] for k, v in tiers.items()}
    if cfg.get("tier_weights"):
        weights = cfg["tier_weights"]
    return SurveySetup(
        name=cfg.get("label", "ROMAN"),
        obstable=obstable,
        passbands=passbands,
        noise_model=RomanPoissonFluxNoiseModel(),
        location_free=True,
        field_weights=weights,
        snr_detect=cfg.get("snr_detect", 5.0),
        meta={"source": "synthetic HLTDS (Rose et al. 2021 reference survey)"},
    )
