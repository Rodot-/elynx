"""ZTF survey from the public IRSA per-exposure observation log.

The log is produced by ``scripts/fetch_ztf_obslog.py`` and contains one row per
exposure (field centre, filter, MJD, exposure time, mean 5-sigma limiting magnitude,
seeing).  Noise columns are derived by :class:`~elynx.surveys.base.MaglimObsTable` so
that the simulated S/N reproduces each exposure's limiting magnitude.
"""

from __future__ import annotations

import pandas as pd
from lightcurvelynx.astro_utils.passbands import Passband, PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel

from elynx import DATA_DIR
from elynx.surveys.base import MaglimObsTable, SurveySetup

# AB magnitude producing 1 electron per second.  ZTF image MAGZP (~26.3/26.2/25.9 in
# g/r/i for 30 s, DN units) converted with gain 6.2 e-/DN.
ZTF_ZP_PER_SEC = {"g": 24.6, "r": 24.5, "i": 24.1}


class ZTFMaglimObsTable(MaglimObsTable):
    """Maglim ObsTable with the ZTF camera values (pixel scale, read noise, zero points)."""

    _default_survey_values = {
        **MaglimObsTable._default_survey_values,
        "pixel_scale": 1.01,
        "read_noise": 8.0,
        "dark_current": 0.0,
        "radius": 3.868,
        "zp_per_sec": ZTF_ZP_PER_SEC,
        "zp_err_mag": 0.01,
        "survey_name": "ZTF",
    }


def build_ztf(cfg: dict) -> SurveySetup:
    """Build the ZTF (from the public observation log) survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    df = pd.read_parquet(DATA_DIR / cfg["obslog"])
    df = df[df["maglim"].notna() & (df["maglim"] > 0) & df["seeing"].notna() & (df["seeing"] > 0)]
    if cfg.get("filters"):
        df = df[df["filter"].isin(cfg["filters"])]
    table = pd.DataFrame(
        {
            "time": df["obsmjd"].to_numpy(float),
            "ra": df["ra"].to_numpy(float),
            "dec": df["dec"].to_numpy(float),
            "filter": df["filter"].astype(str).to_numpy(),
            "maglim": df["maglim"].to_numpy(float),
            "seeing": df["seeing"].to_numpy(float),
            "exptime": df["exptime"].to_numpy(float),
            "airmass": df["airmass"].to_numpy(float),
        }
    )
    obstable = ZTFMaglimObsTable(table, saturation_mags={"g": 12.5, "r": 12.5, "i": 12.5})
    filters = sorted(table["filter"].unique())
    passbands = PassbandGroup(
        given_passbands=[
            Passband.from_sncosmo("ZTF", f, f"ztf{f}", delta_wave=cfg.get("delta_wave", 10.0))
            for f in filters
        ]
    )
    return SurveySetup(
        name=cfg.get("label", "ZTF"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        snr_detect=cfg.get("snr_detect", 5.0),
        min_visits=cfg.get("min_visits", 10),
        meta={"source": cfg["obslog"]},
    )
