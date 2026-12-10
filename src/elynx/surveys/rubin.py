"""Rubin/LSST survey from an OpSim database."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.obstable.opsim import OpSim

from elynx import DATA_DIR
from elynx.surveys.base import SurveySetup

_COLS = [
    "observationStartMJD",
    "fieldRA",
    "fieldDec",
    "band",
    "visitExposureTime",
    "numExposures",
    "fiveSigmaDepth",
    "seeingFwhmEff",
    "skyBrightness",
    "airmass",
    "rotSkyPos",
]


def load_opsim_table(db_path: Path, sql_where: str | None = None) -> pd.DataFrame:
    """Read the needed OpSim columns (cached as parquet next to ``data/derived``).

    Parameters
    ----------
    db_path : Path
        OpSim database (``.db``).
    sql_where : str, optional
        SQL condition on the visits; results with a condition are not cached.

    Returns
    -------
    pandas.DataFrame
        One row per visit.
    """
    cache = DATA_DIR / "derived" / f"{db_path.stem}_visits.parquet"
    if cache.exists() and sql_where is None:
        return pd.read_parquet(cache)
    query = f"SELECT {', '.join(_COLS)} FROM observations"
    if sql_where:
        query += f" WHERE {sql_where}"
    with sqlite3.connect(f"file:{db_path}?mode=ro", uri=True) as con:
        df = pd.read_sql_query(query, con)
    df = df.rename(columns={"band": "filter"})
    if sql_where is None:
        cache.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache)
    return df


def build_rubin(cfg: dict) -> SurveySetup:
    """Build the Rubin LSST (from an OpSim database) survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration.

    Returns
    -------
    SurveySetup
    """
    db_path = DATA_DIR / cfg["opsim_db"]
    df = load_opsim_table(db_path, cfg.get("sql_where"))
    obstable = OpSim(df, detector_footprint=cfg.get("detector_footprint"))
    passbands = PassbandGroup.from_preset(
        "LSST",
        table_dir=DATA_DIR / "passbands",
        delta_wave=cfg.get("delta_wave", 10.0),
        trim_quantile=cfg.get("trim_quantile", 1e-3),
    )
    return SurveySetup(
        name=cfg.get("label", "LSST"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        snr_detect=cfg.get("snr_detect", 5.0),
        min_visits=cfg.get("min_visits", 10),
        meta={"source": str(db_path.name)},
    )
