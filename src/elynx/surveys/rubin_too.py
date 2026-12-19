"""Rubin target-of-opportunity (ToO) follow-up of gravitational-wave alerts.

Objects of classes with ``gw_detection`` (for example KN-GW) get the "gold" sequence of the Rubin
ToO plan (Andreoni et al. 2024, Rubin ToO 2024 report): on night 0 three scans in g, r and i (120 s
each), then one scan in r and i (180 s) on nights 1, 2 and 3. Only a share of alerts can be
observed (``fraction``; about 1/3 of GW events are in Rubin's night sky with templates, Andreoni et
al. 2024).

Depths come from the OpSim baseline (the median 30-second-visit depth per band, scaled as 1.25
log10(t / 30 s) for longer exposures); seeing, sky brightness and airmass are the OpSim medians.
"""

from __future__ import annotations

import math

import pandas as pd
from lightcurvelynx.astro_utils.passbands import PassbandGroup
from lightcurvelynx.noise_models.base_noise_models import PoissonFluxNoiseModel
from lightcurvelynx.obstable.opsim import OpSim

from elynx import DATA_DIR
from elynx.surveys.base import SurveySetup
from elynx.surveys.rubin import load_opsim_table


def build_rubin_too(cfg: dict) -> SurveySetup:
    """Build the Rubin GW ToO follow-up survey.

    Parameters
    ----------
    cfg : dict
        The survey configuration (``configs/surveys/rubin_too.yaml``).

    Returns
    -------
    SurveySetup
    """
    df = load_opsim_table(DATA_DIR / cfg["opsim_db"])
    df = df[df["visitExposureTime"].between(29.0, 31.0)]  # standard 30 s visits
    med = df.groupby("filter")[
        ["fiveSigmaDepth", "seeingFwhmEff", "skyBrightness", "airmass"]
    ].median()
    epochs: list[dict] = [
        {
            "delay_days": float(e["delay_days"]),
            "filters": [str(f) for f in e["filters"]],
            "exptime": float(e["exptime"]),
        }
        for e in cfg["epochs"]
    ]
    combos: list[tuple[str, float]] = sorted(
        {(f, float(e["exptime"])) for e in epochs for f in e["filters"]}
    )
    rows = []
    for f, t in combos:
        m = {k: float(v) for k, v in med.loc[f].to_dict().items()}
        rows.append(
            {
                "observationStartMJD": 0.0,
                "fieldRA": 0.0,
                "fieldDec": 0.0,
                "filter": f,
                "visitExposureTime": t,
                "numExposures": 1,
                "fiveSigmaDepth": m["fiveSigmaDepth"] + 1.25 * math.log10(t / 30.0),
                "seeingFwhmEff": m["seeingFwhmEff"],
                "skyBrightness": m["skyBrightness"],
                "airmass": m["airmass"],
                "rotSkyPos": 0.0,
            }
        )
    obstable = OpSim(pd.DataFrame(rows))
    passbands = PassbandGroup.from_preset(
        "LSST",
        table_dir=DATA_DIR / "passbands",
        delta_wave=cfg.get("delta_wave", 10.0),
        trim_quantile=cfg.get("trim_quantile", 1e-3),
    )
    fu = {
        "trigger_survey": cfg.get("trigger_survey", "GW"),
        "fraction": float(cfg.get("fraction", 1.0)),
        "start_days": [float(x) for x in cfg.get("start_days", [0.0, 1.0])],
        "epochs": epochs,
        "zmin": float(cfg.get("zmin", 0.0)),
        "zmax": float(cfg.get("zmax", 99.0)),
    }
    return SurveySetup(
        name=cfg.get("label", "LSST_TOO"),
        obstable=obstable,
        passbands=passbands,
        noise_model=PoissonFluxNoiseModel(),
        location_free=True,
        field_weights={"followup": 1.0},
        snr_detect=cfg.get("snr_detect", 5.0),
        kind="followup",
        meta={
            "source": f"Rubin ToO follow-up after the {fu['trigger_survey']} alert",
            "followup": fu,
            "row_of": {f"{f}|{t:g}": k for k, (f, t) in enumerate(combos)},
            "row_of_filter": {f: k for k, (f, _) in enumerate(combos)},
            "median_depth_30s": {f: float(v) for f, v in med["fiveSigmaDepth"].items()},
        },
    )


__all__ = ["build_rubin_too"]
