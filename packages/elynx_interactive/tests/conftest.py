"""A tiny dataset in the elynx folder layout, with every file type the dashboard reads."""

import json

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

MODELS = {"SNIa-SALT3": 120, "TDE": 30, "KN_K17": 10}
NAME = "TINY_DS"


def write_tiny(root, name=NAME, seed=0):
    rng = np.random.default_rng(seed)
    ddir = root / name
    ddir.mkdir()
    (ddir / "A_DATASET.json").write_text(
        json.dumps({"genversion": name, "elynx_version": "0.9.0"})
    )
    (ddir / "A_RECIPE.yaml").write_text("steps:\n- generate: {}\n")
    (ddir / "A_HISTORY.TXT").write_text("2026-12-20 GENERATE tiny\n")
    (ddir / "A_SURVEYS").mkdir()
    (ddir / "A_SURVEYS" / "MUA001.yaml").write_text("builder: custom\n")  # a made-up survey
    snid = 1
    wave_min, wave_max = np.arange(4000, 8000, 100.0), np.arange(4100, 8100, 100.0)
    hwave = np.geomspace(1000, 50000, 50)
    for model, n in MODELS.items():
        pdir = ddir / f"{name}_{model}" / "parquet"
        pdir.mkdir(parents=True)
        for part, ids in (
            ("0001", np.arange(snid, snid + n // 2)),
            ("0002", np.arange(snid + n // 2, snid + n)),
        ):
            ids = ids.astype(str)
            m = len(ids)
            head = pd.DataFrame(
                {
                    "SNID": ids,
                    "RA": rng.uniform(0, 360, m),
                    "DEC": rng.uniform(-80, 30, m),
                    "REDSHIFT_FINAL": rng.uniform(0.01, 1, m),
                    "SIM_PEAKMJD": rng.uniform(60000, 60300, m),
                    "HOSTGAL_LOGMASS": rng.uniform(8, 11.5, m),
                    "NOBS_LSST": rng.integers(5, 200, m),
                    "NOBS_ZTF": rng.integers(0, 50, m),
                    "SIM_TYPE_NAME": model,
                }
            )
            if model == "TDE":
                head["SIM_TDE_ONLY"] = rng.uniform(size=m)  # a column only one model has
            head.to_parquet(pdir / f"{name}_{model}-{part}_HEAD.parquet", index=False)
            rows = []
            for s, t0 in zip(ids, head["SIM_PEAKMJD"], strict=True):
                for survey, band in (("LSST", "g"), ("LSST", "r"), ("ZTF", "r"), ("MUA001", "b1")):
                    t = t0 + np.arange(-30, 60, 3.0)
                    true = 1000 * np.exp(-0.5 * ((t - t0) / 15) ** 2)
                    err = np.full(len(t), 30.0)
                    flux = true + rng.normal(0, 30, len(t))
                    rows.append(
                        pd.DataFrame(
                            {
                                "MJD": t,
                                "BAND": band,
                                "SURVEY": survey,
                                "PHOTFLAG": np.where(flux / err > 5, 4096, 0).astype(np.int32),
                                "FLUXCAL": flux,
                                "FLUXCALERR": err,
                                "SIM_FLUXCAL_TRUE": true,
                                "SNID": s,
                            }
                        )
                    )
            pd.concat(rows).to_parquet(pdir / f"{name}_{model}-{part}_PHOT.parquet", index=False)
            tg = np.arange(-40, 70, 0.5)
            grid = pd.DataFrame(
                [
                    {
                        "SNID": s,
                        "SURVEY": "LSST",
                        "BAND": b,
                        "MJD_START": t0 - 40,
                        "MJD_STEP": 0.5,
                        "NGRID": len(tg),
                        "SIM_FLUXCAL_TRUE": (1000 * np.exp(-0.5 * (tg / 15) ** 2)).astype(
                            np.float32
                        ),
                    }
                    for s, t0 in zip(ids, head["SIM_PEAKMJD"], strict=True)
                    for b in "gr"
                ]
            )
            grid.to_parquet(pdir / f"{name}_{model}-{part}_TRUEGRID.parquet", index=False)
            if model == "SNIa-SALT3" and part == "0001":  # spectra for the first 3 objects
                k = len(wave_min)
                spec = pa.table(
                    {
                        "SNID": ids[:3],
                        "MJD": [60100.0] * 3,
                        "EXPTIME": [2700.0] * 3,
                        "FLUX": [rng.normal(1, 0.1, k).tolist() for _ in range(3)],
                        "FLUXERR": [[0.1] * k] * 3,
                        "SIM_FLUX_TRUE": [[1.0] * k] * 3,
                        "SIM_FLUX_HOST": [[0.2] * k] * 3,
                    }
                )
                meta = {
                    b"elynx_spectra": json.dumps(
                        {"wave_min": wave_min.tolist(), "wave_max": wave_max.tolist()}
                    ).encode()
                }
                pq.write_table(
                    spec.replace_schema_metadata(meta),
                    pdir / f"{name}_{model}-{part}_SPEC.parquet",
                )
            hs = pa.table({"SNID": ids, "FNU_UJY": [rng.uniform(1, 10, 50).tolist() for _ in ids]})
            meta = {b"elynx_hostsed": json.dumps({"wave_angstrom": hwave.tolist()}).encode()}
            pq.write_table(
                hs.replace_schema_metadata(meta), pdir / f"{name}_{model}-{part}_HOSTSED.parquet"
            )
        snid += n
    return ddir


@pytest.fixture(scope="session")
def tiny(tmp_path_factory):
    return write_tiny(tmp_path_factory.mktemp("ds"))


@pytest.fixture(autouse=True)
def _no_real_state(tmp_path_factory, monkeypatch):
    """Keep tests out of the user's run records and settings."""
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path_factory.mktemp("elynx_state")))
    monkeypatch.setenv("ELYNX_SETTINGS_DIR", str(tmp_path_factory.mktemp("elynx_config")))
