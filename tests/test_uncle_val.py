"""The optional uncle-val noise model (LightCurveLynx >= 0.8.3), a survey setting that is off by
default."""

import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from elynx.surveys import wrap_noise_model


def _setup(name="LSST"):
    return SimpleNamespace(name=name, noise_model=object(), obstable=None, meta={})


def test_default_keeps_the_survey_noise_model():
    s = _setup()
    model = s.noise_model
    assert wrap_noise_model(s, {}).noise_model is model
    assert wrap_noise_model(s, {"noise_model": "poisson"}).noise_model is model


def test_unknown_noise_model_is_refused():
    with pytest.raises(ValueError, match="unknown noise_model"):
        wrap_noise_model(_setup(), {"noise_model": "gaussian"})


def test_rubin_model_is_refused_for_other_surveys():
    """The default model was trained on Rubin data; other surveys must name their own model."""
    with pytest.raises(ValueError, match="trained on Rubin"):
        wrap_noise_model(_setup("ZTF"), {"noise_model": "uncle_val"})


@pytest.mark.slow  # needs the OpSim schedule and the downloaded uncle-val model
def test_rubin_errors_grow_for_bright_sources():
    from elynx.surveys import build_survey

    s = build_survey("rubin", {"noise_model": "uncle_val"})
    assert s.meta["noise_model"].startswith("uncle_val:")
    idx = np.random.default_rng(0).choice(len(s.obstable), 2000)
    base = s.noise_model.base_model
    u = {}
    for f in (30.0, 3e5):  # nJy: faint, very bright
        flux = np.full(len(idx), f)
        err = base.compute_flux_error(flux, obs_table=s.obstable, indices=idx)
        u[f] = np.median(
            s.noise_model.compute_correction(flux, err, obs_table=s.obstable, indices=idx)[0]
        )
    assert 0.9 < u[30.0] < 1.1
    assert u[3e5] > 2.0


@pytest.mark.slow  # a real run with the LSST schedule
def test_generate_writes_the_uncorrected_error(tmp_path):
    out = tmp_path / "UV"
    cmd = [
        sys.executable,
        "-m",
        "elynx.cli",
        "generate",
        "-o",
        str(out),
        "--class",
        "CART",
        "--n",
        "3",
        "--seed",
        "1",
        "--jobs",
        "1",
        "--surveys",
        "rubin,ztf",
        "--format",
        "parquet",
        "--set",
        "survey_overrides.rubin.noise_model=uncle_val",
        "--set",
        "survey_overrides.rubin.uncle_val.store_uncorrected=true",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    phot = pd.concat(pd.read_parquet(f) for f in out.rglob("*PHOT.parquet"))
    lsst, ztf = phot[phot.SURVEY == "LSST"], phot[phot.SURVEY == "ZTF"]
    assert lsst.SIM_FLUXCALERR_UNCORR.notna().all() and ztf.SIM_FLUXCALERR_UNCORR.isna().all()
    assert (lsst.FLUXCALERR / lsst.SIM_FLUXCALERR_UNCORR).min() > 0.5
