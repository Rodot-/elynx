"""Negative model fluxes must not give NaN photometry (Roman, TRAIN_02/03 bug)."""

import numpy as np
import pytest

from elynx.config import load_config
from elynx.pipeline import build_surveys
from elynx.simulate import observe


class _Spec:
    def __init__(self, flux):
        self.value = flux

    def flux(self, passbands, t, filt, state, params):
        return np.full(len(t), self.value)


@pytest.mark.parametrize(
    "survey",
    ["roman", pytest.param("rubin", marks=pytest.mark.slow)],  # rubin needs the OpSim
)
@pytest.mark.parametrize("flux", [-1.0e5, 0.0, 1.0e3])
def test_negative_flux_is_finite(survey, flux):
    cfg = load_config(None, {})
    cfg["surveys"] = [survey]
    s = build_surveys(cfg)[0]
    idx = np.arange(50)
    t = s.times[idx]
    p = observe(s, _Spec(flux), None, {}, t, t, s.filters[idx], idx, np.random.default_rng(1))
    assert np.isfinite(p["FLUXCAL"]).all() and np.isfinite(p["FLUXCALERR"]).all()
    assert (p["FLUXCALERR"] > 0).all()
    assert np.array_equal(
        p["EXPTIME"], s.obstable.get_value_per_row("exptime", indices=idx).astype(np.float32)
    )
    assert (p["EXPTIME"] > 0).all()
    if flux < 0:
        assert not p["DETECT"].any()


class _Model:
    def evaluate_bandfluxes(self, passbands, times, filters, state):
        return np.array([-2.0, 0.0, 3.0])


def test_clip_negative_setting():
    from elynx.models.factory import ModelSpec

    spec = ModelSpec("m", _Model(), None, None, (0, 1))
    t = np.zeros(3)
    assert spec.flux(None, t, None, None).tolist() == [-2.0, 0.0, 3.0]
    spec.clip_negative = True
    assert spec.flux(None, t, None, None).tolist() == [0.0, 0.0, 3.0]
    spec.lens = {"enabled": True}
    p = {"lens_nimg": 2, "lens_mu1": 2.0, "lens_mu2": 1.0, "lens_dt1": 0.0, "lens_dt2": 1.0}
    assert spec.flux(None, t, None, None, p).tolist() == [0.0, 0.0, 9.0]


def test_negative_flux_defaults():
    from elynx.pipeline import compat_value, negative_flux

    assert negative_flux(load_config(None, {})) == "zero"  # new runs
    assert compat_value({}, "negative_flux") == "keep"  # datasets made before the setting
    for run in ("final_10k", "train_02", "train_03"):
        assert negative_flux(load_config(f"configs/runs/{run}.yaml", {})) == "keep"
    with pytest.raises(ValueError):
        negative_flux({"negative_flux": "maybe"})
