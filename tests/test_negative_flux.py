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


@pytest.mark.parametrize("survey", ["roman", "rubin"])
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
    if flux < 0:
        assert not p["DETECT"].any()
