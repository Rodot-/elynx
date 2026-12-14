"""Per-object host R_V (issue #92): ``host_dust.rv: {mean, sigma}``."""

import numpy as np
import pytest

from elynx.config import load_class_config
from elynx.models.factory import (
    ClippedExtinctionEffect,
    _host_dust_sampler,
    sample_host_av,
    sample_host_rv,
)


def test_rv_draws_stay_in_the_ccm89_range():
    rv = sample_host_rv(np.random.default_rng(0), 20000, {"mean": 2.59, "sigma": 0.62})
    assert rv.min() >= 2.0 and rv.max() <= 6.0
    # truncating the low tail moves the mean up a little
    assert 2.7 < rv.mean() < 3.0


def test_rv_limits_outside_ccm89_are_refused():
    with pytest.raises(ValueError):
        sample_host_rv(np.random.default_rng(0), 10, {"mean": 2.5, "sigma": 0.5, "min": 1.0})


def test_fixed_rv_draws_are_unchanged():
    # a number for rv gives the same random numbers as before the option existed
    cfg = {"host_dust": {"tau": 0.329, "av_max": 2.0, "rv": 2.9}}
    draw, _ = _host_dust_sampler(cfg)
    got = draw(100, np.random.default_rng(3))
    want = sample_host_av(np.random.default_rng(3), 100, tau=0.329, av_max=2.0) / 2.9
    assert set(got) == {"host_ebv"}
    assert np.array_equal(got["host_ebv"], want)


def test_per_object_rv_is_drawn_and_stored():
    cfg = {"host_dust": {"tau": 0.329, "av_max": 2.0, "rv": {"mean": 2.59, "sigma": 0.62}}}
    draw, _ = _host_dust_sampler(cfg)
    got = draw(500, np.random.default_rng(4))
    av = got["host_ebv"] * got["host_rv"]
    assert np.all(av >= 0) and np.all(av <= 2.0 + 1e-9)
    assert got["host_rv"].std() > 0.2


def test_effect_uses_the_object_rv():
    eff = ClippedExtinctionEffect(
        "CCM89",
        ebv=0.0,
        frame="rest",
        r_v=2.9,
        backend="dust_extinction",
        ebv_param_name="host_ebv",
        rv_param_name="host_rv",
    )
    w = np.linspace(3000.0, 9000.0, 50)
    flux = np.ones((3, 50))
    fixed = eff.apply(flux, wavelengths=w, host_ebv=0.2, host_rv=2.9)
    low = eff.apply(flux, wavelengths=w, host_ebv=0.2, host_rv=2.1)
    high = eff.apply(flux, wavelengths=w, host_ebv=0.2, host_rv=5.0)
    # same E(B-V): a larger R_V means more extinction (A_V = R_V E(B-V))
    assert np.all(high[:, 25] < fixed[:, 25]) and np.all(fixed[:, 25] < low[:, 25])
    # without the parameter, the class's R_V is used
    assert np.allclose(eff.apply(flux, wavelengths=w, host_ebv=0.2), fixed)


def test_template_class_with_rv_population_builds():
    from elynx.models.factory import build_model

    cfg = load_class_config("SNIa-Hsiao")
    cfg["host_dust"] = {"tau": 0.329, "av_max": 2.0, "rv": {"mean": 2.59, "sigma": 0.62}}
    spec = build_model(cfg)
    assert "host_rv" in spec.model.setters
    p = spec.sample(50, np.full(50, 0.1), np.random.default_rng(5), np.full(50, 38.3))
    assert {"host_ebv", "host_rv"} <= set(p)
