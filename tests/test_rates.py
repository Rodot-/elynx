"""Rate models, redshift sampling and rate-based class sizes."""

import numpy as np
import pytest
from astropy.cosmology import FlatLambdaCDM

from elynx.rates import (
    RedshiftSampler,
    allocate_class_sizes,
    dndz,
    effective_rates,
    rate_function,
    sky_fraction,
)

COSMO = FlatLambdaCDM(70, 0.315)
IA = {"model": "powerlaw2", "terms": [[2.5e-5, 1.5, 0.0, 1.0], [9.7e-5, -0.5, 1.0, 9.9]]}


def test_rate_values():
    assert np.isclose(rate_function(IA)(0.0), 2.5e-5)
    assert np.isclose(rate_function(IA)(2.0), 9.7e-5 * 3**-0.5)
    r_cc = rate_function({"model": "cc_s15"})(0.0)
    assert 4e-5 < r_cc < 9e-5  # local CC rate ~ 0.7e-4 /yr/Mpc^3
    assert np.isclose(
        rate_function({"model": "md14", "r0": 1e-6, "scale": 2})(0.0), 2e-6, rtol=0.01
    )
    assert rate_function({"model": "tde", "r0": 1e-6})(1.2) < 1e-6
    assert rate_function(None) is None


def test_rate_sampler_matches_pdf(rng):
    s = RedshiftSampler((0.0, 1.5), IA, COSMO, mode="rate")
    z = s.sample(40000, rng)
    hist, edges = np.histogram(z, bins=15, range=(s.zmin, s.zmax), density=True)
    mid = 0.5 * (edges[1:] + edges[:-1])
    pdf = dndz(mid, s.rfunc, COSMO)
    pdf /= np.trapezoid(dndz(s.zgrid, s.rfunc, COSMO), s.zgrid)
    assert np.allclose(hist, pdf, rtol=0.08, atol=0.02)
    assert np.allclose(s.weight(z), 1.0)


def test_rate_weighted_uniform(rng):
    s = RedshiftSampler((0.0, 1.0), IA, COSMO, mode="rate_weighted_uniform")
    z = s.sample(50000, rng)
    assert abs(z.mean() - 0.5) < 0.01  # uniform generation
    w = s.weight(z)
    assert abs(w.mean() - 1.0) < 0.02  # weights average to one
    assert np.isclose(np.average(z, weights=w), np.trapezoid(s.zgrid * s.pdf, s.zgrid), rtol=0.02)


def test_no_rate_falls_back_to_uniform(rng):
    s = RedshiftSampler((0.1, 0.5), None, COSMO, mode="rate")
    assert s.mode == "uniform"
    assert np.all(s.weight(s.sample(10, rng)) == 1)


def test_allocate_class_sizes():
    sizes = allocate_class_sizes(
        {"a": 1000.0, "b": 10.0, "c": 0.0, "d": 90.0}, 2000, min_per_class=100
    )
    assert sizes["b"] == 100 and sizes["c"] == 100
    assert sizes["a"] > 10 * sizes["d"] / 2
    assert abs(sum(sizes.values()) - 2000) <= 2
    fixed = allocate_class_sizes({"a": 1.0, "b": 1.0}, 1000, 10, fixed={"c": 5})
    assert fixed["c"] == 5 and fixed["a"] == fixed["b"] == 498 or fixed["a"] + fixed["b"] == 995


def test_rate_groups_share():
    cfgs = {
        "x": {"rate": {"group": "g"}},
        "y": {"rate": {"group": "g", "group_weight": 3}},
        "z": {"rate": {}},
    }
    f = effective_rates(cfgs)
    assert np.isclose(f["x"], 0.25) and np.isclose(f["y"], 0.75) and f["z"] == 1.0


def test_sky_fraction():
    assert np.isclose(sky_fraction({"sky": {"dec_min": -90, "dec_max": 90}}), 1.0)
    assert np.isclose(sky_fraction({"sky": {"dec_min": 0, "dec_max": 90}}), 0.5)


def test_pisn_plk12_matches_snana_polynomial():
    """The PISN rate is SNANA's PISN_PLK12 fit, scaled, and never negative."""
    f = rate_function({"model": "pisn_plk12", "scale": 0.33})
    assert np.isclose(f(0.0), 0.33 * 1.98e-9)
    z = 2.0
    poly = 1.98 + 6.38 * z + 6.558 * z**2 - 4.42 * z**3 + 0.8312 * z**4 - 0.0508 * z**5
    assert np.isclose(f(z), 0.33 * poly * 1e-9)
    assert np.all(f(np.linspace(6.7, 12, 20)) == 0.0)


def test_lensing_optical_depth():
    """The lensing option multiplies the rate by tau(z), which grows as D_C^3."""
    from elynx.rates import lensing_optical_depth

    cosmo = FlatLambdaCDM(H0=70.0, Om0=0.315)
    tau = lensing_optical_depth(np.array([1.0, 2.0]), cosmo)
    assert np.allclose(tau, [1.47e-4, 5.61e-4], rtol=0.02)
    plain = rate_function(IA)
    lensed = rate_function({**IA, "lensing": {"model": "sis"}}, cosmo)
    assert np.isclose(lensed(1.5) / plain(1.5), lensing_optical_depth(1.5, cosmo))
    with pytest.raises(ValueError):
        rate_function({**IA, "lensing": {"model": "nfw"}})


def test_subtype_groups_keep_parent_rate():
    """SNIIb-ShockCooling and SNIb-CSMShock take their share out of the parent's rate (#92)."""
    from elynx.config import load_class_config

    names = ["SNIIb+HostXT_V19", "SNIIb-ShockCooling", "SNIb+HostXT_V19", "SNIb-CSMShock"]
    cfgs = {n: load_class_config(n) for n in names}
    fac = effective_rates(cfgs)
    share = {n: fac[n] * cfgs[n]["rate"]["scale"] for n in names}
    assert np.isclose(share["SNIIb+HostXT_V19"] + share["SNIIb-ShockCooling"], 0.109)
    assert np.isclose(share["SNIIb-ShockCooling"], 0.0436)
    assert np.isclose(share["SNIb-CSMShock"], 0.0054)
    # alone, the ELAsTiCC2 class keeps its full rate
    assert effective_rates({"SNIIb+HostXT_V19": cfgs["SNIIb+HostXT_V19"]}) == {
        "SNIIb+HostXT_V19": 1.0
    }
