"""Rate models, redshift sampling and rate-based class sizes."""

import numpy as np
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
