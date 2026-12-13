"""Per-class host models (hosts.class_models; SCOTCH-style, issues #61 and #29)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from astropy.cosmology import FlatLambdaCDM

from elynx import DATA_DIR
from elynx.hosts import (
    HostLibrary,
    garn_best_attenuation,
    host_model_weights,
    light_fraction_radius,
    mannucci_metallicity,
)
from elynx.simulate import apply_host_effects

LIB = DATA_DIR / "hosts/cosmos2020_hostlib.parquet"
needs_lib = pytest.mark.skipif(not LIB.exists(), reason="COSMOS2020 host library not fetched")


@pytest.fixture(scope="module")
def lib():
    return HostLibrary({}, FlatLambdaCDM(H0=70, Om0=0.3))


def test_mannucci_reference_values():
    # Eq. 2 at log M = 10, log SFR = 0 gives 8.90; it rises with mass and falls with SFR
    assert mannucci_metallicity(np.array([10.0]), np.array([0.0]))[0] == pytest.approx(8.90)
    z = mannucci_metallicity(np.array([10.0, 10.5, 10.0]), np.array([0.0, 0.0, 1.0]))
    assert z[1] > z[0] > z[2]
    # low-mass branch (mu_0.32 < 9.5)
    assert mannucci_metallicity(np.array([9.0]), np.array([0.0]))[0] == pytest.approx(
        8.93 + 0.51 * (9.0 - 10.0)
    )


def test_garn_best_reference():
    assert garn_best_attenuation(np.array([10.0]))[0] == pytest.approx(0.91)
    a = garn_best_attenuation(np.array([9.0, 10.0, 11.0]))
    assert a[0] < a[1] < a[2]


def test_light_fraction_radius_inverts_disk_profile():
    f = np.array([0.0, 0.1, 0.3, 0.5, 0.9])
    x = light_fraction_radius(f)
    assert np.allclose(1 - (1 + x) * np.exp(-x), f, atol=1e-10)
    assert x[3] == pytest.approx(1.678, abs=1e-3)  # half-light radius = 1.678 scale lengths


def test_weights_cuts_tapers_and_presets():
    logm = np.array([9.0, 10.0, 11.0, 11.0])
    logsfr = np.array([0.0, 0.0, 0.0, -3.0])  # last one passive: log sSFR = -14
    metal = mannucci_metallicity(logm, logsfr)
    one = np.ones(4)
    w = host_model_weights(logm, logsfr, metal, {"mass_power": 0.16, "ssfr_cut": -11.5}, one)
    assert w[3] == 0 and w[0] < w[1] < w[2]
    iax = host_model_weights(
        logm, logsfr, metal, {"ssfr_taper": {"threshold": -11.5, "side": "below"}}, one
    )
    assert iax[3] == pytest.approx(np.exp(-14 + 11.5)) and iax[0] == 1
    bg = host_model_weights(
        logm, logsfr, metal, {"ssfr_taper": {"threshold": -11.5, "side": "above"}}, one
    )
    assert bg[3] == 1 and bg[0] == pytest.approx(np.exp(-(-9 + 11.5)))
    icbl = host_model_weights(
        logm,
        logsfr,
        np.array([8.5, 8.9, 8.5, 8.9]),
        {"metallicity": {"center": 8.5, "width": 0.1}},
        one,
    )
    assert icbl[0] == 1 and icbl[1] < 0.01
    gv = host_model_weights(
        logm,
        np.array([-1.0, -1.0, 0.0, -3.0]),
        metal,
        {"ssfr_peak": {"center": -11.0, "width": 0.5}},
        one,
    )  # log sSFR: -10, -11, -11, -14
    assert gv[1] == 1 and gv[0] == pytest.approx(np.exp(-2.0)) and gv[3] < 1e-7
    slsn = host_model_weights(
        np.array([10.0001, 9.0]), np.array([0.0, -2.0]), metal[:2], {"preset": "slsn"}, one[:2]
    )
    assert slsn[0] == pytest.approx(1.0, abs=1e-3)  # continuous at log M = 10
    assert slsn[1] == pytest.approx(np.exp(-11 + 10))
    tde = host_model_weights(logm, logsfr, metal, {"preset": "tde"}, one)
    assert np.all(tde > 0)
    with pytest.raises(ValueError, match="preset"):
        host_model_weights(logm, logsfr, metal, {"preset": "nope"}, one)


def test_x1_mass_link():
    logm = np.array([9.5, 10.5])
    w = host_model_weights(logm, np.zeros(2), np.zeros(2), {"x1_mass": True}, np.ones(2), x1=-2.0)
    assert w[0] == pytest.approx(np.exp(-4.0)) and w[1] == 1
    w = host_model_weights(logm, np.zeros(2), np.zeros(2), {"x1_mass": True}, np.ones(2), x1=1.0)
    assert np.all(w == 1)


@needs_lib
def test_draw_without_host_model_is_unchanged(lib):
    z = np.full(30, 0.3)
    ra, dec = np.full(30, 150.0), np.full(30, 2.0)
    a = lib.draw(z, ra, dec, np.random.default_rng(1), weighting="sfr")
    b = lib.draw(z, ra, dec, np.random.default_rng(1), weighting="sfr", host_model=None)
    pd.testing.assert_frame_equal(a, b)
    assert "SIM_HOSTLESS" not in a.columns


@needs_lib
def test_draw_with_host_model(lib):
    n = 400
    z = np.full(n, 0.2)
    ra, dec = np.full(n, 150.0), np.full(n, 2.0)
    rng = np.random.default_rng(2)
    cc = {"base": "uniform", "mass_power": 0.16, "ssfr_cut": -11.5}
    h = lib.draw(z, ra, dec, rng, host_model=cc)
    assert (h["SIM_HOST_LOGSSFR"] >= -11.5).all()
    # TDEs stay in the inner 30% of the light: within 1.3 h of the centre (DDLR < 0.6)
    t = lib.draw(
        z,
        ra,
        dec,
        rng,
        host_model={
            "base": "uniform",
            "preset": "tde",
            "placement": {"light_fraction": [0.0, 0.3]},
        },
    )
    assert (t["HOSTGAL_DDLR"] < light_fraction_radius(np.array([0.3]))[0] / 1.678 + 1e-9).all()
    assert (t["SIM_HOSTLESS"] == 0).all()
    # kilonovae avoid the inner 20%; some are hostless beyond 2 half-light radii here
    k = lib.draw(
        z,
        ra,
        dec,
        rng,
        host_model={
            "base": "mass",
            "placement": {"light_fraction": [0.2, 1.0], "hostless_ddlr": 2.0},
        },
    )
    kept = k[k["SIM_HOSTLESS"] == 0]
    x_in = kept["HOSTGAL_SNSEP"] / kept["SIM_HOST_RE_PLACE"] * 1.678  # in scale lengths
    assert (x_in > light_fraction_radius(np.array([0.2]))[0] - 1e-9).all()
    # offsets use Hubble sizes, smaller than the ground-based ones in HOSTGAL_DDLR
    assert (kept["SIM_HOST_RE_PLACE"] < kept["HOSTGAL_SNSEP"] / kept["HOSTGAL_DDLR"]).all()
    lost = k[k["SIM_HOSTLESS"] == 1]
    assert 0 < len(lost) < n / 2
    assert (lost["HOSTGAL_OBJID"] == -999).all() and (lost["HOSTGAL_PHOTOZ"] == -9).all()
    assert (lost["SIM_HOST_TRUE_OBJID"] > 0).all() and (lost["SIM_HOST_LOGMASS"] > 0).all()


def test_apply_host_effects():
    hosts = pd.DataFrame({"SIM_HOST_LOGMASS": [9.0, 11.0, -999.0]})
    par = {"x0": np.ones(3), "mB": np.zeros(3), "x1": np.zeros(3)}
    apply_host_effects(par, hosts, {"mass_step": {"gamma": 0.06}})
    assert np.allclose(par["dM_host"], [0.03, -0.03, 0.0])
    assert np.allclose(par["x0"], 10 ** (-0.4 * np.array([0.03, -0.03, 0.0])))
    assert np.allclose(par["mB"], [0.03, -0.03, 0.0])
    dust = {"host_ebv": np.full(3, 0.1)}
    apply_host_effects(dust, hosts, {"dust_mass": True})
    assert dust["host_ebv"][0] < 0.1 < dust["host_ebv"][1] and dust["host_ebv"][2] == 0.1
    with pytest.raises(ValueError, match="SALT"):
        apply_host_effects({"amplitude": np.ones(3)}, hosts, {"mass_step": True})
    with pytest.raises(ValueError, match="host_dust"):
        apply_host_effects({"x0": np.ones(3)}, hosts, {"dust_mass": True})


def test_every_class_has_a_valid_host_model():
    import yaml

    from elynx import CONFIG_DIR

    for f in sorted((CONFIG_DIR / "classes").glob("*.yaml")):
        hm = yaml.safe_load(f.read_text())["host_model"]
        host_model_weights(np.array([10.0]), np.array([0.0]), np.array([8.8]), hm, np.ones(1), 0.0)
        if hm.get("mass_step"):
            assert "x1" in yaml.safe_load(f.read_text())["model"], f.name
        if hm.get("dust_mass"):  # needs host dust drawn as a parameter (SIMSED/NON1A libraries)
            cfg = yaml.safe_load(f.read_text())
            assert cfg.get("host_dust"), f.name
            assert cfg["model"].get("kind") in ("simsed", "non1a"), f.name


def test_class_hash_ignores_host_model():
    # stored class hashes (add-survey) and cached redshift limits must still match
    from elynx.pipeline import _class_hash

    cfg = {"name": "X", "model": {"type": "salt3"}, "host_weighting": "mass"}
    assert _class_hash(cfg) == _class_hash({**cfg, "host_model": {"base": "uniform"}})
    assert _class_hash(cfg) != _class_hash({**cfg, "host_weighting": "sfr"})


def test_post_starburst_flag_and_boost():
    """UVJ post-starburst flags (Whitaker+12) and the psb_boost weight (issue #68)."""
    from elynx.hosts import post_starburst

    uv = np.array([1.6, 1.6, 1.0, 2.0, 1.6, np.nan])
    vj = np.array([0.6, 1.2, 0.6, 0.6, 0.6, 0.6])
    logm = np.array([10.0, 10.0, 10.0, 10.0, 9.0, 10.0])
    # young quiescent, old quiescent, star-forming, young quiescent, too light, no colour
    assert post_starburst(uv, vj, logm).tolist() == [True, False, False, True, False, False]
    one = np.ones(3)
    flags = np.array([True, False, True])
    w = host_model_weights(
        np.full(3, 10.0), np.zeros(3), np.zeros(3), {"psb_boost": {"factor": 5}}, one, psb=flags
    )
    assert w.tolist() == [5.0, 1.0, 5.0]
    with pytest.raises(ValueError, match="rest-frame colours"):
        host_model_weights(
            np.full(3, 10.0), np.zeros(3), np.zeros(3), {"psb_boost": {"factor": 5}}, one
        )
