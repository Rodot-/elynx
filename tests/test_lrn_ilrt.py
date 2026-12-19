"""LRN (Matsumoto & Metzger 2022 shell model), ILRT and luminosity-function weights (#32)."""

import numpy as np
import pandas as pd
import pytest

from elynx.config import load_class_config
from elynx.models.factory import luminosity_function_weights
from elynx.models.lrn import (
    EPS_H,
    M_P,
    MSUN,
    PC,
    X_H,
    _eos,
    _ionization,
    blackbody_flux_10pc,
    lrn_lightcurve,
)
from elynx.models.templates import TemplateLibrary


def test_saha_ionization_limits():
    rho = np.array([1e-12, 1e-12, 1e-12])
    xbar, x_h, x_he = _ionization(rho, np.array([2000.0, 1e4, 1e6]))
    assert x_h[0] < 1e-6 and xbar[0] < 1e-6  # neutral when cool
    assert x_h[2] > 0.999 and x_he[2] > 0.999 and xbar[2] == pytest.approx(1.0, abs=1e-3)
    assert 0.01 < x_h[1] < 1.0  # hydrogen recombines near 10^4 K at these densities


def test_eos_inversion_round_trip():
    eos = _eos()
    i = np.searchsorted(eos.lr, -11.0)
    for j in (200, 500, 900, 1400):  # temperatures from ~2,000 K to ~10^8 K
        t_true = 10.0 ** eos.lt[j]
        temp, *_ = eos.state(np.array([10.0 ** eos.lr[i]]), np.array([10.0 ** eos.log_u[i, j]]))
        assert temp[0] == pytest.approx(t_true, rel=0.02)


def test_lrn_plateau_matches_the_paper_scalings():
    t, lum, teff, r_lum = lrn_lightcurve(1.0, 300.0, 10.0)
    # Matsumoto & Metzger (2022) Eqs. 16-18 / A13-A14: t_pl ~140-150 d, L_pl ~5-6e38 erg/s
    plateau = (t > 40) & (t < 100)
    assert 2e38 < np.median(lum[plateau]) < 1.2e39
    end = t[(lum > 0.1 * np.median(lum[plateau])) & (t > 40)].max()
    assert 80 < end < 200
    assert np.all(teff[plateau] > 1500) and np.all(teff[plateau] < 6000)
    # energy: radiated <= initial kinetic energy + all H/He ionization energy
    e_rad = np.sum(lum[1:] * np.diff(t * 86400.0))
    e_max = 0.5 * MSUN * (300e5) ** 2 + MSUN * X_H / M_P * EPS_H * 1.5
    assert 0 < e_rad < e_max
    assert lum[-1] == 0 or lum[-1] < 1e-3 * lum.max()  # dark at the end, no late rise


def test_emitting_radius_scale_tunes_only_the_temperature():
    t, lum, teff, r_lum = lrn_lightcurve(1.0, 300.0, 10.0)
    t2, lum2, teff2, r2 = lrn_lightcurve(1.0, 300.0, 10.0, r_lum_scale=0.43)
    assert np.array_equal(lum, lum2)
    on = lum > 0
    assert np.allclose(teff2[on], teff[on] * 0.43**-0.5)
    with pytest.raises(ValueError):
        lrn_lightcurve(1.0, 300.0, 10.0, r_lum_scale=0.0)


def test_more_mass_means_a_longer_plateau():
    def end(m):
        t, lum, *_ = lrn_lightcurve(m, 300.0, 10.0)
        late = t > 20
        return t[late][lum[late] > 0.1 * lum[late].max()].max()

    assert end(10.0) > 1.3 * end(1.0)


def test_blackbody_flux_integrates_to_the_luminosity():
    waves = np.geomspace(300.0, 3e6, 20000)
    f = blackbody_flux_10pc(waves, np.array([1e39]), np.array([4000.0]))
    total = np.trapezoid(f[0], waves) * 4 * np.pi * (10 * PC) ** 2
    assert total == pytest.approx(1e39, rel=0.01)


def _toy_library(mags):
    """Flat-spectrum templates scaled to the given peak AB magnitudes in sdssr."""
    ph = np.array([0.0, 1.0, 2.0])
    wv = np.linspace(3000.0, 11000.0, 200)
    c_aa = 2.99792458e18
    fl = []
    for m in mags:
        fnu = 10 ** (-0.4 * (m + 48.6))
        f = np.outer([0.5, 1.0, 0.5], fnu * c_aa / wv**2)
        fl.append(f)
    params = pd.DataFrame({"i": np.arange(len(mags))})
    return TemplateLibrary("toy", [ph] * len(mags), [wv] * len(mags), fl, params, 1.0)


def test_luminosity_function_weights():
    rng = np.random.default_rng(1)
    mags = rng.uniform(-17.0, -10.0, 4000)
    lib = _toy_library(mags)
    got, _ = lib.peak_absmag("sdssr")
    assert np.allclose(got, mags, atol=0.01)
    w = luminosity_function_weights(lib, {"band": "sdssr", "slope": -2.5, "range": [-16, -11]})
    assert np.all(w[(mags < -16) | (mags > -11)] == 0)
    w = w / w.sum()
    # dN/dM ~ 10^(0.6 M): one magnitude fainter is 10^0.6 ~ 4 times more common
    a = w[(mags > -13) & (mags < -12)].sum()
    b = w[(mags > -14) & (mags < -13)].sum()
    assert a / b == pytest.approx(10**0.6, rel=0.15)


def test_lrn_and_ilrt_classes():
    lrn, ilrt = load_class_config("LRN"), load_class_config("ILRT")
    assert (lrn["gentype"], lrn["classid"]) == (190, 2244)
    assert (ilrt["gentype"], ilrt["classid"]) == (191, 2244)
    assert lrn["model"]["kind"] == "lrn" and ilrt["model"]["redback_model"] == "csm_nickel"
    assert lrn["model"]["luminosity_function"] == {
        "band": "sdssr",
        "slope": -2.5,
        "range": [-16.0, -11.0],
    }
    # rates: Karambelkar et al. 2023, on the cc_s15 shape (6.17e-5 per Mpc^3 per yr at z = 0)
    assert 6.17e-5 * lrn["rate"]["scale"] == pytest.approx(7.8e-5, rel=0.01)
    assert 6.17e-5 * ilrt["rate"]["scale"] == pytest.approx(2.0e-5, rel=0.02)
    # 56Ni mass f_nickel * mej stays within Cai et al. (2021)'s 1e-4 - 5e-3 Msun
    p = ilrt["model"]["priors"]
    lo = p["f_nickel"]["loguniform"][0] * p["mej"]["loguniform"][0]
    hi = p["f_nickel"]["loguniform"][1] * p["mej"]["loguniform"][1]
    assert lo >= 4e-5 and hi <= 5e-3


@pytest.mark.slow
def test_lrn_library_builds():
    from elynx.models.factory import build_model

    cfg = load_class_config("LRN")
    cfg["model"]["n_templates"] = 6
    spec = build_model(cfg)
    n = 4000
    out = spec.sample(n, np.full(n, 0.01), np.random.default_rng(2), np.full(n, 33.2))
    assert len(out) > 0
