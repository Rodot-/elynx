"""A different atmosphere for every visit of a made-up ground survey (issue #57)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import elynx
from elynx import visit_atmosphere as va_mod
from elynx.visit_atmosphere import airmass, hour_angle_limit, site_latitude

needs_data = pytest.mark.skipif(
    not (elynx.DATA_DIR / va_mod.STAR_FILE).exists()
    or not (elynx.DATA_DIR / "passbands" / "atmosphere").exists(),
    reason="star spectrum or atmosphere curves not downloaded",
)
ATM = {"airmass": 1.2, "pwv_mm": 4.3, "per_visit": True}


def test_airmass_and_hour_angle_limit():
    assert airmass(-30.0, -30.0, np.array([0.0]))[0] == pytest.approx(1.0)
    assert airmass(0.0, 0.0, np.array([60.0]))[0] == pytest.approx(2.0)
    assert np.isinf(airmass(0.0, 0.0, np.array([120.0]))[0])  # below the horizon
    assert hour_angle_limit(0.0, 0.0, 2.0) == pytest.approx(60.0)
    assert hour_angle_limit(-30.0, 60.0, 2.0) == 0.0  # never that high: seen at transit
    assert hour_angle_limit(-80.0, -85.0, 2.0) == 180.0  # always that high


def test_site_latitude_is_fixed_by_the_label():
    lats = [site_latitude(f"MU{k:03d}") for k in range(200)]
    assert site_latitude("MU001") == site_latitude("MU001")
    assert all(19.0 <= abs(x) <= 40.0 for x in lats)
    assert 0 < sum(x > 0 for x in lats) < len(lats)


@pytest.fixture(scope="module")
def survey():
    from elynx.surveys import build_survey

    return build_survey("madeup/examples/ground_4m", {"atmosphere": ATM})


def _bandflux(group, label, band, f):
    pb = group.passbands[f"{label}_{band}"]
    return float(pb.fluxes_to_bandflux(f(pb.waves)[None, :])[0])


def _bb(temp):
    h, c, k = 6.626e-27, 2.998e10, 1.381e-16
    return lambda w: (c / (w * 1e-8)) ** 3 / np.expm1(h * c / (w * 1e-8) / (k * temp))


@needs_data
def test_only_bands_without_their_own_atmosphere(survey):
    va = survey.visit_atmosphere
    assert va is not None and va.bands == ("b1", "b2", "b3")  # b4 is DECam z (atmosphere in it)
    assert va.latitude == site_latitude("MUGROUND")


@needs_data
def test_calibration_on_a_g_star(survey):
    va = survey.visit_atmosphere
    sw, sf = va_mod.star_spectrum()
    sun = lambda w: np.interp(w, sw, sf)  # noqa: E731
    conds = [(1.2, 4.3), (1.0, 2.3), (2.0, 6.0), (2.9, 9.5)]
    for b in va.bands:
        for name, f in (("sun", sun), ("cool", _bb(3000)), ("hot", _bb(30000))):
            std = _bandflux(survey.passbands, survey.name, b, f)
            basis = np.array([[_bandflux(g, survey.name, b, f)] for g in va.basis])
            for x, w in conds:
                cal = va.calibrated_flux(np.array([b]), np.array([x]), np.array([w]), basis)[0]
                dmag = -2.5 * np.log10(cal / std)
                if (x, w) == (1.2, 4.3) or name == "sun":  # standard conditions, or the star
                    assert abs(dmag) < 5e-4, (b, name, x, w, dmag)
    # in the bluest band, at high airmass a hot object looks brighter, a cool one fainter
    hot = _bandflux(survey.passbands, survey.name, "b1", _bb(30000))
    basis = np.array([[_bandflux(g, survey.name, "b1", _bb(30000))] for g in va.basis])
    cal = va.calibrated_flux(np.array(["b1"]), np.array([2.5]), np.array([4.3]), basis)[0]
    assert -2.5 * np.log10(cal / hot) > 0.01


@needs_data
def test_conditions(survey):
    va = survey.visit_atmosphere
    t = 60000.2 + np.arange(0.0, 30.0, 1.0)
    x1, w1 = va.conditions(va.latitude, t, np.random.default_rng(1))
    x2, w2 = va.conditions(va.latitude + 40.0, t, np.random.default_rng(2))
    assert np.allclose(w1, w2)  # water vapour: one per survey and night, for every object
    assert (x1 >= 1.0).all() and (x1 <= 2.0 + 1e-9).all()  # within the hour-angle range
    assert len(np.unique(np.round(w1, 6))) > 10
    assert x2.mean() > x1.mean()  # farther from the zenith


@needs_data
def test_switch_only_for_surveys_with_an_atmosphere():
    from elynx.pipeline import build_surveys

    cfg = {
        "surveys": ["madeup/examples/ground_4m", "madeup/A/MUA001"],
        "atmosphere_per_visit": True,
    }
    cfg["survey_overrides"] = {"madeup/examples/ground_4m": {"atmosphere": {"airmass": 1.3}}}
    s = build_surveys(cfg)
    assert s[0].visit_atmosphere is not None  # atmosphere given: per visit
    assert s[1].visit_atmosphere is None  # set A has no atmosphere: unchanged


@needs_data
@pytest.mark.slow
def test_generate_with_per_visit_atmosphere(tmp_path):
    run = tmp_path / "run.yaml"
    run.write_text(
        "surveys: [madeup/examples/ground_4m]\n"
        "survey_overrides: {madeup/examples/ground_4m: {coverage: 1.0, "
        "atmosphere: {airmass: 1.2, pwv_mm: 4.3}}}\n"
        "atmosphere_per_visit: true\n"
        "trigger: {surveys: any}\n"
    )
    ds = tmp_path / "out"
    cmd = [sys.executable, "-m", "elynx.cli", "generate", "-c", str(run), "-o", str(ds)]
    cmd += [
        "--class",
        "SNIa-SALT3",
        "--n",
        "10",
        "--seed",
        "2",
        "--jobs",
        "1",
        "--format",
        "parquet",
    ]
    subprocess.run(cmd, check=True, capture_output=True)
    p = pd.concat(pd.read_parquet(f) for f in ds.rglob("*_PHOT.parquet"))
    has = p["BAND"].isin(["b1", "b2", "b3"])
    assert has.any() and (~has).any()
    assert p.loc[has, "SIM_AIRMASS"].between(1.0, 3.0).all()
    assert p.loc[has, "SIM_PWV_MM"].between(2.3, 10.0).all()
    assert p.loc[~has, ["SIM_AIRMASS", "SIM_PWV_MM", "SIM_ATM_DMAG"]].isna().all().all()
    d = p.loc[has & p["SIM_ATM_DMAG"].notna(), "SIM_ATM_DMAG"]
    assert len(d) and d.abs().max() < 0.2 and d.abs().max() > 0
