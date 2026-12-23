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
    # in the bluest band, at high airmass a hot object looks fainter, a cool one brighter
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


# ---- real surveys: LSST and ZTF, airmass from their schedules (issue #172) ----


@pytest.fixture(scope="module")
def real_surveys():
    from elynx.surveys import build_survey

    on = {"_atmosphere_per_visit_real": True}
    return {"LSST": build_survey("rubin", dict(on)), "ZTF": build_survey("ztf", dict(on))}


def test_real_surveys_off_by_default():
    from elynx.pipeline import survey_overrides

    assert "_atmosphere_per_visit_real" not in survey_overrides({}, "rubin")
    assert survey_overrides({"atmosphere_per_visit_real": True}, "ztf")[
        "_atmosphere_per_visit_real"
    ]


@needs_data
def test_real_surveys_use_the_schedule_airmass(real_surveys):
    for name, s in real_surveys.items():
        va = s.visit_atmosphere
        assert va is not None and va.airmass_column == "airmass", name
        assert set(va.bands) == {pb.filter_name for pb in s.passbands.passbands.values()}
    t = 60000.2 + np.array([0.0, 0.01, 1.0, 2.0])
    x_obs = np.array([1.1, 1.3, 2.2, 4.5])
    va = real_surveys["ZTF"].visit_atmosphere
    x, w = va.conditions(0.0, t, np.random.default_rng(0), airmass_obs=x_obs)
    assert np.allclose(x, [1.1, 1.3, 2.2, 3.0])  # as recorded, capped at 3.0
    assert w[1] == pytest.approx(w[0], rel=0.01) and (w >= 2.3).all()  # one level per night


@needs_data
def test_real_surveys_calibration(real_surveys):
    sw, sf = va_mod.star_spectrum()
    sun = lambda w: np.interp(w, sw, sf)  # noqa: E731
    hot, cool = _bb(30000), _bb(3000)

    def dmag(s, band, f, x, w=4.3):
        va = s.visit_atmosphere
        std = _bandflux(s.passbands, s.passbands[band].survey, band, f)
        basis = np.array([[_bandflux(g, s.passbands[band].survey, band, f)] for g in va.basis])
        cal = va.calibrated_flux(np.array([band]), np.array([x]), np.array([w]), basis)[0]
        return -2.5 * np.log10(cal / std)

    lsst, ztf = real_surveys["LSST"], real_surveys["ZTF"]
    for b in lsst.visit_atmosphere.bands:  # at LSST's standard conditions nothing changes
        for f in (sun, hot, cool):
            assert abs(dmag(lsst, b, f, 1.2)) < 2e-3, b
    # the calibration star comes out right at any airmass (to 2 mmag: LSST u at airmass 2.9;
    # LightCurveLynx's 10 Angstrom grid against the 5 Angstrom one of the calibration)
    for s in (lsst, ztf):
        for b in s.visit_atmosphere.bands:
            assert abs(dmag(s, b, sun, 2.9)) < 2.5e-3, (s.name, b)
    # bluest bands at high airmass: a hot object looks fainter (dmag > 0) than the G star
    assert dmag(lsst, "u", hot, 2.5) > 0.01
    assert dmag(ztf, "g", hot, 2.5) > dmag(ztf, "g", hot, 1.0) > 0.0


@needs_data
def test_switch_only_for_real_surveys_with_a_section():
    from elynx.pipeline import build_surveys

    cfg = {"surveys": ["ztf", "euclid", "madeup/A/MUA001"], "atmosphere_per_visit_real": True}
    s = build_surveys(cfg)
    assert s[0].visit_atmosphere is not None
    assert s[1].visit_atmosphere is None  # Euclid: in space, no section
    assert s[2].visit_atmosphere is None  # made-up surveys follow atmosphere_per_visit only


@needs_data
def test_ps1_decam_atlas():
    """PS1 and DECam draw the airmass from their site; the others' schedules give it."""
    from elynx.surveys import build_survey

    on = {"_atmosphere_per_visit_real": True}
    t = 60000.3 + np.array([0.0, 0.01, 0.02, 1.0, 1.01, 2.0])  # pairs within a night
    for name, lat in (("ps1", 20.71), ("decam", -30.17)):
        va = build_survey(name, dict(on)).visit_atmosphere
        assert va is not None and va.airmass_column is None and va.latitude == lat, name
        x, w = va.conditions(lat, t, np.random.default_rng(0))  # overhead at transit
        assert (x >= 1.0).all() and (x <= 2.0 + 1e-6).all()
    atlas = build_survey("atlas", dict(on))
    assert atlas.visit_atmosphere is not None
    assert atlas.visit_atmosphere.airmass_column == "airmass"
    x = np.asarray(atlas.obstable["airmass"], float)
    assert (x >= 1.0).all() and 1.1 < np.median(x) < 1.4  # fields observed near transit
    for name in ("skymapper", "blackgem"):  # recorded / computed from La Silla
        s = build_survey(name, dict(on))
        assert s.visit_atmosphere is not None and s.visit_atmosphere.airmass_column == "airmass"
        x = np.asarray(s.obstable["airmass"], float)
        assert (x >= 1.0).all() and np.median(x) < 1.3, name


def test_drawn_airmass_needs_a_latitude():
    from types import SimpleNamespace

    from elynx.visit_atmosphere import build_real

    cfg = {"label": "X", "visit_atmosphere": {"per_visit": True, "airmass_column": None}}
    with pytest.raises(ValueError, match="latitude"):
        build_real(cfg, SimpleNamespace(name="X"))


def test_atlas_schedule_airmass():
    from elynx.surveys.atlas import SITES, schedule_airmass

    lat, lon = SITES["HKO"]
    t = 60000.0 + np.array([0.0, 0.25])
    gmst = (280.46061837 + 360.98564736629 * (t[0] - 51544.5)) % 360.0
    table = pd.DataFrame(
        {"time": t, "ra": (gmst + lon) % 360.0, "dec": [lat, lat], "unit": ["HKO", "HKO"]}
    )
    x = schedule_airmass(table)
    assert x[0] == pytest.approx(1.0, abs=1e-6)  # on the meridian, at the zenith
    assert x[1] > 3.0  # six hours later, near the horizon


@needs_data
@pytest.mark.slow
def test_generate_lsst_with_per_visit_atmosphere(tmp_path):
    run = tmp_path / "run.yaml"
    run.write_text("surveys: [rubin]\natmosphere_per_visit_real: true\n")
    ds = tmp_path / "out"
    cmd = [sys.executable, "-m", "elynx.cli", "generate", "-c", str(run), "-o", str(ds)]
    cmd += ["--class", "SNIa-SALT3", "--n", "5", "--seed", "3", "--jobs", "1"]
    cmd += ["--format", "parquet"]
    subprocess.run(cmd, check=True, capture_output=True)
    p = pd.concat(pd.read_parquet(f) for f in ds.rglob("*_PHOT.parquet"))
    assert len(p) and p["SIM_AIRMASS"].between(1.0, 2.95).all()  # OpSim's airmass, every visit
    assert p["SIM_ATM_DMAG"].abs().max() < 0.2
