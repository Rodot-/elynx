"""Made-up surveys: the ``custom`` builder, ``elynx make-surveys``, their cards and add-survey."""

import copy

import numpy as np
import pandas as pd
import pytest
import yaml
from test_add_survey import PROV, _aug_ctx
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)

from elynx.augment import augment_chunk
from elynx.io import read_chunk, write_chunk
from elynx.madeup import _draw, check_survey, expected_rows, make_surveys
from elynx.pipeline import trigger_surveys
from elynx.simulate import simulate_batch
from elynx.surveys.custom import (
    band_setup,
    build_custom,
    curve_stats,
    depth_5sigma,
    diffraction_fwhm_arcsec,
    filter_curve,
    zp_per_sec,
)

BASE = {
    "builder": "custom",
    "label": "MUTEST",
    "made_up": True,
    "site": "ground",
    "aperture_m": 4.0,
    "pixel_scale": 0.25,
    "read_noise": 6.0,
    "coverage": 0.5,
    "cadence_seed": 3,
    "start_mjd": 60000.0,
    "duration_days": 730.0,
    "season_days": 200.0,
    "seeing_scatter": 0.0,
    "sky_scatter": 0.0,
    "depth_scatter": 0.0,
    "bands": {
        "x": {"shape": "tophat", "center": 4750, "width": 1400, "peak": 0.5, "exptime": 60},
        "y": {"shape": "gaussian", "center": 6250, "width": 1300, "peak": 0.5, "exptime": 60},
    },
    "tiers": {"wide": {"n_groups": 20, "cadence_days": 3.0, "bands_per_visit": 1}},
}


def _cfg(**kw):
    c = copy.deepcopy(BASE)
    c.update(kw)
    return c


# ----------------------------------------------------------------------------- filters and physics
def test_tophat_and_gaussian_curves():
    t = filter_curve({"shape": "tophat", "center": 5000, "width": 1000, "peak": 0.4})
    s = curve_stats(t)
    assert t[:, 1].max() == pytest.approx(0.4)
    assert s["mean_A"] == pytest.approx(5000, abs=1)
    assert s["width_A"] == pytest.approx(1000, rel=0.02)  # width at half height = area / peak
    g = filter_curve({"shape": "gaussian", "center": 7000, "width": 1000, "peak": 0.5})
    sigma = 1000 / (
        2 * np.sqrt(2 * np.log(2))
    )  # width is the FWHM: area / peak = sigma sqrt(2 pi)
    assert curve_stats(g)["width_A"] == pytest.approx(sigma * np.sqrt(2 * np.pi), rel=0.01)
    with pytest.raises(ValueError):
        filter_curve({"shape": "triangle", "center": 1, "width": 1})


def test_zero_point_scales_with_area_and_throughput():
    t = filter_curve({"shape": "tophat", "center": 6000, "width": 1000, "peak": 0.5})
    t2 = t.copy()
    t2[:, 1] *= 0.5
    assert zp_per_sec(t, 4.0) - zp_per_sec(t, 2.0) == pytest.approx(2.5 * np.log10(4))
    assert zp_per_sec(t, 4.0) - zp_per_sec(t2, 4.0) == pytest.approx(2.5 * np.log10(2))
    assert zp_per_sec(t, 4.0, obstruction=0.5) == pytest.approx(zp_per_sec(t2, 4.0))


def test_depth_formula_gives_snr_5():
    zpe, sky, n_eff, read, dark = 30.0, 500.0, 20.0, 5.0, 2.0
    m = depth_5sigma(zpe, sky, n_eff, read, dark)
    f = 10 ** (-0.4 * (m - zpe))
    assert f / np.sqrt(f + n_eff * (sky + read**2 + dark)) == pytest.approx(5.0)


def test_diffraction_limit():
    # 1.03 lambda / D for 5000 A and 2.4 m: about 0.044 arcsec
    assert diffraction_fwhm_arcsec(5000, 2.4) == pytest.approx(0.0443, abs=5e-4)


# ----------------------------------------------------------------------------- the survey
@pytest.mark.parametrize("given", [False, True])
def test_measured_depth_matches_request(given):
    """A point source at the survey's depth has S/N = 5 in the noise model.

    (With no calibration error: ``zp_err_mag`` adds its own small error on top, as for the real
    surveys.)
    """
    cfg = _cfg(zp_err_mag=0.0)
    if given:
        for b in cfg["bands"].values():
            b["depth"] = 23.4
    s = build_custom(cfg)
    want = band_setup(cfg)
    for b in ("x", "y"):
        idx = np.flatnonzero(s.filters == b)[:50]
        m = s.obstable["maglim"].to_numpy(float)[idx]
        assert np.allclose(m, 23.4 if given else want[b]["depth_computed"], atol=1e-9)
        f = 10 ** (-0.4 * (m - 31.4))
        err = s.noise_model.compute_flux_error(f, obs_table=s.obstable, indices=idx)
        assert np.allclose(f / err, 5.0, rtol=1e-6)


def test_given_depth_and_sky_warns_and_uses_properties(caplog):
    cfg = _cfg()
    cfg["bands"]["x"].update(depth=20.0, sky_mag=21.0)
    with caplog.at_level("WARNING"):
        s = build_custom(cfg)
    assert "differ" in caplog.text
    m = s.obstable["maglim"].to_numpy(float)[s.filters == "x"]
    assert np.allclose(m, band_setup(cfg)["x"]["depth_computed"])


def test_schedule_seasons_coverage_and_groups():
    s = build_custom(_cfg())
    t = s.times
    assert ((t - 60000.0) % 365.25 < 200.0 + 0.1).all()  # inside the seasons (+ band gaps)
    assert t.min() >= 60000.0 and t.max() <= 60000.0 + 730.0 + 1
    w = s.field_weights
    assert sum(w.values()) == pytest.approx(1.0) and w["none"] == pytest.approx(0.5)
    assert len(w) == 21 and s.location_free and not s.truegrid
    # one band per visit, taken in turn
    g = s.obstable._table
    first = g[g["field_group"] == "wide_0000"].sort_values("time")["filter"].to_numpy()
    assert (first[1:] != first[:-1]).all()


def test_tiers_and_exposure_scale():
    cfg = _cfg(
        tiers={
            "wide": {"share": 0.8, "n_groups": 8, "cadence_days": 4.0},
            "deep": {"share": 0.2, "n_groups": 2, "cadence_days": 2.0, "exptime_scale": 4.0},
        }
    )
    s = build_custom(cfg)
    w = s.field_weights
    assert sum(v for k, v in w.items() if k.startswith("deep")) == pytest.approx(0.5 * 0.2)
    tab = s.obstable._table
    deep = tab["field_group"].str.startswith("deep")
    # 4x the exposure: about 0.75 mag deeper when sky-limited
    dm = tab.loc[deep, "maglim"].median() - tab.loc[~deep, "maglim"].median()
    assert 0.7 < dm < 0.9  # 2.5 log10(sqrt(4)) = 0.75 when sky-limited, more with read noise


def test_visit_table_and_unknown_bands(tmp_path):
    p = tmp_path / "visits.csv"
    pd.DataFrame(
        {"time": [60000.0, 60001.0, 60002.0], "filter": ["x", "y", "z"], "maglim": [23, 23, 23]}
    ).to_csv(p, index=False)
    s = build_custom(_cfg(table=str(p), coverage=0.4))
    assert len(s.obstable) == 2  # band z is not in the survey
    assert s.field_weights == {"table": pytest.approx(0.4), "none": pytest.approx(0.6)}


def test_made_up_surveys_do_not_trigger_unless_asked(ctx):  # noqa: F811
    mu = build_custom(_cfg())
    cfg = {"trigger": {"surveys": "any"}}
    assert [s.name for s in trigger_surveys(cfg, [*ctx.surveys, mu])] == ["TOY"]
    mu2 = build_custom(_cfg(trigger=True))
    assert "MUTEST" in [s.name for s in trigger_surveys(cfg, [*ctx.surveys, mu2])]
    assert [s.name for s in trigger_surveys({"trigger": {"surveys": ["MUTEST"]}}, [mu])] == [
        "MUTEST"
    ]


# ----------------------------------------------------------------------------- simulation
def test_simulated_with_a_made_up_survey(ctx):  # noqa: F811
    mu = build_custom(_cfg(coverage=1.0))
    ctx.surveys = [*ctx.surveys, mu]
    out = simulate_batch(ctx, 15, seed=4, id_offset=0)["records"]
    phot = pd.concat([r["phot"] for r in out])
    grid = pd.concat([r["grid"] for r in out if r["grid"] is not None])
    assert (phot["SURVEY"] == "MUTEST").sum() > 0
    assert "MUTEST" not in set(grid["SURVEY"])  # no TRUEGRID for made-up bands by default


def test_add_made_up_survey_keeps_data(ctx, tmp_path):  # noqa: F811
    recs = simulate_batch(ctx, 12, seed=21, id_offset=500)["records"]
    mdir = tmp_path / "V_TOY"
    write_chunk(recs, mdir, "V_TOY-0001", "both", PROV)
    before = read_chunk(mdir, "V_TOY-0001")
    mu = build_custom(_cfg(coverage=1.0))
    augment_chunk(_aug_ctx(ctx, mu), mdir, "V_TOY-0001")
    after = read_chunk(mdir, "V_TOY-0001")
    p1 = after["phot"]
    old = p1[p1["SURVEY"] != "MUTEST"].reset_index(drop=True)[before["phot"].columns]
    pd.testing.assert_frame_equal(before["phot"].reset_index(drop=True), old)
    assert after["head"]["NOBS_MUTEST"].sum() > 0
    assert set(after["grid"]["SURVEY"]) == {"TOY"}


# ----------------------------------------------------------------------------- make-surveys
def _skew(tab):
    w, t = tab[:, 0], tab[:, 1]
    a = np.trapezoid(t, w)
    m = np.trapezoid(w * t, w) / a
    sd = np.sqrt(np.trapezoid(t * (w - m) ** 2, w) / a)
    return np.trapezoid(t * (w - m) ** 3, w) / a / sd**3


def test_tilted_curve_is_lopsided():
    base = {"shape": "tilted", "center": 6000, "width": 1200, "edge": 60, "peak": 0.5}
    flat = filter_curve({**base, "tilt": 0.0})
    up = filter_curve({**base, "tilt": 0.8})
    down = filter_curve({**base, "tilt": -0.8})
    assert flat[:, 1].max() == pytest.approx(0.5) and up[:, 1].max() == pytest.approx(0.5)
    assert abs(_skew(flat)) < 1e-3
    assert _skew(up) < -0.1 < 0.1 < _skew(down)  # more light on the red side: tail to the blue
    assert curve_stats(up)["mean_A"] > 6000 > curve_stats(down)["mean_A"]
    soft_red = filter_curve({**base, "tilt": 0.0, "edge_hi": 400})
    assert _skew(soft_red) > 0.05 and soft_red[-1, 0] > flat[-1, 0] + 100


def test_real_band_is_moved_and_stretched():
    from elynx.madeup import _real_band

    recipe = {"real_filters": [{"lsst": "g"}, {"lsst": "r"}, {"lsst": "i"}], "real_pick": 1}
    spec = _real_band(recipe, 6500.0, 1500.0, np.random.default_rng(0))
    assert spec["shape"] == "real" and spec["lsst"] == "r" and spec["normalize"]
    st = curve_stats(filter_curve({**spec, "peak": 0.4}))
    assert st["mean_A"] == pytest.approx(6500.0, abs=2)
    assert st["width_A"] == pytest.approx(1500.0, rel=0.05)
    assert filter_curve({**spec, "peak": 0.4})[:, 1].max() == pytest.approx(0.4)
    with pytest.raises(ValueError, match="real_filters"):
        _real_band({}, 6500.0, 1500.0, np.random.default_rng(0))


def test_set_a_is_still_drawn_the_same():
    """New recipe options must not change the surveys an old recipe draws."""
    from elynx import CONFIG_DIR

    folder = CONFIG_DIR / "surveys" / "madeup" / "A"
    recipe = yaml.safe_load((folder / "recipe.yaml").read_text())
    recipe["_name"] = "default"
    for k in (1, 23, 40):
        want = yaml.safe_load((folder / f"MUA{k:03d}.yaml").read_text())
        got = _draw(recipe, k, int(want["recipe_seed"]), int(want.pop("recipe_attempt")))
        assert got == want


def test_set_b_recipe_has_lopsided_and_infrared_bands():
    from elynx.madeup import load_recipe

    recipe = load_recipe("set_b")
    recipe["real_filters"] = [{"lsst": b} for b in "ugrizy"]  # no downloads in tests
    shapes, means, skews = set(), [], []
    for k in range(1, 13):
        cfg = _draw(recipe, k, 2, 0)
        for b in cfg["bands"].values():
            shapes.add(b["shape"])
            tab = filter_curve(b)
            means.append(curve_stats(tab)["mean_A"])
            skews.append(_skew(tab))
    assert {"tilted", "real"} <= shapes
    assert max(np.abs(skews)) > 0.2
    assert max(means) > 30000  # space bands beyond set A's 1.9 micron


def test_make_surveys_is_seeded(tmp_path):
    a = make_surveys("default", 3, 7, tmp_path / "a", log=lambda *_: None)
    b = make_surveys("default", 5, 7, tmp_path / "b", log=lambda *_: None)
    for fa, fb in zip(a, b[:3], strict=True):  # survey k does not depend on how many are made
        ya, yb = yaml.safe_load(fa.read_text()), yaml.safe_load(fb.read_text())
        assert ya == yb
    c = make_surveys("default", 3, 8, tmp_path / "c", log=lambda *_: None)
    assert yaml.safe_load(c[0].read_text()) != yaml.safe_load(a[0].read_text())
    with pytest.raises(FileExistsError):
        make_surveys("default", 1, 7, tmp_path / "a", log=lambda *_: None)
    assert (tmp_path / "a" / "recipe.yaml").exists()


def test_drawn_surveys_are_possible_and_build(tmp_path):
    files = make_surveys("default", 6, 3, tmp_path, log=lambda *_: None)
    for f in files:
        cfg = yaml.safe_load(f.read_text())
        assert cfg["made_up"] and cfg["label"].startswith("MUA")
        assert check_survey(cfg) == []
        s = build_custom(cfg)
        assert s.location_free and len(s.obstable) > 0
        assert expected_rows(s, 600, n_draws=200) >= 0
        if cfg["site"] == "ground":
            fw = [b["seeing"] for b in cfg["bands"].values()]
            assert (
                max(fw) / min(fw) < 1.4
            )  # one seeing per survey, slowly changing with wavelength


@pytest.mark.parametrize(
    "change, reason",
    [
        ({"aperture_m": 0.01}, "sharper than diffraction"),
        ({"bands": {"x": {"shape": "tophat", "center": 2800, "width": 400}}}, "atmosphere"),
        (
            {"bands": {"x": {"shape": "tophat", "center": 5000, "width": 900, "depth": 35}}},
            "photon",
        ),
        ({"tiers": {"w": {"cadence_days": 0.001, "bands_per_visit": "all"}}}, "between visits"),
    ],
)
def test_impossible_surveys_are_rejected(change, reason):
    cfg = _cfg(**change)
    why = check_survey(cfg)
    assert any(reason in w for w in why), why


def test_recipe_redraws_impossible_surveys(tmp_path):
    from elynx.madeup import load_recipe

    r = load_recipe("default")
    r["wavelength_A"] = {
        "ground": [2500, 10500],
        "space": [2000, 22000],
    }  # some bands below 3200 A
    r["site"] = {"ground": 1.0}
    make_surveys(r, 4, 1, tmp_path, log=lambda *_: None)
    assert (tmp_path / "rejected.txt").read_text().count("atmosphere") > 0
    cfg = _draw(r, 1, 1, 0)
    assert cfg["label"] == "MUA001"


# ----------------------------------------------------------------------------- cards
def test_card_of_a_made_up_survey(tmp_path):
    from elynx.cards import build_card, write_card

    s = build_custom(_cfg())
    card, curves = build_card("MUTEST", survey=s, n_sample=500)
    assert card["made_up"] is True and card["site"] == "ground" and card["aperture_m"] == 4.0
    assert set(card["bands"]) == {"x", "y"}
    assert card["made_up_info"]["depth"]["x"] == "computed from the telescope"
    d = card["bands"]["x"]["depth_5sigma_mag"]["p50"]
    assert d == pytest.approx(band_setup(_cfg())["x"]["depth_computed"], abs=0.05)
    write_card(card, curves, tmp_path)
    sc = pytest.importorskip("elynx_data.surveycard")
    c = sc.SurveyCard.load(tmp_path / "MUTEST.yaml")
    assert c.validate(strict=True) == []


# ----------------------------------------------------------------------------- real data (slow)
@pytest.mark.slow
def test_copy_of_decam_is_exact(tmp_path):
    from elynx.surveys import build_survey
    from elynx.surveys.decam import DECAM_SVO, DEFAULTS

    d = build_survey("decam")
    t = d.obstable._table[
        ["time", "ra", "dec", "filter", "maglim", "seeing", "exptime", "field_group"]
    ]
    t.to_parquet(tmp_path / "v.parquet")
    bands = sorted(set(t["filter"]))
    cfg = {
        "label": "DECAMCOPY",
        "table": str(tmp_path / "v.parquet"),
        "read_noise": 7.0,
        "zp_err_mag": 0.005,
        "pixel_scale": 0.263,
        "radius": 1.1,
        "bands": {
            b: {
                "shape": "real",
                "svo": DECAM_SVO[b],
                "zp_per_sec": DEFAULTS["zp_per_sec"][b],
                "saturation": DEFAULTS["saturation"][b],
            }
            for b in bands
        },
    }
    c = build_custom(cfg)
    a = d.obstable._table.sort_values(["time", "filter"]).reset_index(drop=True)
    b = c.obstable._table.sort_values(["time", "filter"]).reset_index(drop=True)
    for col in ["zp", "psf_footprint", "sky_bg_e", "maglim"]:
        assert np.array_equal(a[col].to_numpy(float), b[col].to_numpy(float)), col
    for band in bands:
        assert np.array_equal(d.passbands[band].waves, c.passbands[band].waves)
        assert np.allclose(
            d.passbands[band].normalized_system_response,
            c.passbands[band].normalized_system_response,
            rtol=1e-12,
        )


@pytest.mark.slow
def test_copy_of_ztf_is_exact(tmp_path):
    from elynx.surveys import build_survey
    from elynx.surveys.ztf import ZTF_ZP_PER_SEC

    d = build_survey("ztf")
    d.obstable._table[["time", "ra", "dec", "filter", "maglim", "seeing", "exptime"]].to_parquet(
        tmp_path / "v.parquet"
    )
    cfg = {
        "label": "ZTFCOPY",
        "table": str(tmp_path / "v.parquet"),
        "read_noise": 8.0,
        "zp_err_mag": 0.01,
        "pixel_scale": 1.01,
        "radius": 3.868,
        "min_visits": 10,
        "bands": {
            b: {
                "shape": "real",
                "sncosmo": f"ztf{b}",
                "zp_per_sec": ZTF_ZP_PER_SEC[b],
                "saturation": 12.5,
                "delta_wave": 5.0,  # what Passband.from_sncosmo uses
                "trim_quantile": None,
            }
            for b in "gri"
        },
    }
    c = build_custom(cfg)
    assert not c.location_free
    a, b = d.obstable._table, c.obstable._table
    oa, ob = np.lexsort((a["filter"], a["time"])), np.lexsort((b["filter"], b["time"]))
    for col in ["zp", "psf_footprint", "sky_bg_e", "maglim", "ra", "dec"]:
        assert np.array_equal(a[col].to_numpy(float)[oa], b[col].to_numpy(float)[ob]), col
    rng = np.random.default_rng(3)
    ra, dec = rng.uniform(0, 360, 500), rng.uniform(-30, 80, 500)
    assert np.array_equal(d.coverage_counts(ra, dec), c.coverage_counts(ra, dec))
    for band in "gri":
        assert np.allclose(
            d.passbands[band].normalized_system_response,
            c.passbands[band].normalized_system_response,
            rtol=1e-12,
        )


@pytest.mark.slow
def test_computed_depths_match_lsst():
    """LSST's telescope values give its published single-visit depths (Ivezic et al. 2019)."""
    cfg = {
        "label": "LSSTLIKE",
        "aperture_m": 6.42,
        "read_noise": 12.7,
        "pixel_scale": 0.2,
        "bands": {b: {"shape": "real", "lsst": b} for b in "ugrizy"},
        "seeing": {"u": 0.92, "g": 0.87, "r": 0.83, "i": 0.80, "z": 0.78, "y": 0.76},
        "exptime": {"u": 38, "g": 30, "r": 30, "i": 30, "z": 30, "y": 30},
    }
    published = {"u": 23.7, "g": 24.97, "r": 24.52, "i": 24.13, "z": 23.56, "y": 22.55}
    for b, v in band_setup(cfg).items():
        assert v["depth_computed"] == pytest.approx(published[b], abs=0.1), b
