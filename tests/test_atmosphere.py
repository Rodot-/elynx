"""Atmospheric absorption for made-up ground surveys (issue #55)."""

import copy

import numpy as np
import pytest
import yaml
from test_madeup import BASE

from elynx.atmosphere import (
    ATMOS_DIR,
    apply,
    curve_includes_atmosphere,
    survey_atmosphere,
    transmission,
)
from elynx.madeup import _draw
from elynx.surveys.custom import band_setup, filter_curve

needs_data = pytest.mark.skipif(
    not (ATMOS_DIR / "rubin_atmos_10.dat").exists(),
    reason="atmosphere curves not downloaded (scripts/fetch_atmosphere.py)",
)


@needs_data
def test_transmission_has_the_known_features():
    w = np.array([3500.0, 6200.0, 7600.0, 8200.0, 13800.0, 16000.0, 19000.0, 22000.0, 60000.0])
    t = transmission(w, 1.0, 2.3)
    assert 0.5 < t[0] < 0.75  # ultraviolet: Rayleigh scattering and ozone
    assert t[1] > 0.9  # clear optical
    assert t[2] < 0.6 < t[3]  # oxygen A band at 7600 A
    assert t[4] < 0.5 and t[6] < 0.05  # water between J and H, and between H and K
    assert t[5] > 0.9 and t[7] > 0.85  # inside H and K
    assert t[8] == 0.0  # beyond the Gemini curves


@needs_data
def test_more_air_and_water_absorb_more():
    w = np.linspace(3500.0, 24000.0, 500)
    low, high_x, high_w = (
        transmission(w, 1.0, 2.3),
        transmission(w, 2.0, 2.3),
        transmission(w, 1.0, 10.0),
    )
    assert np.all(high_x <= low + 1e-9)
    assert np.all(high_w <= low + 1e-9)
    near_ir = w > 11000
    assert np.mean(high_w[near_ir]) < np.mean(low[near_ir]) - 0.01
    assert np.allclose(high_w[w < 9000], low[w < 9000])  # water only changes the near infrared
    # airmass scaling in the optical: T(2) = T(1) ** 2
    opt = (w > 4000) & (w < 9000)
    assert np.allclose(high_x[opt], low[opt] ** 2, atol=1e-6)


def test_which_curves_already_include_the_atmosphere():
    assert not curve_includes_atmosphere({"shape": "tophat"})
    assert curve_includes_atmosphere({"shape": "real", "lsst": "r"})
    assert curve_includes_atmosphere({"shape": "real", "svo": "SLOAN/SDSS.r"})
    assert curve_includes_atmosphere({"shape": "real", "svo": "2MASS/2MASS.J"})
    assert not curve_includes_atmosphere({"shape": "real", "svo": "Generic/Bessell.V"})
    assert not curve_includes_atmosphere({"shape": "real", "svo": "WISE/WISE.W1"})
    assert curve_includes_atmosphere({"shape": "tophat", "includes_atmosphere": True})
    assert not curve_includes_atmosphere(
        {"shape": "real", "lsst": "r", "includes_atmosphere": False}
    )


def test_old_and_space_surveys_have_no_atmosphere():
    assert survey_atmosphere(BASE) is None
    assert survey_atmosphere({**BASE, "atmosphere": "none"}) is None
    assert survey_atmosphere({**BASE, "site": "space", "atmosphere": {"airmass": 1.2}}) is None
    assert survey_atmosphere({**BASE, "atmosphere": {"airmass": 1.3, "pwv_mm": 5}}) == {
        "airmass": 1.3,
        "pwv_mm": 5.0,
    }
    tab = filter_curve(BASE["bands"]["x"])
    assert apply(tab, None) is tab


@needs_data
def test_atmosphere_makes_a_ground_survey_shallower():
    plain = band_setup(BASE)
    cfg = copy.deepcopy(BASE)
    cfg["atmosphere"] = {"airmass": 1.2, "pwv_mm": 4.3}
    atm = band_setup(cfg)
    for b in BASE["bands"]:
        assert plain[b]["atmosphere"] == "none" and atm[b]["atmosphere"] == "added"
        loss = plain[b]["depth_computed"] - atm[b]["depth_computed"]
        assert 0.02 < loss < 0.5
        assert atm[b]["zp_per_sec"] < plain[b]["zp_per_sec"]
    # a band whose curve already includes the atmosphere is unchanged
    cfg["bands"]["x"]["includes_atmosphere"] = True
    again = band_setup(cfg)
    assert again["x"]["atmosphere"] == "in the curve"
    assert again["x"]["zp_per_sec"] == pytest.approx(plain["x"]["zp_per_sec"])


@needs_data
def test_recipe_atmosphere_changes_nothing_else():
    from elynx import CONFIG_DIR

    recipe = yaml.safe_load((CONFIG_DIR / "madeup" / "default.yaml").read_text())
    on = dict(recipe, atmosphere="default")
    n_ground = 0
    for k in range(1, 9):
        a, b = _draw(recipe, k, 5, 0), _draw(on, k, 5, 0)
        assert "atmosphere" not in a
        if a["site"] == "space":
            assert a == b
            continue
        n_ground += 1
        assert 1.0 <= b["atmosphere"]["airmass"] <= 1.6
        assert 2.3 <= b["atmosphere"]["pwv_mm"] <= 10.0
        # same telescope, bands and schedule; only depth-related values move
        for key in ("aperture_m", "pixel_scale", "tiers", "cadence_seed", "coverage"):
            assert a[key] == b[key]
        for band, spec in a["bands"].items():
            other = b["bands"][band]
            assert {k: v for k, v in spec.items() if k not in ("saturation", "depth")} == {
                k: v for k, v in other.items() if k not in ("saturation", "depth")
            }
            assert other["saturation"] <= spec["saturation"]
    assert n_ground > 0


@needs_data
def test_card_of_a_survey_with_an_atmosphere():
    from elynx.cards import build_card
    from elynx.surveys.custom import build_custom

    cfg = copy.deepcopy(BASE)
    cfg["atmosphere"] = {"airmass": 1.25, "pwv_mm": 3.0}
    card, _ = build_card("madeup-test", n_sample=200, survey=build_custom(cfg))
    assert card["curves"]["includes_atmosphere"] is True
    assert any("airmass 1.25" in n for n in card["notes"])
    plain, _ = build_card("madeup-test", n_sample=200, survey=build_custom(BASE))
    assert plain["curves"]["includes_atmosphere"] is False
    assert any("none added" in n for n in plain["notes"])


def test_real_cards_say_whether_curves_include_the_atmosphere():
    from elynx_data.surveycard import SurveyCard

    want = {"LSST": True, "PS1": True, "DECAM": True, "ZTF": False, "ROMAN": None, "SWIFT": None}
    for label, inc in want.items():
        card = SurveyCard.load(label)
        assert card.includes_atmosphere is inc
        assert card.notes and card.notes[0].startswith("Atmosphere:")


def test_new_recipes_give_ground_surveys_an_atmosphere():
    from elynx import CONFIG_DIR

    recipe = yaml.safe_load((CONFIG_DIR / "madeup" / "default.yaml").read_text())
    assert recipe["atmosphere"] == "none"  # set A's recipe keeps drawing set A
    new = {k: v for k, v in recipe.items() if k != "atmosphere"}
    sites = {_draw(new, k, 9, 0)["site"]: _draw(new, k, 9, 0) for k in range(1, 9)}
    assert "atmosphere" in sites["ground"]
    assert "atmosphere" not in sites.get("space", {})


def test_saved_recipe_copies_keep_sets_a_and_b_without_atmosphere():
    from elynx import CONFIG_DIR

    for s in ("A", "B"):
        r = yaml.safe_load((CONFIG_DIR / "surveys" / "madeup" / s / "recipe.yaml").read_text())
        assert r["atmosphere"] == "none"
