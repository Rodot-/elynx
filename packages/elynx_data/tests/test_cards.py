"""Survey cards: the built-in cards, checks on hand-written cards, unit conversion, and cards in an
export."""

import numpy as np
import pytest
import yaml

from elynx_data import Catalog, ExportReader, Prepare, Split, export
from elynx_data import surveycard as sc
from elynx_data.surveycard import SurveyCard, builtin_cards


def test_builtin_cards_are_valid():
    assert builtin_cards() == [
        "ATLAS",
        "BLACKGEM",
        "DECAM",
        "EUCLID",
        "JWST",
        "LSST",
        "PS1",
        "ROMAN",
        "SKYMAPPER",
        "SWIFT",
        "ZTF",
    ]
    for s in builtin_cards():
        c = SurveyCard.load(s)
        assert c.validate() == []
        assert c.survey == s and c.info["site"] in ("ground", "space") and c.info["aperture_m"] > 0
        for b in c.bands:
            assert 0 < c.curve_summary(b)["peak"] <= 1.0
            assert c.band_value(b, "pixel_scale_arcsec") > 0
            assert 15 < c.band_value(b, "depth_5sigma_mag") < 30
    pivots = {b: SurveyCard.load("LSST").curve_summary(b)["pivot_A"] for b in "ugrizy"}
    assert list(pivots.values()) == sorted(pivots.values())  # bands in wavelength order
    assert 6000 < pivots["r"] < 6400


def _write_card(tmp_path, bands, curves_csv="band,wavelength_A,throughput\n"):
    info = {
        "card_format": 1,
        "survey": "MYSURVEY",
        "site": "ground",
        "aperture_m": 2.0,
        "curves": {"file": "MYSURVEY.curves.csv"},
        "bands": bands,
    }
    (tmp_path / "MYSURVEY.yaml").write_text(yaml.safe_dump(info))
    (tmp_path / "MYSURVEY.curves.csv").write_text(curves_csv)
    return tmp_path / "MYSURVEY.yaml"


def test_new_survey_card_with_made_up_curve(tmp_path):
    """A survey whose real curve is unknown: a Gaussian from centre and width, flagged as
    approximate."""
    path = _write_card(
        tmp_path,
        {
            "x": {
                "approx_curve": {"shape": "gaussian", "center_A": 5000, "width_A": 1000},
                "depth_5sigma_mag": 23.0,
                "pixel_scale_arcsec": 0.5,
            }
        },
    )
    c = SurveyCard.load(path)
    assert c.validate() == [] and c.approximate == {"x"}
    s = c.curve_summary("x")
    assert abs(s["pivot_A"] - 5000) < 50 and abs(s["width_A"] - 1000 / 2.3548) < 10
    v, m, names = c.band_features("x", ["depth", "psf", "aperture"])
    assert names == ["depth_5sigma_mag", "log10_psf_fwhm_arcsec", "log10_aperture_m"]
    # missing PSF: 0 with mask False
    assert m.tolist() == [True, False, True] and v[0] == 23.0 and v[1] == 0.0


def test_bad_cards_are_caught(tmp_path):
    csv = (
        "band,wavelength_A,throughput\n"
        "a,5000,0.5\na,4000,0.6\na,6000,0.4\n"
        "b,4000,0.1\nb,5000,3.0\nb,6000,0.1\n"
    )
    path = _write_card(
        tmp_path,
        {"a": {}, "b": {"depth_5sigma_mag": {"p10": 24, "p50": 23, "p90": 25}}, "c": {}},
        csv,
    )
    c = SurveyCard.load(path)
    problems = " ".join(c.validate(strict=False))
    assert "band a: curve wavelengths must increase" in problems
    assert "band b: throughput must be between 0 and 1" in problems
    assert "band b: depth_5sigma_mag percentiles are not in order" in problems
    assert "band c: no response curve" in problems
    with pytest.raises(ValueError, match="MYSURVEY"):
        c.validate()


def test_curve_grid_keeps_narrow_bands():
    """A band narrower than one grid cell still shows up (the curve is averaged over each cell)."""
    c = SurveyCard(
        {"survey": "X", "bands": {"n": {}}}, {"n": sc.approximate_curve("tophat", 6563.0, 30.0)}
    )
    g = c.curve_on_grid("n", (1000.0, 300000.0, 64))
    assert g.max() == 1.0 and (g > 0).sum() <= 2


def test_unit_conversion():
    assert sc.njy_per_electron(31.4) == pytest.approx(1.0)
    assert sc.njy_per_electron(28.9) == pytest.approx(10.0)
    assert sc.psf_fwhm_arcsec(1.0, 0.2) == pytest.approx(0.2 * 2.35482, rel=1e-5)
    # 10 e- per 0.5" pixel at 1 nJy per e-: in 1 square arcsec (4 pixels) the noise adds to sqrt(4)
    # * 10 = 20 nJy
    assert sc.sky_noise_njy(10.0, 31.4, 0.5) == pytest.approx(20.0)


def test_export_with_cards(datasets, tmp_path):
    cat = Catalog.open(list(datasets))
    split = Split.make(cat, "random", seed=0)
    prep = Prepare(
        points=[
            "flux",
            "band",
            "exptime",
            "psf_fwhm",
            "sky_noise",
            "njy_per_e",
            "psf_sig",
            "zeropt",
        ],
        band_features=["curve", "depth", "space"],
        curve_grid=(1000, 300000, 32),
    )
    man = export(cat, split, prep, tmp_path / "ex", log=lambda *a: None)
    assert [(b["survey"], b["band"]) for b in man["bands"]] == [
        ("LSST", "g"),
        ("LSST", "r"),
        ("ZTF", "r"),
    ]
    assert (
        set(man["cards"]) == {"LSST", "ZTF"} and man["band_features"]["bands_without_card"] == []
    )
    r = ExportReader(tmp_path / "ex", "train")
    vals, mask, names = r.band_features()
    assert vals.shape == (3, 32 + 2) and mask.all() and names[-2:] == ["depth_5sigma_mag", "space"]
    lsst = SurveyCard.load("LSST")
    assert vals[1, -2] == pytest.approx(lsst.band_value("r", "depth_5sigma_mag"))
    seen = set()
    for i in range(len(r)):
        o = r[i]
        p, ds = o["points"], o["meta"]["dataset"]
        pix = np.array(
            [
                lsst.band_value("g", "pixel_scale_arcsec"),
                lsst.band_value("r", "pixel_scale_arcsec"),
                SurveyCard.load("ZTF").band_value("r", "pixel_scale_arcsec"),
            ]
        )[p["band"]]
        assert np.allclose(p["psf_fwhm"], p["psf_sig"] * 2.35482 * pix, rtol=1e-4)
        assert np.allclose(p["njy_per_e"], 10 ** (-0.4 * (p["zeropt"] - 31.4)), rtol=1e-4)
        if ds == "NEW_DS":  # measured exposure times
            assert p["exptime_mask"].all() and (p["exptime"] == 30.0).all()
        else:  # made before EXPTIME existed: the card's typical value, marked as not measured
            assert not p["exptime_mask"].any()
            card_exp = {
                0: lsst.band_value("g", "exposure_s"),
                1: lsst.band_value("r", "exposure_s"),
                2: SurveyCard.load("ZTF").band_value("r", "exposure_s"),
            }
            assert np.allclose(p["exptime"], [card_exp[int(b)] for b in p["band"]])
        seen.add(ds)
    assert seen == {"OLD_DS", "NEW_DS"}


def test_own_card_replaces_builtin_and_missing_cards_are_masked(datasets, tmp_path, monkeypatch):
    """A user's card is used in place of the built-in one; a survey without any card gets masked
    features."""
    ztf = SurveyCard.load("ZTF")
    info = dict(ztf.info, curves={"file": "ZTF.curves.csv"})
    info["bands"] = {"r": dict(ztf.info["bands"]["r"], depth_5sigma_mag=21.5)}
    (tmp_path / "ZTF.yaml").write_text(yaml.safe_dump(info))
    rows = "\n".join(f"r,{w},{t}" for w, t in ztf.curves["r"])
    (tmp_path / "ZTF.curves.csv").write_text("band,wavelength_A,throughput\n" + rows + "\n")
    cat = Catalog.open(list(datasets))
    split = Split.make(cat, "random", seed=0)
    prep = Prepare(
        points=["flux", "band"], band_features=["depth"], cards={"ztf": str(tmp_path / "ZTF.yaml")}
    )
    man = export(cat, split, prep, tmp_path / "ex", log=lambda *a: None)
    assert man["cards"]["ZTF"]["source"] == str(tmp_path / "ZTF.yaml")
    vals, mask, _ = ExportReader(tmp_path / "ex", "train").band_features()
    assert vals[2, 0] == pytest.approx(21.5)

    prep = Prepare(points=["flux", "band", "psf_fwhm"], band_features=["depth"], surveys=["ZTF"])
    import sys

    # no cards at all
    monkeypatch.setattr(
        sys.modules["elynx_data.export"], "load_cards", lambda surveys, extra=None: {}
    )
    man = export(cat, split, prep, tmp_path / "ex2", log=lambda *a: None)
    assert man["band_features"]["bands_without_card"] == ["ZTF:r"]
    r = ExportReader(tmp_path / "ex2", "train")
    vals, mask, _ = r.band_features()
    assert not mask.any()
    o = r[0]
    assert not o["points"]["psf_fwhm_mask"].any()  # no pixel scale without a card


def test_unknown_band_feature_is_refused():
    with pytest.raises(ValueError, match="unknown band features"):
        Prepare(band_features=["colour"])


def test_robust_skew_ignores_a_faint_tail():
    from elynx_data.surveycard import SurveyCard

    w = np.arange(4000.0, 12000.0, 5.0)
    box = ((w > 5000) & (w < 6000)).astype(float)
    leak = box + 1e-3 * ((w > 9000) & (w < 11000))  # a faint red leak, like LSST u's
    ramp = box * np.clip((w - 5000) / 1000, 0, 1)  # rising across the band
    curves = {
        b: np.column_stack([w, t]) for b, t in (("box", box), ("leak", leak), ("ramp", ramp))
    }
    card = SurveyCard({"survey": "T", "bands": {b: {} for b in curves}}, curves)
    s = {b: card.curve_summary(b) for b in curves}
    assert abs(s["box"]["skew_robust"]) < 1e-3 and abs(s["box"]["skew"]) < 1e-3
    assert s["leak"]["skew"] > 1.0  # the third moment is dominated by the tail
    assert abs(s["leak"]["skew_robust"]) < 0.01
    assert -1 < s["ramp"]["skew_robust"] < -0.1  # more light on the red side: tail to the blue
    v, m, names = card.band_features("leak", ["curve_summary", "skew_robust"])
    assert names == ["log10_pivot_A", "width_over_pivot", "skew", "skew_robust"] and m.all()
    assert v[3] == pytest.approx(s["leak"]["skew_robust"])
