"""ATLAS (made-up schedule) and SkyMapper (real DR4 exposures), issue #36."""

import math

import numpy as np
import pandas as pd
import pytest

from elynx import DATA_DIR
from elynx.surveys.atlas import make_atlas_table, stack_nightly
from elynx.surveys.skymapper import GAIN_ADU_PER_E, READ_NOISE, exposure_depth, skymapper_table

SHORT = {"units": {"HKO": (58000.0, 58060.0), "MLO": (58000.0, 58060.0)}}


@pytest.fixture(scope="module")
def atlas():
    return make_atlas_table(SHORT, np.random.default_rng(1))


def test_atlas_schedule_matches_published_numbers(atlas):
    t = atlas
    assert set(t["filter"]) <= {"c", "o"} and (t["exptime"] == 30.0).all()
    assert t["dec"].min() >= -50.0
    # Mauna Loa stays in o; Haleakala uses both
    assert set(t.loc[t.unit == "MLO", "filter"]) == {"o"}
    assert set(t.loc[t.unit == "HKO", "filter"]) == {"c", "o"}
    # four exposures per field per night, 15 minutes apart
    per = t.groupby(["unit", "night", "ra", "dec"]).time
    assert (per.size() == 4).all()
    assert np.allclose(per.apply(lambda x: np.diff(np.sort(x.to_numpy()))).explode(), 15 / 1440)
    # roughly 750 exposures per unit-night (published: about 900)
    n = t.groupby(["unit", "night"]).size()
    assert 500 < n.median() < 1100
    # a field is due every second night
    hko = t[t.unit == "HKO"]
    gaps = hko.groupby(["ra", "dec"]).night.apply(lambda x: np.diff(np.unique(x)))
    assert np.median(np.concatenate(gaps.to_numpy())) == 2.0
    # depths: medians from Smith et al. 2020, never deeper than the best nights
    med = t.groupby("filter").maglim.median()
    assert abs(med["c"] - 19.5) < 0.1 and abs(med["o"] - 19.0) < 0.1
    assert t["maglim"].max() < 19.8 + 0.3


def test_atlas_same_seed_same_schedule():
    a = make_atlas_table(SHORT, np.random.default_rng(5))
    b = make_atlas_table(SHORT, np.random.default_rng(5))
    pd.testing.assert_frame_equal(a, b)


def test_atlas_nightly_stack(atlas):
    st = stack_nightly(atlas)
    assert len(st) * 4 == len(atlas)  # four exposures per field per night
    assert (st["exptime"] == 120.0).all()
    assert st["time"].is_monotonic_increasing
    # inverse-variance depth: four equal exposures are 2.5 log10(2) = 0.753 mag deeper
    one = atlas.groupby(["unit", "night", "ra", "dec", "filter"]).maglim.mean()
    both = st.set_index(["unit", "night", "ra", "dec", "filter"]).maglim
    gain = (both - one.reindex(both.index)).to_numpy()
    assert np.allclose(np.median(gain), 2.5 * np.log10(2), atol=0.005)
    # times stay inside each night's 45-minute block
    assert (st["time"] - st["night"]).between(-0.5, 1.5).all()


def test_skymapper_depth_formula():
    # S/N = 5 at the depth: S = 5 sqrt(S + n_eff (sky + RN^2)), in electrons
    zp, bg, fwhm = 28.6, 300.0, 2.5
    m, zp_e = exposure_depth(np.array([zp]), np.array([bg]), np.array([fwhm]))
    assert math.isclose(zp_e[0], zp - 2.5 * math.log10(GAIN_ADU_PER_E))
    s = 10 ** (-0.4 * (m[0] - zp_e[0]))
    n_eff = 2.266 * (fwhm / 0.497) ** 2
    noise = math.sqrt(s + n_eff * (bg / GAIN_ADU_PER_E + READ_NOISE**2))
    assert math.isclose(s / noise, 5.0, rel_tol=1e-3)
    # deeper with a darker sky or sharper images
    darker, _ = exposure_depth(np.array([zp]), np.array([bg / 4]), np.array([fwhm]))
    sharper, _ = exposure_depth(np.array([zp]), np.array([bg]), np.array([fwhm / 2]))
    assert darker[0] > m[0] and sharper[0] > m[0]


def test_skymapper_table_keeps_good_rows():
    raw = pd.DataFrame(
        {
            "date": [58000.1, 58000.2, 58000.3, 58000.4],
            "ra": [10.0, 20.0, 30.0, 40.0],
            "decl": [-30.0, -40.0, -50.0, -60.0],
            "exp_time": [100.0, 5.0, 100.0, 100.0],
            "filter": ["g", "r", "x", "i"],
            "image_type": ["ms", "fs", "ms", "ms"],
            "fwhm_mean": [2.5, 2.8, 2.5, np.nan],
            "background": [300.0, 20.0, 300.0, 300.0],
            "zpapprox": [28.7, 25.4, 28.7, 27.9],
        }
    )
    t = skymapper_table(raw)
    assert list(t["filter"]) == ["g", "r"]  # unknown filter and missing seeing dropped
    assert list(t["survey_part"]) == ["main", "shallow"]
    assert math.isclose(t["time"].iloc[0], 58000.1 + 50 / 86400)  # mid-exposure


VISITS = DATA_DIR / "skymapper" / "skymapper_dr4_visits.parquet"


@pytest.mark.skipif(not VISITS.exists(), reason="SkyMapper DR4 exposures not downloaded")
def test_skymapper_real_depths_match_dr4():
    """Depths worked out from the measured values, against Onken et al. 2024."""
    t = skymapper_table(pd.read_parquet(VISITS))
    med = t.groupby(["survey_part", "filter"]).maglim.median()
    # section 6.3.1: single detections are 50% complete at r ~ 20.9 with ~0.1 mag errors
    # (S/N ~ 10), i.e. ~21.65 at 5 sigma when the sky dominates the noise
    assert abs(med["main", "r"] - 21.65) < 0.4
    # sections 2.3 and 3.1: the Shallow Survey reaches ~18 mag in all six filters
    for b in "uvgriz":
        assert 17.5 < med["shallow", b] < 19.5, (b, med["shallow", b])
    # Table 1 (typical 100 s exposure, peak of the source counts) is shallower than 5 sigma
    table1 = {"u": 18.1, "v": 18.3, "g": 19.5, "r": 19.2, "i": 18.4, "z": 17.8}
    for b, lim in table1.items():
        assert lim < med["main", b] < lim + 3.0, (b, med["main", b])
    # g deepest, u and z shallowest (Table 6)
    assert med["main", "g"] > max(med["main", "u"], med["main", "z"])


@pytest.mark.skipif(not VISITS.exists(), reason="SkyMapper DR4 exposures not downloaded")
def test_skymapper_noise_matches_each_exposure():
    """With each exposure's own zero point, a source at the depth has S/N = 5 exactly."""
    from elynx.surveys import build_survey

    o = build_survey("skymapper").obstable
    sky = o["sky_bg_e"].to_numpy()
    assert (sky > 1e-3).all()  # never cut off
    e = 10 ** (-0.4 * (o["maglim"].to_numpy() - 31.4)) / o["zp"].to_numpy()  # electrons
    snr = e / np.sqrt(e + o["psf_footprint"].to_numpy() * (sky + READ_NOISE**2))
    assert np.allclose(snr, 5.0, rtol=1e-6)
