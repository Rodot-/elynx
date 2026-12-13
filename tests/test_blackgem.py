"""BlackGEM (made-up schedule, measured filter curves), issue #36 step 2."""

import numpy as np
import pandas as pd
import pytest

from elynx import DATA_DIR
from elynx.surveys.blackgem import BLACKGEM_ZP_PER_SEC, make_blackgem_table

SHORT = {"start": 60200.0, "end": 60260.0}
CURVES = DATA_DIR / "passbands" / "BlackGEM"


@pytest.fixture(scope="module")
def bg():
    return make_blackgem_table(SHORT, np.random.default_rng(1))


def test_schedule_follows_the_published_numbers(bg):
    t = bg
    assert (t["exptime"] == 60.0).all() and t["dec"].max() <= 30.0
    assert set(t["filter"]) == {"q", "u", "i"}
    # every visit: a q exposure, then one second band, u and i taking turns
    n = t["filter"].value_counts()
    assert n["q"] == n["u"] + n["i"] and abs(n["u"] - n["i"]) < 0.1 * n["q"]
    # at most 3 telescopes x about 200 visits a night
    per_night = t[t["filter"] == "q"].groupby("night").size()
    assert per_night.max() <= 3 * 210
    # medians as set; never deeper than the dark-sky limits
    med = t.groupby("filter")["maglim"].median()
    assert abs(med["q"] - 21.3) < 0.1 and abs(med["i"] - 20.1) < 0.1 and abs(med["u"] - 19.3) < 0.1
    assert t.loc[t["filter"] == "q", "maglim"].max() <= 22.2


def test_oldest_fields_first(bg):
    # a field is not observed again before every visible field had its turn: gaps of several nights
    q = bg[bg["filter"] == "q"]
    gaps = q.groupby(["ra", "dec"])["night"].apply(lambda x: np.diff(np.unique(x)))
    gaps = np.concatenate([g for g in gaps.to_numpy() if len(g)])
    assert np.median(gaps) >= 4


def test_same_seed_same_schedule():
    a = make_blackgem_table(SHORT, np.random.default_rng(5))
    b = make_blackgem_table(SHORT, np.random.default_rng(5))
    pd.testing.assert_frame_equal(a, b)


def test_q_only_option():
    t = make_blackgem_table({**SHORT, "second_bands": []}, np.random.default_rng(2))
    assert set(t["filter"]) == {"q"}


def test_fast_area_option():
    box = {"ra": [0.0, 360.0], "dec": [-40.0, -30.0], "share": 0.6}
    t = make_blackgem_table({**SHORT, "fast_area": box}, np.random.default_rng(3))
    base = make_blackgem_table(SHORT, np.random.default_rng(3))
    q, q0 = t[t["filter"] == "q"], base[base["filter"] == "q"]

    def per_field(tab):
        inside = tab[(tab["dec"] >= -40) & (tab["dec"] <= -30)]
        return len(inside) / inside.groupby(["ra", "dec"]).ngroups

    # fields in the box are seen more often than without the option
    assert per_field(q) > 1.5 * per_field(q0)
    assert len(q) == len(q0)  # the same number of visits, only shared differently
    with pytest.raises(ValueError):
        make_blackgem_table(
            {**SHORT, "fast_area": {"ra": [0, 1], "dec": [80, 89]}}, np.random.default_rng(3)
        )


@pytest.mark.skipif(not (CURVES / "system_q.dat").exists(), reason="curves not downloaded")
def test_zero_points_match_the_measured_curves():
    from elynx.surveys.custom import zp_per_sec

    for b, zp in BLACKGEM_ZP_PER_SEC.items():
        tab = np.loadtxt(CURVES / f"system_{b}.dat")
        assert abs(zp_per_sec(tab, 0.60) - zp) < 0.01
        # the whole system is below the filter alone at every wavelength
        filt = np.loadtxt(CURVES / f"filter_{b}.dat")
        assert np.all(tab[:, 1] <= filt[:, 1] + 0.005)
