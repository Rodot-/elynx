"""TiDES host spec-z selection (issue #37)."""

import numpy as np
import pandas as pd
import pytest
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)
from test_training_settings import _Hosts

from elynx.simulate import simulate_batch
from elynx.specz import (
    TIDES_DEFAULTS,
    galactic_latitude,
    host_success,
    in_footprint,
    tides_host_selected,
)


def _lc(bands="griz", t_end=200.0, peak=50.0, amp=100.0, survey="LSST"):
    """Nightly observations of a Gaussian light curve (FLUXCALERR 1, detected above 5 sigma)."""
    rows = []
    for t in np.arange(0.0, t_end, 1.0):
        for k, b in enumerate(bands):
            f = amp * np.exp(-0.5 * ((t - peak) / 10.0) ** 2)
            rows.append((survey, b, t + 0.1 * k, f, 1.0, 4096 if f > 5 else 0))
    return pd.DataFrame(
        rows, columns=["SURVEY", "BAND", "MJD", "FLUXCAL", "FLUXCALERR", "PHOTFLAG"]
    )


def test_selected_full_light_curve():
    assert tides_host_selected(_lc())


def test_not_faded_long_enough():
    # last detection near day 73 (5 sigma); observations stop 40 days later
    assert not tides_host_selected(_lc(t_end=113.0))
    assert tides_host_selected(_lc(t_end=200.0), {"faded_days": 100.0})
    assert not tides_host_selected(_lc(t_end=150.0), {"faded_days": 100.0})


def test_needs_rise_and_decline():
    assert not tides_host_selected(_lc(peak=-5.0))  # only seen fading
    assert not tides_host_selected(_lc(t_end=55.0))  # only seen rising


def test_needs_enough_bands_and_the_right_survey():
    assert not tides_host_selected(_lc(bands="gr"))
    assert tides_host_selected(_lc(bands="gr"), {"nbands": 2})
    assert not tides_host_selected(_lc(bands="uy"))  # u and y are not used
    assert not tides_host_selected(_lc(survey="ZTF"))


def test_faint_object_not_selected():
    assert not tides_host_selected(_lc(amp=4.0))


def test_other_surveys_ignored():
    p = pd.concat([_lc(), _lc(survey="ZTF", t_end=400.0, peak=300.0)], ignore_index=True)
    assert tides_host_selected(p)


def test_host_success():
    m50, tau = TIDES_DEFAULTS["m50"], TIDES_DEFAULTS["tau"]
    assert np.isclose(host_success(m50, m50, tau), 0.5)
    assert host_success(20.0) > 0.9999 and host_success(25.0) < 0.01
    assert np.all(np.diff(host_success(np.linspace(18, 26, 50))) < 0)


def test_footprint():
    assert abs(galactic_latitude([266.405], [-28.936])[0]) < 0.1  # Galactic centre
    assert abs(galactic_latitude([192.859], [27.128])[0] - 90) < 0.1  # north Galactic pole
    fp = in_footprint([150.0, 150.0, 266.4, 0.0], [2.2, 30.0, -28.9, -30.0])
    assert fp.tolist() == [True, False, False, True]


@pytest.mark.parametrize("model", ["tides", "bogus"])
def test_simulation_tides(ctx, model):  # noqa: F811
    ctx.hosts = _Hosts()
    ctx.cfg["hosts"] = {
        "specz": {
            "model": model,
            "survey": "TOY",
            "bands": ["g", "r"],
            "nbands": 2,
            "nrise_fall": 1,
            "dec_max": 90.0,
            "b_min": 0.0,
        }
    }
    if model == "bogus":
        with pytest.raises(ValueError, match="hosts.specz.model"):
            simulate_batch(ctx, 10, seed=4, id_offset=1)
        return
    recs = simulate_batch(ctx, 60, seed=4, id_offset=1)["records"]
    h = pd.DataFrame([r["head"] for r in recs])
    sel = np.array(
        [tides_host_selected(r["phot"], ctx.cfg["hosts"]["specz"]) for r in recs], dtype=int
    )
    assert (h["SIM_SPECZ_SELECTED"].to_numpy() == sel).all()
    has = h["HOSTGAL_SPECZ"].to_numpy() > 0
    # host r = 20 is far brighter than m50 = 23.5: every selected host gets its redshift
    assert (has == (sel == 1)).all() and 0 < sel.sum() < len(sel)
