"""Swift UVOT follow-up (issue #22) on the toy survey and model."""

import math

import numpy as np
import pytest
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)

from elynx.simulate import SimContext, simulate_batch
from elynx.surveys.swift import UVOT, build_swift, depth_5sigma, filter_exptimes


def _run(ctx, n=20, seed=3, **cfg):
    sw = build_swift({"label": "SWIFT", "trigger_survey": "TOY", "jitter_days": 0.0, **cfg})
    ctx2 = SimContext(ctx.class_cfg, ctx.spec, ctx.surveys + [sw], ctx.cfg, ctx.cosmo, ctx.zrange)
    out = simulate_batch(ctx2, n, seed=seed, id_offset=1)
    assert out["records"]
    return out["records"]


def test_depth_formula():
    # S = 5 sqrt(S + B t): check the solution and the zero-background limit
    m = depth_5sigma(18.0, 0.1, 1000.0)
    s = 10 ** (-0.4 * (m - 18.0)) * 1000.0
    assert math.isclose(s, 5 * math.sqrt(s + 100.0), rel_tol=1e-9)
    assert math.isclose(depth_5sigma(18.0, 0.0, 1.0), 18.0 - 2.5 * math.log10(25.0))


def test_exposure_split():
    mode = filter_exptimes({"visit_exptime": 2000.0}, UVOT)
    assert math.isclose(sum(mode.values()), 2000.0)
    assert mode["UVM2"] > mode["UVW2"] > mode["UVW1"] > mode["V"] == mode["U"]
    equal = filter_exptimes({"visit_exptime": 600.0, "exposure_split": "equal"}, UVOT)
    assert all(math.isclose(v, 100.0) for v in equal.values())
    with pytest.raises(ValueError):
        filter_exptimes({"exposure_split": "nope"}, UVOT)


def test_programme_schedule(ctx):
    recs = _run(ctx, select={"mode": "fraction", "fraction": 1.0})
    for r in recs:
        h, p = r["head"], r["phot"]
        assert h["FOLLOWUP_SWIFT"] == 1
        ps = p[p["SURVEY"] == "SWIFT"]
        nf = ps["BAND"].nunique()
        one = ps[ps["BAND"] == ps["BAND"].iloc[0]]  # one filter: one row per visit
        visits = np.sort(one["MJD"].to_numpy()) - h["MJD_TRIGGER"]
        assert 1.0 <= visits[0] <= 3.1
        early = np.diff(visits[visits <= 30])
        late = np.diff(visits[visits > 31])
        assert np.allclose(early, 2.0) and np.allclose(late, 5.0)
        assert visits[-1] <= 60.5
        assert h["NOBS_SWIFT"] == len(ps) == len(visits) * nf


def test_selection_modes(ctx):
    none = _run(ctx, select={"mode": "brightness", "peak_mag": -50.0, "bands": ["g", "r"]})
    assert all(r["head"]["FOLLOWUP_SWIFT"] == 0 for r in none)
    assert all((r["phot"]["SURVEY"] != "SWIFT").all() for r in none)
    every = _run(ctx, select={"mode": "brightness", "peak_mag": 99.0, "bands": ["g", "r"]})
    assert all(r["head"]["FOLLOWUP_SWIFT"] == 1 for r in every)
    everyone = _run(ctx, select={"mode": "all"}, schedule="full")
    assert all(r["head"]["FOLLOWUP_SWIFT"] == 1 for r in everyone)
    zcut = _run(ctx, n=40, select={"mode": "redshift", "zmax": 0.05})
    for r in zcut:
        assert r["head"]["FOLLOWUP_SWIFT"] == int(r["head"]["SIM_REDSHIFT_CMB"] < 0.05)


def test_full_schedule_not_tied_to_trigger(ctx):
    recs = _run(ctx, select={"mode": "fraction", "fraction": 1.0}, schedule="full")
    before = 0
    for r in recs:
        h, p = r["head"], r["phot"]
        ps = p[p["SURVEY"] == "SWIFT"]
        t = np.sort(ps.loc[ps["BAND"] == ps["BAND"].iloc[0], "MJD"].to_numpy())
        assert len(t) > 1 and np.allclose(np.diff(t), 2.0)
        before += int(t[0] < h["MJD_TRIGGER"])
    assert before == len(recs)  # visits start before the trigger


def test_bad_settings():
    with pytest.raises(ValueError):
        build_swift({"select": {"mode": "nope"}})
    with pytest.raises(ValueError):
        build_swift({"schedule": "weekly"})


def test_card():
    from elynx.cards import build_card

    card, curves = build_card("swift")
    assert card["survey"] == "SWIFT" and card["kind"] == "followup"
    assert set(card["bands"]) == set(UVOT)
    assert card["cadence"]["schedule"] == "trigger"
    assert all(0 < c[:, 1].max() <= 1 for c in curves.values())
