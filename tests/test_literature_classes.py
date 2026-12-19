"""SNIa-03fg, SNIa-CSM, KN-GW and the Rubin ToO follow-up (issue #32, step 3a)."""

import numpy as np
import pytest

from elynx.config import load_class_config
from elynx.gw import HORIZON_OVER_RANGE, antenna_theta, gw_settings, gw_snr, horizon_mpc
from elynx.models.factory import _salt_param, asym_gauss, build_model
from elynx.models.ia_csm import shape_stats


def test_gw_settings_defaults_and_checks():
    assert gw_settings({}) is None
    g = gw_settings({"gw_detection": True})
    assert g == {"range_mpc": 280.0, "snr_threshold": 8.0, "cos_inclination_param": "COSTHETA"}
    assert horizon_mpc(g) == pytest.approx(HORIZON_OVER_RANGE * 280.0)
    assert horizon_mpc({**g, "snr_threshold": 16.0}) == pytest.approx(HORIZON_OVER_RANGE * 140.0)
    with pytest.raises(ValueError):
        gw_settings({"gw_detection": {"range_mpc": 0}})


def test_gw_range_is_the_orientation_averaged_distance():
    # the range is the distance whose sphere holds as many detections as the whole population:
    # <(Theta/4)^3>^(1/3) = 1 / 2.2643 (Finn & Chernoff 1993)
    rng = np.random.default_rng(3)
    th = antenna_theta(rng.uniform(-1, 1, 400_000), rng)
    assert th.min() >= 0 and th.max() <= 4.0
    assert np.mean((th / 4) ** 3) ** (1 / 3) == pytest.approx(1 / HORIZON_OVER_RANGE, rel=0.01)


def test_gw_detection_favours_face_on_binaries():
    g = gw_settings({"gw_detection": {"range_mpc": 100}})
    rng = np.random.default_rng(4)
    n = 200_000
    ci = rng.uniform(-1, 1, n)
    d = horizon_mpc(g) * rng.uniform(0, 1, n) ** (1 / 3)
    det = gw_snr(d, ci, g, np.random.default_rng(5)) >= g["snr_threshold"]
    assert np.abs(ci[det]).mean() > 0.7  # 0.5 for random orientations
    # nothing beyond the horizon, and the SNR falls as 1/d
    assert gw_snr([2 * horizon_mpc(g)], [1.0], g, rng)[0] < 8.0


def test_kn_gw_class():
    cfg = load_class_config("KN-GW")
    g = gw_settings(cfg)
    assert g is not None and g["range_mpc"] == 280.0
    assert cfg["classid"] == 2232 and cfg["rate"]["r0"] == pytest.approx(9.8e-8)
    assert cfg["model"]["path"] == load_class_config("KN_B19")["model"]["path"]


def test_salt_param_uniform_and_unchanged_gaussian():
    a = _salt_param(np.random.default_rng(1), 1000, {"uniform": [0.0, 3.0]}, (-3, 3))
    assert a.min() >= 0 and a.max() <= 3 and abs(a.mean() - 1.5) < 0.1
    spec = {"peak": 0.973, "sigma_minus": 1.472, "sigma_plus": 0.222, "range": [-3.0, 3.0]}
    b = _salt_param(np.random.default_rng(2), 500, spec, (-3, 3))
    c = asym_gauss(np.random.default_rng(2), 500, 0.973, 1.472, 0.222, -3.0, 3.0)
    assert np.array_equal(b, c)  # existing SALT classes draw exactly as before


def test_snia_03fg_population():
    cfg = load_class_config("SNIa-03fg")
    spec = build_model(cfg)
    n = 4000
    out = spec.sample(n, np.full(n, 0.05), np.random.default_rng(6), np.full(n, 36.7))
    assert out["x1"].min() >= 0 and out["x1"].max() <= 3
    mb_abs = np.asarray(out["mB"]) - 36.7
    assert abs(np.median(mb_abs) - (-20.0)) < 0.1  # Ashall et al. 2021: -21 < M_B < -19


def test_shape_stats_on_an_exponential_decline():
    ph = np.arange(-20.0, 400.0, 1.0)
    wv = np.linspace(3000.0, 9000.0, 50)
    mag = np.where(ph < 0, 0.05 * ph**2, 0.01 * ph)  # peak at 0, then 1 mag per 100 days
    fl = np.outer(10 ** (-0.4 * mag), np.ones_like(wv))
    dec, dur = shape_stats(ph, wv, fl)
    assert dec == pytest.approx(1.0, abs=0.01)
    # 20% of peak = 1.75 mag: from -5.9 d to +174.7 d
    assert dur == pytest.approx(174.7 + np.sqrt(1.747 / 0.05), abs=2.5)  # 1-day grid


def test_rubin_too_sequence(monkeypatch):
    from elynx import simulate
    from elynx.surveys import build_survey

    s = build_survey("rubin_too")
    fu = s.meta["followup"]
    assert s.kind == "followup" and fu["trigger_survey"] == "GW" and fu["fraction"] == 0.33
    depth = s.meta["median_depth_30s"]
    tab = s.obstable._table
    row = s.meta["row_of"]["r|120"]
    assert tab["maglim"].iloc[row] == pytest.approx(depth["r"] + 1.25 * np.log10(4.0))
    seen = {}

    def fake_observe(s_, spec, state, params, tt, tn, ff, idx, rng, key, host):
        seen.update(t=np.asarray(tt), f=list(ff), idx=np.asarray(idx))
        return "ok"

    monkeypatch.setattr(simulate, "observe", fake_observe)
    valid = {f: True for f in "ugrizy"}
    rng = np.random.default_rng(7)
    # no GW alert: nothing, and no random number used
    assert simulate.followup_observations(s, None, None, {}, None, 0.05, valid, rng) is None
    outs = [
        simulate.followup_observations(
            s, None, None, {}, 100.0, 0.05, valid, np.random.default_rng(k)
        )
        for k in range(300)
    ]
    assert abs(np.mean([o == "ok" for o in outs]) - 0.33) < 0.08  # the followed-up share
    simulate.followup_observations(
        s,
        None,
        None,
        {},
        100.0,
        0.05,
        valid,
        np.random.default_rng(next(k for k, o in enumerate(outs) if o)),
    )
    assert seen["f"] == ["g", "r", "i"] * 3 + ["r", "i"] * 3
    t = seen["t"] - 100.0
    assert 0 <= t[0] <= 1.0 and t[-1] - t[0] == pytest.approx(3.0 + 0.02)
    assert all(tab["exptime"].iloc[k] == 180 for k in seen["idx"][9:])


@pytest.mark.slow
def test_snia_csm_library():
    cfg = load_class_config("SNIa-CSM")
    cfg["model"]["n_templates"] = 40
    spec = build_model(cfg)
    lib_params = spec.meta["template_params"]
    assert len(lib_params) == 40
    peaks = spec.meta["peak_absmag_b"] if "peak_absmag_b" in spec.meta else None
    if peaks is not None:
        assert np.all((np.asarray(peaks) >= -21.0) & (np.asarray(peaks) <= -19.1))
