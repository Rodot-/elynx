"""A real/bogus score for every detection (issue #176)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import elynx  # noqa: F401  (before sncosmo)
from elynx.rb_score import RBScore, settings

ZTF = {"rb_score": {"real": [8.33, 3.64], "bogus": [-5.23, 2.76]}}


def test_settings():
    assert settings({}) is None and settings({"rb_score": None}) is None
    assert settings({"rb_score": {}}) is not None  # an empty section: on, with the defaults
    s = settings({"rb_score": True})
    assert s["cut"] is None and s["snr_drop"] == 2.0 and s["surveys"] == {}
    s = settings({"rb_score": {"cut": 0.5, "surveys": {"LSST": {"real": [3, 1]}}}})
    assert s["cut"] == 0.5 and s["surveys"]["LSST"]["real"] == [3, 1]
    with pytest.raises(ValueError, match="unknown"):
        settings({"rb_score": {"cutt": 0.5}})
    with pytest.raises(ValueError, match="cut"):
        settings({"rb_score": {"cut": 1.5}})
    with pytest.raises(ValueError, match="snr_scale"):
        settings({"rb_score": {"snr_scale": 0}})


def test_for_survey():
    run = settings({"rb_score": {"surveys": {"ZTF": {"real": [5.0, 1.0]}}}})
    ztf = RBScore.for_survey(run, "ZTF", ZTF)
    assert ztf is not None and ztf.real == (5.0, 1.0) and ztf.bogus == (-5.23, 2.76)
    assert RBScore.for_survey(run, "PS1", {}) is None  # no real/bogus stage
    with pytest.raises(ValueError, match="sigma"):
        RBScore.for_survey(
            settings({"rb_score": True}), "X", {"rb_score": {"real": [1, 0], "bogus": [0, 1]}}
        )


def test_ztf_matches_the_published_rates():
    r = RBScore.for_survey(settings({"rb_score": {"snr_drop": 0.0}}), "ZTF", ZTF)
    assert r is not None
    n = 400_000
    det = np.ones(n, bool)
    snr = np.full(n, 50.0)
    rng = np.random.default_rng(0)
    real = r.draw(det, snr, 5.0, rng)
    bog = r.draw(det, snr, 5.0, rng, false_only=np.ones(n, bool))
    # Duev et al. 2019: at 0.5, 1.1% of real ones missed and 2.9% of false ones pass;
    # at 0.65, 1.7% each
    assert (real < 0.5).mean() == pytest.approx(0.011, abs=0.001)
    assert (bog >= 0.5).mean() == pytest.approx(0.029, abs=0.001)
    assert (real < 0.65).mean() == pytest.approx(0.017, abs=0.001)
    assert (bog >= 0.65).mean() == pytest.approx(0.017, abs=0.001)


def test_low_snr_bright_host_and_non_detections():
    r = RBScore(real=(3.0, 1.0), bogus=(-3.0, 1.0))
    n = 50_000
    det = np.ones(n, bool)
    rng = np.random.default_rng(1)
    hi = r.draw(det, np.full(n, 100.0), 5.0, rng)
    lo = r.draw(det, np.full(n, 5.0), 5.0, rng)
    host = r.draw(det, np.full(n, 100.0), 5.0, rng, host_ratio=np.full(n, 10.0))
    assert np.median(lo) < np.median(hi) and np.median(host) < np.median(hi)
    s = r.draw(np.array([True, False, True]), np.array([8.0, 1.0, np.nan]), 5.0, rng)
    assert np.isfinite(s[0]) and np.isnan(s[1]) and np.isfinite(s[2])
    # the same random numbers give the same scores
    a = r.draw(det[:10], np.full(10, 9.0), 5.0, np.random.default_rng(3))
    b = r.draw(det[:10], np.full(10, 9.0), 5.0, np.random.default_rng(3))
    assert np.array_equal(a, b)


def _generate(tmp_path, name, extra):
    run = tmp_path / f"{name}.yaml"
    run.write_text("surveys: [rubin, ztf]\n" + extra)
    ds = tmp_path / name
    cmd = [sys.executable, "-m", "elynx.cli", "generate", "-c", str(run), "-o", str(ds)]
    cmd += ["--class", "SNIa-SALT3", "--n", "10", "--seed", "4", "--jobs", "1"]
    subprocess.run(cmd + ["--format", "parquet"], check=True, capture_output=True)
    out = []
    for kind in ("HEAD", "PHOT"):
        files = sorted(ds.rglob(f"*_{kind}.parquet"))
        out.append(pd.concat(pd.read_parquet(f) for f in files).reset_index(drop=True))
    return out[0], out[1]


@pytest.mark.slow
def test_generate_with_scores(tmp_path):
    h0, p0 = _generate(tmp_path, "plain", "")
    h1, p1 = _generate(tmp_path, "rb", "rb_score: {}\n")
    h2, p2 = _generate(tmp_path, "cut", "rb_score: {cut: 0.9}\n")
    assert "SIM_RB" not in p0
    det = (p1["PHOTFLAG"].to_numpy() & 4096) > 0
    assert p1.loc[det, "SIM_RB"].between(0, 1).all() and p1.loc[~det, "SIM_RB"].isna().all()
    # scores alone change nothing else
    pd.testing.assert_series_equal(h0["SNID"], h1["SNID"])
    assert np.array_equal(p0["FLUXCAL"].to_numpy(), p1["FLUXCAL"].to_numpy())
    assert np.array_equal((p0["PHOTFLAG"].to_numpy() & 4096) > 0, det)
    # with a cut, low scores are no longer detections (their score is kept)
    det2 = (p2["PHOTFLAG"] & 4096) > 0
    assert det2.any() and (p2.loc[det2, "SIM_RB"] >= 0.9).all()
    assert (p2["SIM_RB"] < 0.9).any() and not det2[p2["SIM_RB"] < 0.9].any()
