"""False (bogus) detections (issue #90)."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import elynx  # noqa: F401  (before sncosmo)
from elynx.bogus import BogusDetections, settings
from elynx.simulate import counted_detections


def test_settings():
    assert settings({}) is None and settings({"bogus": None}) is None
    assert settings({"bogus": False}) is None
    assert settings({"bogus": {}}) is not None  # an empty section: on, with the defaults
    s = settings({"bogus": True})
    assert s["radius_arcsec"] == 1.0 and s["count_for_trigger"] is False
    s = settings({"bogus": {"density_per_deg2": {"LSST": 237}, "host_factor": 2}})
    assert s["density_per_deg2"] == {"LSST": 237.0} and s["host_factor"] == 2.0
    with pytest.raises(ValueError, match="unknown"):
        settings({"bogus": {"densty": 3}})
    with pytest.raises(ValueError, match="snr_slope"):
        settings({"bogus": {"snr_slope": 0}})


def test_density_from_run_file_or_survey():
    run = settings({"bogus": {"density_per_deg2": {"ZTF": 50}}})
    lsst = BogusDetections.for_survey(run, "LSST", {"bogus": {"density_per_deg2": 450}})
    assert lsst is not None and lsst.density_per_deg2 == 450
    ztf = BogusDetections.for_survey(run, "ZTF", {"bogus": {"density_per_deg2": 160}})
    assert ztf is not None and ztf.density_per_deg2 == 50  # the run file wins
    assert BogusDetections.for_survey(run, "PS1", {}) is None  # none unless set
    off = settings({"bogus": {"density_per_deg2": {"LSST": 0}}})
    assert BogusDetections.for_survey(off, "LSST", {"bogus": {"density_per_deg2": 450}}) is None


def test_chance_per_visit():
    b = BogusDetections(450.0)
    # LSST's design value: about 1 in 9,000 visits
    assert 1 / b.chance(n=1)[0] == pytest.approx(9170, rel=0.01)
    b = BogusDetections(450.0, host_factor=2.0)
    p = b.chance(np.array([0.0, 1.0, np.nan, -3.0]))
    assert p == pytest.approx(b.chance(n=1)[0] * np.array([1, 3, 1, 1]))


def test_draw_rate_and_snr():
    rng = np.random.default_rng(0)
    area = np.pi * (1 / 3600) ** 2
    b = BogusDetections(0.3 / area, snr_slope=3.0, snr_max=50.0)
    err = np.full(200_000, 2.0)
    hit, flux = b.draw(err, 5.0, rng)
    assert hit.mean() == pytest.approx(0.3, abs=0.005)
    assert (flux[~hit] == 0).all()
    snr = flux[hit] / 2.0
    assert snr.min() >= 5.0 and snr.max() <= 50.0
    assert (snr > 10).mean() == pytest.approx(2.0**-3, abs=0.01)  # N(>S/N) ~ S/N^-3
    # the same random numbers give the same draws
    hit2, flux2 = b.draw(err, 5.0, np.random.default_rng(0))
    assert np.array_equal(hit, hit2) and np.array_equal(flux, flux2)


def test_false_detections_count_for_trigger_only_when_asked():
    p = pd.DataFrame({"DETECT": [True, True, False, True], "SIM_BOGUS": [0, 1, 0, 1]})
    assert counted_detections(p, None).tolist() == [True, False, False, False]
    assert counted_detections(p, {"count_for_trigger": True}).tolist() == [True, True, False, True]
    assert counted_detections(p.drop(columns="SIM_BOGUS"), None).tolist() == [
        True,
        True,
        False,
        True,
    ]


def _generate(tmp_path, name, extra):
    run = tmp_path / f"{name}.yaml"
    run.write_text(
        "surveys: [madeup/examples/ground_4m]\n"
        "survey_overrides: {madeup/examples/ground_4m: {coverage: 1.0}}\n"
        "trigger: {surveys: any}\n" + extra
    )
    ds = tmp_path / name
    cmd = [sys.executable, "-m", "elynx.cli", "generate", "-c", str(run), "-o", str(ds)]
    cmd += ["--class", "SNIa-SALT3", "--n", "10", "--seed", "2", "--jobs", "1"]
    subprocess.run(cmd + ["--format", "parquet"], check=True, capture_output=True)
    out = []
    for kind in ("HEAD", "PHOT"):
        files = sorted(ds.rglob(f"*_{kind}.parquet"))
        out.append(pd.concat(pd.read_parquet(f) for f in files).reset_index(drop=True))
    return out[0], out[1]


@pytest.mark.slow
def test_generate_with_false_detections(tmp_path):
    from elynx.surveys import build_survey

    label = build_survey("madeup/examples/ground_4m").name
    h0, p0 = _generate(tmp_path, "plain", "")
    # a density high enough for about 5% of visits
    dens = 0.05 / (np.pi * (1 / 3600) ** 2)
    h1, p1 = _generate(tmp_path, "bogus", f"bogus: {{density_per_deg2: {{{label}: {dens}}}}}\n")
    assert "SIM_BOGUS" not in p0
    bog = p1["SIM_BOGUS"] > 0
    assert 0.02 < bog.mean() < 0.1 and (p1["SIM_BOGUS"] == 1).any()
    assert (p1.loc[bog, "PHOTFLAG"] & 4096).all()  # they look like real detections
    # nothing else changes: same objects, triggers, other points
    pd.testing.assert_series_equal(h0["SNID"], h1["SNID"])
    pd.testing.assert_series_equal(h0["MJD_TRIGGER"], h1["MJD_TRIGGER"])
    assert (p0["MJD"].to_numpy() == p1["MJD"].to_numpy()).all()
    same = ~bog.to_numpy()
    assert np.array_equal(p0["FLUXCAL"].to_numpy()[same], p1["FLUXCAL"].to_numpy()[same])
    added = (p1["FLUXCAL"] - p0["FLUXCAL"]).to_numpy()[~same] / p1["FLUXCALERR"].to_numpy()[~same]
    assert (added >= 5.0 - 1e-6).all()
    nb = p1.assign(B=bog).groupby("SNID")["B"].sum()
    assert (h1.set_index("SNID")[f"SIM_NBOGUS_{label}"] == nb.reindex(h1["SNID"]).fillna(0)).all()
