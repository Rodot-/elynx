"""elynx add-host-images: matching hosts to HST galaxies, the rotation trick, the files written."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from elynx.host_images import best_angles, match_hosts


def _bar(n=129, scale=0.05):
    """A thin bar along x (east), as a stamp."""
    j = (np.arange(n) - (n - 1) / 2) * scale
    return np.exp(-0.5 * ((j[None, :] / 0.6) ** 2 + (j[:, None] / 0.05) ** 2))


def test_best_angle_turns_the_galaxy_onto_the_offset():
    st = _bar()
    rng = np.random.default_rng(0)
    # objects due north and due east of the centre, 0.4" out
    ang, fit = best_angles(st, 0.05, np.array([0.0, 0.4]), np.array([0.4, 0.0]), rng)
    # north: the bar must be turned by 90 or 270 degrees; east: by 0 or 180
    assert min(abs(ang[0] - 90), abs(ang[0] - 270)) < 5
    assert min(ang[1] % 180, 180 - ang[1] % 180) < 5
    assert (fit > 0.6).all()


def test_best_angle_cannot_help_far_outside_the_galaxy():
    ang, fit = best_angles(
        _bar(), 0.05, np.array([20.0]), np.array([0.0]), np.random.default_rng(1)
    )
    assert fit[0] == 0.0


def test_match_hosts_uses_the_galaxy_itself_when_it_is_in_the_sample():
    rng = np.random.default_rng(2)
    n = 400
    gal = pd.DataFrame(
        {
            "ra": 150 + rng.uniform(0, 0.1, n),
            "dec": 2 + rng.uniform(0, 0.1, n),
            "mag": rng.uniform(20, 25, n),
            "rflux": rng.uniform(0.1, 1.0, n),
            "z": rng.uniform(0.1, 1.5, n),
        }
    )
    gal["r50"] = gal.rflux
    # half the hosts sit on a sample galaxy (0.1" away), half nowhere near one
    hosts = pd.DataFrame(
        {
            "ra": np.r_[gal.ra[:100] + 0.1 / 3600, 151 + rng.uniform(0, 0.1, 100)],
            "dec": np.r_[gal.dec[:100], 3 + rng.uniform(0, 0.1, 100)],
            "flux_radius": np.r_[gal.rflux[:100] / 0.52 / 0.15, rng.uniform(1, 6, 100)],
            "lp_zpdf": np.r_[gal.z[:100], rng.uniform(0.1, 1.5, 100)],
            "hsc_i_mag_auto": np.r_[gal.mag[:100] - 0.1, rng.uniform(20, 25, 100)],
        }
    )
    m = match_hosts(hosts, gal)
    assert (m.MATCH[:100] == "exact").all()
    assert (m.GALSIM_INDEX[:100] == np.arange(100)).all()
    assert (m.DILATE[:100] == 1.0).all()
    assert (m.MATCH[100:] == "lookalike").all()
    assert (m.MATCH_SEP_ARCSEC[100:] == -1).all()
    # a look-alike is close in magnitude
    dmag = gal.mag.values[m.GALSIM_INDEX[100:]] - hosts.hsc_i_mag_auto.values[100:] - 0.1
    assert np.median(np.abs(dmag)) < 0.3


@pytest.mark.slow
def test_add_host_images_end_to_end(tmp_path):
    from elynx.host_images import galsim_dir

    try:
        galsim_dir()
    except FileNotFoundError:
        pytest.skip("GalSim COSMOS sample not downloaded")
    ds = tmp_path / "out"
    cmd = [sys.executable, "-m", "elynx.cli"]
    gen = cmd + ["generate", "-o", str(ds), "--class", "SNIa-SALT3", "--class", "TDE"]
    gen += ["--n", "6", "--seed", "3", "--jobs", "2", "--format", "parquet"]
    subprocess.run(gen, check=True, capture_output=True)
    ddir = ds
    before = {p: p.read_bytes() for p in ddir.rglob("*_HEAD.parquet")}
    subprocess.run(
        cmd + ["add-host-images", "-d", str(ddir), "--jobs", "2"], check=True, capture_output=True
    )
    hi = ddir / "HOSTIMG"
    o = pd.read_parquet(hi / "objects.parquet")
    h = pd.read_parquet(hi / "hosts.parquet")
    st = np.load(hi / "stamps_hst.npy", mmap_mode="r")
    assert len(o) == 12 and set(o.CLASS) == {"SNIa-SALT3", "TDE"}
    assert st.shape == (len(h), 128, 128) and st.dtype == np.float16
    assert np.allclose(np.asarray(st).max((1, 2)), 1.0)
    assert set(h.MATCH) <= {"exact", "lookalike"}
    assert ((o.ANGLE_DEG >= 0) & (o.ANGLE_DEG < 360)).all()
    assert ((o.FIT_HST >= 0) & (o.FIT_HST <= 1)).all()
    # no stored value changed
    assert {p: p.read_bytes() for p in ddir.rglob("*_HEAD.parquet")} == before
    meta = json.loads((ddir / "A_DATASET.json").read_text())
    assert meta["host_images"][-1]["n_objects"] == 12
    # running again needs --overwrite
    r = subprocess.run(cmd + ["add-host-images", "-d", str(ddir)], capture_output=True)
    assert r.returncode == 2
    # --overwrite remakes the stamps but keeps real survey stamps (same hosts; #167)
    (hi / "real_test.json").write_text("{}")
    subprocess.run(
        cmd + ["add-host-images", "-d", str(ddir), "--jobs", "2", "--overwrite"],
        check=True,
        capture_output=True,
    )
    assert (hi / "real_test.json").read_text() == "{}"
    assert json.loads((hi / "HOSTIMG.json").read_text())["version"] == 2
    # colour gradients (issue #30): bulge maps now; bulge spectra once there are host spectra
    b = pd.read_parquet(hi / "bulge.parquet")
    share = np.load(hi / "bulge_share.npy", mmap_mode="r")
    assert share.shape == st.shape and len(b) == len(h)
    assert float(np.asarray(share).min()) >= 0 and float(np.asarray(share).max()) <= 1
    assert (np.asarray(share)[~b.HAS_BULGE.to_numpy()] == 0).all()
    assert not (hi / "bulge_sed.npy").exists()
    frac = (b.BULGE_SUM_HST / h.STAMP_SUM_HST)[b.HAS_BULGE]
    assert np.allclose(frac, b.BULGE_FRAC_F814W[b.HAS_BULGE], atol=0.1)
    subprocess.run(cmd + ["add-host-seds", "-d", str(ddir)], check=True, capture_output=True)
    r = subprocess.run(
        cmd + ["add-host-images", "-d", str(ddir), "--bulge-only"], capture_output=True
    )
    assert r.returncode == 2
    subprocess.run(
        cmd + ["add-host-images", "-d", str(ddir), "--bulge-only", "--overwrite"],
        check=True,
        capture_output=True,
    )
    sed = np.load(hi / "bulge_sed.npy")
    hb = b.HAS_BULGE.to_numpy()[o.HOST_INDEX.to_numpy()]
    assert sed.shape[0] == len(o) and np.isfinite(sed[hb]).all() and np.isnan(sed[~hb]).all()
    # per-visit images to FITS
    st_dir = tmp_path / "stamps"
    subprocess.run(
        cmd
        + ["visit-stamps", str(ddir), "-o", str(st_dir), "--class", "TDE", "--visits", "3"]
        + ["--max-objects", "2", "--gradients", "--pixels", "32"],
        check=True,
        capture_output=True,
    )
    from astropy.io import fits

    files = sorted(st_dir.glob("*_LSST.fits"))
    assert len(files) == 2
    with fits.open(files[0]) as f:
        assert f["SCIENCE"].data.shape[1:] == (32, 32)
        assert len(f["VISITS"].data) == f["SCIENCE"].data.shape[0] <= 3
        assert np.allclose(f["DIFFERENCE"].data, f["SCIENCE"].data - f["REFERENCE"].data)


def test_hst_to_sky_mirrors_and_turns():
    """GalSim's +x axis ends up at 80.2 deg from east toward north, mirrored (#167)."""
    galsim = pytest.importorskip("galsim")
    from elynx.host_images import HST_TO_SKY_TURN_DEG, hst_to_sky

    y, x = np.mgrid[0:64, 0:64] - 31.5

    def draw(g):
        a = hst_to_sky(g).drawImage(nx=64, ny=64, scale=0.1, method="no_pixel").array
        return a / a.sum()

    # a galaxy long along +x: its long axis turns to 260.2 = 80.2 deg (mod 180)
    w = draw(galsim.Gaussian(sigma=1.0).shear(q=0.3, beta=0.0 * galsim.radians))
    xx, yy, xy = (w * x * x).sum(), (w * y * y).sum(), (w * x * y).sum()
    theta = np.degrees(0.5 * np.arctan2(2 * xy, xx - yy)) % 180
    assert abs(theta - HST_TO_SKY_TURN_DEG % 180) < 0.5
    # a spot at (+2, +1) arcsec: mirrored to (-2, +1), then turned by 260.2 deg
    w = draw(galsim.Gaussian(sigma=0.2).shift(2.0, 1.0))
    t = np.radians(HST_TO_SKY_TURN_DEG)
    want = (-2.0 * np.cos(t) - np.sin(t), -2.0 * np.sin(t) + np.cos(t))
    got = ((w * x).sum() * 0.1, (w * y).sum() * 0.1)
    assert np.allclose(got, want, atol=0.05)
