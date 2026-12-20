"""4MOST live spectra (issue #37, part 2)."""

import copy

import numpy as np
import pandas as pd
import pytest
from test_simulation_e2e import ctx, toy_library, toy_survey  # noqa: F401  (shared fixtures)

from elynx import DATA_DIR
from elynx.io import write_chunk
from elynx.simulate import simulate_batch
from elynx.spectra import (
    SPECTRA_DEFAULTS,
    fibre_host_share,
    get_maker,
    live_queue,
    read_spectra,
    spectra_settings,
    spectrum_time,
)

TABLE = DATA_DIR / SPECTRA_DEFAULTS["table"]
needs_table = pytest.mark.skipif(not TABLE.exists(), reason="needs SNANA's 4MOST table")


def _lc(mags, t=None, bands="griz", survey="LSST", err=1.0):
    """One observation per (time, band) with FLUXCAL from the given magnitudes."""
    t = np.arange(len(mags), dtype=float) if t is None else np.asarray(t, float)
    rows = []
    for tt, m in zip(t, mags, strict=True):
        for k, b in enumerate(bands):
            rows.append((survey, b, tt + 0.01 * k, 10 ** (-0.4 * (m - 27.5)), err))
    return pd.DataFrame(rows, columns=["SURVEY", "BAND", "MJD", "FLUXCAL", "FLUXCALERR"])


S = spectra_settings({})
RENEW = spectra_settings({"queue_extend": "renew"})


def test_queue_add_extension():
    # default "add": selected at 2.0 (end 6.0); the night's 3 other bright bands add 4 days each
    q = live_queue(_lc([23.5, 23.5, 22.0, 23.0, 23.0, 23.0, 23.0, 23.0]), S)
    assert q is not None and q[0] == 2.0 and np.isclose(q[1], 18.0)
    # bright again on night 8, still queued: 4 more observations, 16 more days
    q = live_queue(_lc([23.5, 23.5, 22.0, 23.0, 23.0, 23.0, 23.0, 23.0, 22.0]), S)
    assert q is not None and np.isclose(q[1], 34.0)


def test_queue_selection_and_extension():
    # 23.5 mag (S/N 6.3) on nights 0-1: detected but too faint; 22 mag from night 2
    # (the night's other bands, 0.01-0.03 d later, are bright too and extend it a little)
    q = live_queue(_lc([23.5, 23.5, 22.0, 23.0, 23.0, 23.0, 23.0, 23.0]), RENEW)
    assert q is not None and q[0] == 2.0 and np.isclose(q[1], 6.03)
    # bright again on night 5 while still queued: the queue runs until 5 + 4
    q = live_queue(_lc([23.5, 23.5, 22.0, 23.0, 23.0, 22.0, 23.0, 23.0]), RENEW)
    assert q is not None and np.isclose(q[1], 9.03)
    # bright on night 8, after the queue ended on night 6: no extension
    q = live_queue(_lc([23.5, 23.5, 22.0, 23.0, 23.0, 23.0, 23.0, 23.0, 22.0]), RENEW)
    assert q is not None and np.isclose(q[1], 6.03)


def test_queue_needs_bands_nights_and_brightness():
    assert live_queue(_lc([22.0, 22.0], bands="gr"), S) is None  # only 2 bands
    assert live_queue(_lc([22.0]), S) is None  # one night
    assert live_queue(_lc([23.5, 23.5, 23.5]), S) is None  # never brighter than 22.5
    assert live_queue(_lc([22.0, 22.0], survey="ZTF"), S) is None
    assert live_queue(_lc([22.0, 22.0], bands="uy"), S) is None


def test_spectrum_time():
    rng = np.random.default_rng(1)
    assert spectrum_time((10.0, 14.0), spectra_settings({"visits": "all"}), rng) == 12.0
    assert spectrum_time((10.0, 11.0), spectra_settings({"visits": "all"}), rng) == 11.0
    t = [spectrum_time((0.0, 4.0), S, rng) for _ in range(20000)]
    got = np.array([x is not None for x in t])
    assert np.isclose(got.mean(), 1 - np.exp(-4 / 14), atol=0.01)
    assert max(x for x in t if x is not None) <= 4.0


def test_settings_errors():
    with pytest.raises(ValueError, match="Unknown spectra"):
        spectra_settings({"bogus": 1})
    with pytest.raises(ValueError, match="visits"):
        spectra_settings({"visits": "sometimes"})


def test_fibre_host_share():
    tiny = fibre_host_share(0.0, 0.01, S)  # a point-like host under the transient
    assert np.isclose(tiny, 1.0, atol=0.01)
    big = fibre_host_share(0.0, 5.0, S)
    assert 0 < big < 0.1  # most of a big galaxy's light misses the fibre
    far = fibre_host_share(20.0, 0.5, S)
    assert far < 1e-6
    assert fibre_host_share(0.5, 1.0, S) < fibre_host_share(0.0, 1.0, S)


@needs_table
def test_noise_matches_snana_table():
    m = get_maker({"exptime": 3600.0})
    fnu = np.full(len(m.query_waves), 10 ** (-0.4 * (22.0 - 31.4)))  # 22 mag AB, in nJy
    out = m.make(fnu, np.zeros_like(fnu), np.random.default_rng(0))
    snr = out["SIM_FLUX_TRUE"] / out["FLUXERR"]
    # the table gives S/N 4.984 (first bin) and 4.945 (last bin) at r = 22 for 3,600 s
    assert np.isclose(snr[0], 4.984, rtol=0.02) and np.isclose(snr[-1], 4.945, rtol=0.02)
    # 15 A bins: f_lambda times the bin width is the bin's flux
    assert len(out["FLUX"]) == 287 and np.allclose(m.width, 15.0)


@needs_table
def test_simulation_with_spectra(ctx, tmp_path):  # noqa: F811
    base = simulate_batch(copy.deepcopy(ctx), 40, seed=3, id_offset=1)["records"]
    ctx.cfg["spectra"] = {
        "survey": "TOY",
        "bands": ["g", "r"],
        "nbands": 2,
        "dec_max": 90.0,
        "b_min": 0.0,
        "visits": "all",
        "mag_limit": 30.0,
    }
    recs = simulate_batch(ctx, 40, seed=3, id_offset=1)["records"]
    h0 = pd.DataFrame([r["head"] for r in base]).set_index("SNID")
    h = pd.DataFrame([r["head"] for r in recs]).set_index("SNID")
    # spectra use their own random numbers: everything else is unchanged
    same = [c for c in h0 if not c.startswith("REDSHIFT")]
    pd.testing.assert_frame_equal(h0[same], h[same])
    for a, b in zip(base, recs, strict=True):
        pd.testing.assert_frame_equal(a["phot"], b["phot"])
    has = h["SPEC_MJD"] > 0
    assert has.sum() > 0 and (h.loc[has, "SIM_SPEC_QUEUED"] == 1).all()
    assert (h.loc[~has, "SPEC_SNR15"] == -9).all()
    assert (h.loc[has, "SPEC_MJD"] - h.loc[has, "SIM_SPEC_MJD_QUEUE"] <= 2.0 + 1e-9).all()
    good = h["SPEC_SNR15"] >= 5
    assert (h.loc[good, "SPEC_Z"] > 0).all() and (h.loc[~good, "SPEC_Z"] == -9).all()
    assert np.allclose(h.loc[good, "REDSHIFT_FINAL"], h.loc[good, "SPEC_Z"])
    # written as <stem>_SPEC.parquet, one row per spectrum
    write_chunk(recs, tmp_path / "M", "M-0001", "parquet")
    sp, meta = read_spectra(tmp_path / "M" / "parquet" / "M-0001_SPEC.parquet")
    assert len(sp) == has.sum() and set(sp["SNID"]) == set(h.index[has].astype(str))
    assert len(meta["wave_min"]) == len(sp["FLUX"].iloc[0]) == 287
    k = sp["SNID"].tolist().index(str(h.index[has][0]))
    assert np.isclose(sp["MJD"].iloc[k], h.loc[h.index[has][0], "SPEC_MJD"])


@needs_table
@pytest.mark.slow
def test_add_spectra_end_to_end(tmp_path):
    import json
    import subprocess
    import sys

    from elynx.subset import subset_dataset

    ds = tmp_path / "out"
    cmd = [sys.executable, "-m", "elynx.cli"]
    gen = cmd + ["generate", "-o", str(ds), "--class", "SNIa-SALT3", "--n", "30"]
    gen += ["--seed", "3", "--jobs", "2", "--format", "parquet"]
    subprocess.run(gen, check=True, capture_output=True)
    phot = {p: p.read_bytes() for p in ds.rglob("*_PHOT.parquet")}
    head0 = pd.concat(pd.read_parquet(p) for p in ds.rglob("*_HEAD.parquet"))
    add = cmd + ["add-spectra", "-d", str(ds), "--visits", "all", "--seed", "1"]
    subprocess.run(add, check=True, capture_output=True)
    head = pd.concat(pd.read_parquet(p) for p in ds.rglob("*_HEAD.parquet"))
    sp = pd.concat(read_spectra(p)[0] for p in ds.rglob("*_SPEC.parquet"))
    assert {p: p.read_bytes() for p in ds.rglob("*_PHOT.parquet")} == phot  # light curves kept
    pd.testing.assert_frame_equal(
        head0.reset_index(drop=True), head[head0.columns].reset_index(drop=True)
    )
    queued = head["SIM_SPEC_QUEUED"] == 1
    assert queued.sum() > 0 and (head.loc[queued, "SPEC_MJD"] > 0).all()  # visits: all
    assert len(sp) == queued.sum() and set(sp["SNID"]) == set(head.loc[queued, "SNID"])
    # the SN Ia spectrum looks like its model: true flux positive where the model covers it
    assert (np.concatenate(sp["SIM_FLUX_TRUE"].to_list()) >= 0).all()
    meta = json.loads((ds / "A_DATASET.json").read_text())
    assert meta["spectra"][-1]["spectra"] == len(sp)
    # running again replaces them (same seed: same spectra)
    subprocess.run(add, check=True, capture_output=True)
    sp2 = pd.concat(read_spectra(p)[0] for p in ds.rglob("*_SPEC.parquet"))
    assert np.allclose(np.concatenate(sp["FLUX"].to_list()), np.concatenate(sp2["FLUX"].to_list()))
    # a subset keeps the spectra of the objects it keeps
    sub = tmp_path / "sub"
    subset_dataset(ds, sub, per_class=10, seed=0)
    hs = pd.concat(pd.read_parquet(p) for p in sub.rglob("*_HEAD.parquet"))
    ss = pd.concat(read_spectra(p)[0] for p in sub.rglob("*_SPEC.parquet"))
    assert set(ss["SNID"]) == set(hs.loc[hs["SIM_SPEC_QUEUED"] == 1, "SNID"])
