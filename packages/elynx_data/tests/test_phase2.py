"""Prepare, export, read back, shortcut check."""

import json

import numpy as np
import pytest

from elynx_data import Catalog, ExportReader, Prepare, Split, export, shortcut_check

QUIET = {"log": lambda *a: None}


@pytest.fixture
def cat(datasets):
    return Catalog.open(datasets)


@pytest.fixture
def small(datasets):
    return Catalog.open(datasets, models=["TDE", "SNIa-91bg", "SNIb-Templates"])


def test_truth_columns_are_refused():
    with pytest.raises(ValueError, match="truth"):
        Prepare(points=["flux", "true_flux"])
    p = Prepare(objects=["photoz", "SIM_REDSHIFT_CMB"])
    with pytest.raises(ValueError, match="reveal"):
        p.object_columns(specz_ok=True)
    with pytest.raises(ValueError, match="spec-z"):
        Prepare(objects=["specz"]).object_columns(specz_ok=False)
    assert Prepare(objects=["specz"]).object_columns(specz_ok=True) == [
        "HOSTGAL_SPECZ",
        "HOSTGAL_SPECZ_ERR",
    ]
    assert Prepare(objects=["specz"], allow_truth=True).object_columns(specz_ok=False)


def test_export_round_trip(small, tmp_path):
    split = Split.make(small, "random", seed=0)
    prep = Prepare(
        points=["flux", "flux_err", "band", "detected", "exptime"],
        objects=["photoz", "HOSTGAL_MAG_r"],
        targets=["class", "redshift"],
        window=(-30, 100),
    )
    man = export(small, split, prep, tmp_path / "ex", **QUIET)
    assert not (tmp_path / "ex.tmp").exists()
    total = sum(man["counts"][s]["objects"] for s in ("train", "val", "test"))
    assert total + sum(man["dropped"].values()) == len(small)
    assert [b["survey"] + ":" + b["band"] for b in man["bands"]] == ["LSST:g", "LSST:r", "ZTF:r"]

    r = ExportReader(tmp_path / "ex", "train")
    assert len(r) == man["counts"]["train"]["objects"]
    o = r[0]
    t = o["points"]["time"]
    assert t.dtype == np.float32 and t.min() >= -30 and t.max() <= 100 and np.all(np.diff(t) >= 0)
    assert set(o["points"]) == {
        "time",
        "flux",
        "flux_err",
        "band",
        "detected",
        "exptime",
        "exptime_mask",
    }
    assert o["features"].shape == (3,) and o["features_mask"].dtype == bool
    assert set(o["targets"]) == {"class", "redshift"}

    # the first detection is at time 0 and the numbers match the source files
    det = o["points"]["detected"]
    assert np.isclose(t[det].min(), 0.0)
    snid, ds = o["meta"]["snid"], o["meta"]["dataset"]
    row = small.table[(small.table["DATASET"] == ds) & (small.table["SNID"] == str(snid))].iloc[0]
    assert np.isclose(o["targets"]["redshift"], row["SIM_REDSHIFT_CMB"])
    assert np.isclose(o["features"][0], row["HOSTGAL_PHOTOZ"])
    # EXPTIME exists only in the new-style dataset
    for i in range(len(r)):
        o = r[i]
        has = o["meta"]["dataset"] == "NEW_DS"
        assert o["points"]["exptime_mask"].all() == has and (
            not has or (o["points"]["exptime"] == 30).all()
        )
    # missing host magnitudes (-999) are masked
    masks = np.stack([r[i]["features_mask"] for i in range(len(r))])
    assert masks[:, 0].all() and 0 < (~masks[:, 2]).sum() < len(r)
    # scaling numbers come from training objects only
    assert man["scaling"]["points"]["flux"]["count"] == man["counts"]["train"]["points"]

    # same settings -> same files
    export(small, split, prep, tmp_path / "ex2", **QUIET)
    m2 = json.loads((tmp_path / "ex2" / "manifest.json").read_text())
    assert [s["sha256"] for s in m2["shards"]] == [s["sha256"] for s in man["shards"]]


def test_no_overwrite_and_shards(small, tmp_path):
    split = Split.make(small, "random", seed=0)
    export(small, split, Prepare(window=None), tmp_path / "ex", shard_points=5000, **QUIET)
    with pytest.raises(FileExistsError):
        export(small, split, Prepare(window=None), tmp_path / "ex", **QUIET)
    man = json.loads((tmp_path / "ex" / "manifest.json").read_text())
    assert sum(s["split"] == "train" for s in man["shards"]) > 1
    r = ExportReader(tmp_path / "ex", "train")
    assert len(r) == len(r.lengths()) and r.lengths().sum() == man["counts"]["train"]["points"]
    keys = [(r[i]["meta"]["dataset"], r[i]["meta"]["snid"]) for i in range(len(r))]
    assert len(set(keys)) == len(keys)
    assert (r.column("target.class") >= 0).all()
    export(
        small, split, Prepare(window=None, max_points=20), tmp_path / "ex", overwrite=True, **QUIET
    )
    assert ExportReader(tmp_path / "ex", "train").lengths().max() == 20


@pytest.mark.parametrize("shorten", ["even", "first", "last", "random", "brightest"])
def test_shorten(small, tmp_path, shorten):
    split = Split.make(small, "random", seed=0)
    export(
        small,
        split,
        Prepare(window=None, max_points=15, shorten=shorten, points=["flux", "flux_err"]),
        tmp_path / "ex",
        **QUIET,
    )
    r = ExportReader(tmp_path / "ex", "train")
    for i in range(5):
        t = r[i]["points"]["time"]
        assert len(t) == 15 and np.all(np.diff(t) >= 0)


def test_anchor_choices_and_dropping(small, tmp_path):
    split = Split.make(small, "random", seed=0)
    man = export(
        small, split, Prepare(anchor="trigger", surveys=["LSST"]), tmp_path / "a", **QUIET
    )
    assert [b["survey"] for b in man["bands"]] == ["LSST", "LSST"]
    man = export(small, split, Prepare(min_snr=1e6), tmp_path / "b", **QUIET)
    assert man["dropped"]["no points"] == len(small)


def test_shortcut_check_finds_a_length_shortcut(cat, tmp_path):
    split = Split.make(cat, "random", seed=0)
    # all made-up light curves have the same cadence and span: no shortcut in the whole light curve
    export(
        cat,
        split,
        Prepare(window=None, points=["flux", "band"], classes="model"),
        tmp_path / "whole",
        **QUIET,
    )
    whole = shortcut_check(tmp_path / "whole", limit=1500)
    # keeping only detections makes length follow the light-curve width, which differs by model: a
    # shortcut
    export(
        cat,
        split,
        Prepare(window=None, min_snr=5, points=["flux", "band"], classes="model"),
        tmp_path / "det",
        **QUIET,
    )
    det = shortcut_check(tmp_path / "det", limit=1500)
    assert whole["length+span"] < whole["chance"] + 0.15
    assert det["length+span"] > det["chance"] + 0.2


def test_scaling_stats_stay_fast():
    """The running statistics once re-counted their whole sample on every call (hours on TRAIN_03),
    and their percentiles leaned towards the last values added. Values arrive in increasing order
    here, so a lean shows."""
    import time

    from elynx_data.export import _Stats

    st, t = _Stats(seed=0, keep=2000), time.time()
    for k in range(50_000):
        st.add([float(k)])
    assert time.time() - t < 10
    r = st.result()
    assert r["count"] == 50_000 and abs(r["mean"] - 24_999.5) < 1e-6
    assert 23_000 < r["percentiles"]["50"] < 27_000
    assert r["percentiles"]["1"] < 1_500 and r["percentiles"]["99"] > 48_500
    assert abs(r["std"] - np.std(np.arange(50_000))) < 1e-3
    big = _Stats(seed=1)  # MJD-sized values: the std must not be lost to rounding
    big.add(60_000.0 + np.arange(10) * 0.1)
    assert abs(big.result()["std"] - np.std(np.arange(10) * 0.1)) < 1e-9
