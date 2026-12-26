"""Benchmark tools (T0, issue #80): ELAsTiCC conversion, class map, features, config, report."""

import gzip
import io
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table

from elynx_data.benchmarks import elasticc
from elynx_data.benchmarks.classes import BenchClassMap
from elynx_data.benchmarks.config import load_config
from elynx_data.benchmarks.features import BANDS, features, object_features
from elynx_data.benchmarks.report import Report
from elynx_data.benchmarks.run_features import subsample
from elynx_data.catalog import Catalog


def _snana_pair():
    """Two objects in SNANA layout: PHOT with a separator row (MJD -777) between them."""
    head = pd.DataFrame(
        {"SNID": [b"101", b"7"], "PTROBS_MIN": [1, 5], "PTROBS_MAX": [3, 6], "NOBS": [3, 2],
         "SIM_REDSHIFT_CMB": [0.1, 0.5]}
    )  # fmt: skip
    phot = pd.DataFrame(
        {
            "MJD": [60000.0, 60001.0, 60002.0, -777.0, 60010.0, 60011.0],
            "BAND": [b"g", b"r", b"Y", b"-", b"i", b"z"],
            "PHOTFLAG": [4096, 0, 4096, 0, 0, 4096],
            "FLUXCAL": [10.0, 20.0, 30.0, 0.0, 5.0, 6.0],
            "FLUXCALERR": [1.0, 1.0, 1.0, 0.0, 1.0, 1.0],
            "CCDNUM": [-9] * 6,
        }
    )
    return head, phot


def _fits_bytes(df: pd.DataFrame) -> bytes:
    buf = io.BytesIO()
    Table.from_pandas(df).write(buf, format="fits")
    return gzip.compress(buf.getvalue())


def test_convert_chunk_drops_separators_and_sets_pointers():
    head, phot = _snana_pair()
    h, p = elasticc.convert_chunk(
        elasticc._read_fits(_fits_bytes(head)), elasticc._read_fits(_fits_bytes(phot)), "TDE"
    )
    assert h["SNID"].tolist() == ["TDE:101", "TDE:7"]
    assert h["SNID_ELASTICC"].tolist() == ["101", "7"]
    assert p["SNID"].tolist() == ["TDE:101"] * 3 + ["TDE:7"] * 2
    assert (p["MJD"] > 0).all()
    assert p["BAND"].tolist() == ["g", "r", "y", "i", "z"]
    assert (p["SURVEY"] == "LSST").all()
    assert "CCDNUM" not in p
    assert h["PTROBS_MIN"].tolist() == [1, 4] and h["PTROBS_MAX"].tolist() == [3, 5]
    for _, r in h.iterrows():  # the new pointers select each object's own rows
        rows = p.iloc[r["PTROBS_MIN"] - 1 : r["PTROBS_MAX"]]
        assert (rows["SNID"] == r["SNID"]).all()


def test_convert_from_tar_round_trip(tmp_path):
    import tarfile

    head, phot = _snana_pair()
    tar_path = tmp_path / "t.tar"
    with tarfile.open(tar_path, "w") as tar:
        for kind, df in (("PHOT", phot), ("HEAD", head)):  # PHOT first: pairing must not care
            raw = _fits_bytes(df)
            info = tarfile.TarInfo(
                f"ELASTICC_TRAIN_TDE/ELASTICC_TRAIN_NONIaMODEL0-0001_{kind}.FITS.gz"
            )
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    out = tmp_path / "out"
    assert elasticc.class_names(tar_path) == ["TDE"]
    done = elasticc.convert(tar_path, out)
    assert done == {"TDE": {"objects": 2, "points": 5, "chunks": 1}}
    assert elasticc.convert(tar_path, out) == {}  # resumed: nothing left to do
    cat = Catalog.open(out)
    assert cat.counts().to_dict() == {"TDE": 2}
    p = pd.read_parquet(
        out / "ELASTICC_TRAIN_TDE/parquet/ELASTICC_TRAIN_NONIaMODEL0-0001_PHOT.parquet"
    )
    # features from the converted Parquet equal those from the original rows
    orig = phot[phot["MJD"] > 0].assign(
        SNID=["TDE:101"] * 3 + ["TDE:7"] * 2, BAND=["g", "r", "y", "i", "z"], SURVEY="LSST"
    )
    pd.testing.assert_frame_equal(features(p), features(orig))


def _triangle(t_peak=10.0, rise=8.0, decline=20.0, peak=100.0):
    t = np.arange(0.0, 60.0, 1.0)
    f = np.where(
        t <= t_peak,
        peak * (1 - (t_peak - t) / (2 * rise)),
        peak * (1 - (t - t_peak) / (2 * decline)),
    )
    return t, np.clip(f, 0, None)


def test_object_features_rise_decline_and_colour():
    t, f = _triangle()
    mjd = np.r_[t, t] + 60000.0
    band = np.array(["g"] * len(t) + ["r"] * len(t))
    flux = np.r_[f, f / 2]  # g brighter than r by a factor 2 -> g - r = -0.753
    flag = np.where(flux > 30, 4096, 0)
    out = object_features(mjd, band, flux, np.ones_like(flux), flag)
    assert out["rise_g"] == pytest.approx(8.0)
    assert out["decline_g"] == pytest.approx(20.0)
    assert out["peak_g"] == pytest.approx(2.0)
    assert out["g_r"] == pytest.approx(-2.5 * np.log10(2))
    assert np.isnan(out["peak_u"]) and out["npts_u"] == 0
    first_det = t[f > 30].min()
    assert out["tpeak_g"] == pytest.approx(10.0 - first_det)
    assert set(f"peak_{b}" for b in BANDS) <= set(out)


def test_features_keeps_one_survey():
    t, f = _triangle()
    df = pd.DataFrame({"SNID": "1", "MJD": t, "BAND": "g", "FLUXCAL": f, "FLUXCALERR": 1.0,
                       "PHOTFLAG": 4096, "SURVEY": "LSST"})  # fmt: skip
    other = df.assign(SURVEY="ZTF", FLUXCAL=df["FLUXCAL"] * 10)
    a = features(pd.concat([df, other]))
    b = features(df)
    pd.testing.assert_frame_equal(a, b)


def test_class_map_covers_elasticc():
    cmap = BenchClassMap.load()
    shared_e = set(cmap.elasticc_to_elynx())
    assert len(shared_e) == 22 and len(cmap.open_set) == 10
    assert not shared_e & set(cmap.open_set)
    for side in ("elynx", "elasticc"):
        g = cmap.group_of(side)
        names = [c for m in cmap.groups.values() for c in m[side]]
        assert len(names) == len(set(names))  # each class in one group only
        if side == "elasticc":
            assert set(g) == shared_e
        else:
            assert set(cmap.shared) <= set(g)


def test_config_expands_and_overrides(monkeypatch, tmp_path):
    monkeypatch.setenv("ELYNX_OUTPUT_DIR", str(tmp_path))
    monkeypatch.setenv("ELYNX_DATA_DIR", str(tmp_path / "d"))
    cfg = load_config(name="x")
    assert cfg["train"] == str(tmp_path / "ELYNX_TRAIN_03_dev")
    assert cfg["run_dir"] == str(tmp_path / "benchmarks" / "x")
    monkeypatch.delenv("ELYNX_DATA_DIR")
    with pytest.raises(ValueError, match="unset environment variable"):
        load_config()


def test_subsample_is_reproducible():
    t = pd.DataFrame(
        {"DATASET": "D", "MODEL": ["A"] * 10 + ["B"] * 3, "SNID": [str(i) for i in range(13)]}
    )
    cat = Catalog(t, {"D": ["SNID"]}, {"D": "."})
    a, b = subsample(cat, 4, 0), subsample(cat, 4, 0)
    pd.testing.assert_frame_equal(a, b)
    assert a.groupby("MODEL").size().to_dict() == {"A": 4, "B": 3}
    assert not subsample(cat, 4, 1).equals(a)


def test_report_writes_markdown_and_json(tmp_path):
    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "A_DATASET.json").write_text(json.dumps({"genversion": "G"}))
    r = Report(tmp_path / "rep", "Title", {"train": str(tmp_path / "ds"), "tests": {}})
    r.section("S", "text")
    r.table(pd.DataFrame({"x": [1.23456]}, index=pd.Index(["a"], name="k")))
    r.add_numbers("auc", {"a": 0.5})
    md = r.write().read_text()
    assert "# Title" in md and "| k | x |" in md and "| a | 1.23 |" in md and "G (" in md
    res = json.loads((tmp_path / "rep" / "results.json").read_text())
    assert res["results"] == {"auc": {"a": 0.5}}
    assert res["provenance"]["datasets"]["train"]["genversion"] == "G"


def test_compare_samples_scales_and_ranks():
    from elynx_data.benchmarks.compare import compare_samples

    rng = np.random.default_rng(0)
    a = rng.normal(0, 1, 4000)
    same = compare_samples(a, rng.normal(0, 1, 4000))
    shifted = compare_samples(a, rng.normal(1, 1, 4000))
    assert same["dist"] < 0.05 and same["ks"] < 0.05
    # a shift by one sigma: Wasserstein = 1, pooled 16-84% range about 2.3 sigma
    assert shifted["dist"] == pytest.approx(1 / 2.3, rel=0.1)
    # units do not matter
    assert compare_samples(a * 100, rng.normal(1, 1, 4000) * 100)["dist"] == pytest.approx(
        shifted["dist"], rel=0.1
    )
    few = compare_samples(a[:5], a[:5])
    assert np.isnan(few["dist"]) and few["n_a"] == 5


def test_compare_samples_counts_missing():
    from elynx_data.benchmarks.compare import compare_samples

    a = np.r_[np.arange(50.0), [np.nan] * 50]
    out = compare_samples(a, np.arange(100.0))
    assert out["nan_a"] == 0.5 and out["nan_b"] == 0.0 and out["n_a"] == 50


def test_derive_cleans_sentinels():
    from elynx_data.benchmarks.compare import derive

    df = pd.DataFrame({"peak_r": [2.0], "snr_r": [100.0], "HOSTGAL_MAG_r": [999.0],
                       "HOSTGAL_SNSEP": [-9.0]})  # fmt: skip
    d = derive(df)
    assert d["peakmag_r"].iloc[0] == pytest.approx(22.5)
    assert d["logsnr_r"].iloc[0] == pytest.approx(2.0)
    assert np.isnan(d["HOSTGAL_MAG_r"].iloc[0]) and np.isnan(d["HOSTGAL_SNSEP"].iloc[0])


def test_cadence_features():
    # two points per night on nights 0, 3 and 6
    mjd = 60000.2 + np.array([0, 0.03, 3, 3.03, 6, 6.03])
    out = object_features(mjd, np.array(["r"] * 6), np.ones(6) * 10, np.ones(6), np.full(6, 4096))
    assert out["samenight"] == pytest.approx(3 / 5)
    assert out["gap_night"] == pytest.approx(3.0)


def test_run_compare_writes_report(tmp_path):
    from elynx_data.benchmarks.compare import run_compare

    rng = np.random.default_rng(1)

    def side(model, n, shift):
        return pd.DataFrame({"DATASET": "D", "MODEL": model, "SNID": [str(i) for i in range(n)],
                             "GROUP": "TDE", "SHARED": "TDE" if model == "TDE" else "",
                             "SIM_REDSHIFT_CMB": rng.normal(0.5 + shift, 0.1, n),
                             "ndet": rng.poisson(5, n).astype(float),
                             "peak_r": rng.normal(2 + shift, 0.2, n)})  # fmt: skip

    side("TDE", 200, 0.0).to_parquet(tmp_path / "a.parquet")
    side("TDE", 300, 0.3).assign(SHARED="").to_parquet(tmp_path / "b.parquet")
    cfg = {"run_dir": str(tmp_path / "run"), "class_map": None}
    path = run_compare(
        cfg, {"elynx": str(tmp_path / "a.parquet"), "elasticc": str(tmp_path / "b.parquet")}
    )
    md = path.read_text()
    assert "## TDE" in md and "figures/class_TDE.png" in md
    res = json.loads((tmp_path / "run" / "T1" / "results.json").read_text())["results"]
    z = [r for r in res["by_class"] if r["quantity"] == "SIM_REDSHIFT_CMB"][0]
    assert z["n_a"] == 200 and z["n_b"] == 300 and z["dist"] > 0.5


def test_max_days_cuts_after_first_detection():
    t = np.arange(0.0, 60.0, 2.0)
    mjd = 60000.0 + t
    flag = np.where(t >= 10, 4096, 0)  # first detection at t = 10
    out_all = object_features(mjd, np.array(["r"] * len(t)), t + 1, np.ones_like(t), flag)
    out_30 = object_features(
        mjd, np.array(["r"] * len(t)), t + 1, np.ones_like(t), flag, max_days=30
    )
    assert out_30["npts_r"] == np.sum(t <= 40) and out_all["npts_r"] == len(t)
    assert out_30["duration"] == pytest.approx(30.0)


def test_classify_split_scores_and_labels():
    from elynx_data.benchmarks.classify import labels, scores, split

    y = pd.Series(["A"] * 50 + ["B"] * 10)
    m = split(y, 0.2, 0)
    assert m[:50].sum() == 10 and m[50:].sum() == 2
    assert (split(y, 0.2, 0) == m).all()
    s = scores(np.array(["A"] * 4 + ["B"] * 2), np.array(["A"] * 4 + ["A", "B"]), {"A": 1, "B": 3})
    assert s["balanced_accuracy"] == pytest.approx(0.75)
    # weights: A total 1, B total 3 -> (1*1 + 3*0.5) / 4
    assert s["rate_weighted_accuracy"] == pytest.approx(2.5 / 4)
    cmap = BenchClassMap.load()
    df = pd.DataFrame({"MODEL": ["SLSN-I+host", "AGN", "TDE"], "GROUP": ["SLSN", "", "TDE"],
                       "SHARED": ["", "", "TDE"]})  # fmt: skip
    assert labels(df, "elasticc", "fine", cmap).tolist() == ["SLSN-I", "", "TDE"]
    assert labels(df.assign(GROUP=["SLSN", "Fast", "TDE"]), "elynx", "broad", cmap).tolist() == [
        "SLSN",
        "",
        "TDE",
    ]  # Fast has no ELAsTiCC members


def test_model_transfer_folds_and_families():
    from elynx_data.benchmarks.model_transfer import family_of, folds

    groups = {"A1": "A", "A2": "A", "A3": "A", "B1": "B", "C1": "C", "C2": "C"}
    fams = {"F": ["A1", "A2", "C1", "C2"]}
    fd = folds(groups, fams, ["model", "family"])
    names = {(f["unit"], f["group"], f["name"]) for f in fd}
    # every model of A and C is held out once; B has one model: no fold
    assert {n for u, g, n in names if u == "model"} == {"A1", "A2", "A3", "C1", "C2"}
    # family F covers 2 of A's 3 models: a fold; it is all of C: no fold (never a whole class)
    assert {(g, n) for u, g, n in names if u == "family"} == {("A", "F")}
    assert [f["held"] for f in fd if f["unit"] == "family"] == [["A1", "A2"]]
    assert folds(groups, fams, ["model"]) == [f for f in fd if f["unit"] == "model"]
    assert family_of(["A1", "B1"], fams) == {"A1": "F", "B1": "B1"}
    with pytest.raises(ValueError):
        family_of(["A1"], {"F": ["A1"], "G": ["A1"]})


def test_run_model_transfer_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    from elynx_data.benchmarks.model_transfer import run_model_transfer

    rng = np.random.default_rng(2)

    def side(models, n=150):
        parts = []
        for model, mu, shared in models:
            parts.append(pd.DataFrame({"DATASET": "D", "MODEL": model,
                                       "SNID": [f"{model}{i}" for i in range(n)], "SHARED": shared,
                                       "rise_r": rng.normal(mu, 0.5, n),
                                       "decline_r": rng.normal(mu, 0.5, n)}))  # fmt: skip
        return pd.concat(parts, ignore_index=True)

    # SN Ia: SALT2, SALT3 and Hsiao alike; SN II: two models, Templates far away and close to TDE
    ely = [("SNIa-SALT2", 0, "SNIa-SALT2"), ("SNIa-SALT3", 0.2, ""), ("SNIa-Hsiao", 0.1, ""),
           ("SNII-NMF", 5, "SNII-NMF"), ("SNII-Templates", 13, "SNII-Templates"),
           ("TDE", 15, "TDE")]  # fmt: skip
    ela = [("SNIa-SALT2", 0, "SNIa-SALT2"), ("SNII-NMF", 5, "SNII-NMF"),
           ("SNII-Templates", 13, "SNII-Templates"), ("TDE", 15, "TDE")]  # fmt: skip
    side(ely).to_parquet(tmp_path / "a.parquet")
    side(ela).to_parquet(tmp_path / "b.parquet")
    paths = {"elynx": str(tmp_path / "a.parquet"), "elasticc": str(tmp_path / "b.parquet")}
    cfg = {"run_dir": str(tmp_path / "run"), "class_map": None,
           "model_transfer": {"models": ["rf"], "seeds": [0], "jobs": 1,
                              "families": {"SALT": ["SNIa-SALT2", "SNIa-SALT3"]}}}  # fmt: skip
    path = run_model_transfer(cfg, paths)
    assert "Mean drop per broad class" in path.read_text()
    res = json.loads((tmp_path / "run" / "T10" / "results.json").read_text())["results"]
    rows = {(r["setting"], r["unit"], r["held_out"]): r for r in res["folds"]}
    # within elynx: the SALT family fold exists; SN Ia models resemble each other -> small drop
    assert ("elynx", "family", "SALT") in rows
    assert rows[("elynx", "model", "SNIa-SALT3")]["recall_out"] > 0.8
    # SN II's two models are far apart: leaving one out sends it elsewhere -> large drop
    assert rows[("elynx", "model", "SNII-Templates")]["drop"] > 0.5
    assert rows[("elynx", "model", "SNII-Templates")]["recall_in"] > 0.9
    # within ELAsTiCC only SN II has two models; cross tests ELAsTiCC's objects of shared models
    assert {k[2] for k in rows if k[0] == "elasticc"} == {"SNII-NMF", "SNII-Templates"}
    assert ("cross", "model", "SNIa-SALT2") in rows and (
        "cross",
        "model",
        "SNIa-SALT3",
    ) not in rows
    assert rows[("cross", "model", "SNIa-SALT2")]["n_held"] == 150


def test_run_classify_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    from elynx_data.benchmarks.classify import run_classify

    rng = np.random.default_rng(0)

    def side(n, shift):
        parts = []
        for cls, mu in (("TDE", 0.0), ("KN_K17", 3.0)):
            snid = [f"{cls}{i}" for i in range(n)]
            parts.append(pd.DataFrame({"DATASET": "D", "MODEL": cls, "SNID": snid,
                                       "GROUP": "TDE" if cls == "TDE" else "KN", "SHARED": cls,
                                       "rise_r": rng.normal(mu + shift, 1, n),
                                       "decline_r": rng.normal(mu, 1, n)}))  # fmt: skip
        return pd.concat(parts, ignore_index=True)

    side(100, 0).to_parquet(tmp_path / "a.parquet")
    side(100, 0.2).assign(SHARED="").to_parquet(tmp_path / "b.parquet")
    cc = {"models": ["rf"], "seeds": [0], "host_features": False, "jobs": 1}
    cfg = {"run_dir": str(tmp_path / "run"), "class_map": None, "classify": cc}
    path = run_classify(
        cfg, {"elynx": str(tmp_path / "a.parquet"), "elasticc": str(tmp_path / "b.parquet")}
    )
    res = json.loads((tmp_path / "run" / "T3" / "results.json").read_text())["results"]
    g = [r for r in res["gap_closed"] if r["level"] == "fine"][0]
    assert g["upper"] > 0.9 and g["transfer"] > 0.8 and 0.5 < g["gap_closed"] <= 1.2
    assert "Confusion matrix" in path.read_text()
    # #148 part 2: confusion counts, ROC curves, per-object results
    cm = [r for r in res["confusion"] if r["level"] == "fine" and r["run"] == "upper"]
    assert sum(r["n"] for r in cm) == 40  # 20% of 2 x 100 ELAsTiCC objects
    assert {r["true"] for r in cm} == {"TDE", "KN_K17"}
    assert {r["run"] for r in res["roc"]} == {"transfer", "upper"}
    assert {r["class"] for r in res["roc"] if r["level"] == "fine"} == {"TDE", "KN_K17"}
    pred = pd.read_parquet(tmp_path / "run" / "T3" / "predictions.parquet")
    one = pred[(pred["level"] == "fine") & (pred["run"] == "upper") & (pred["features"] == "lc")]
    assert len(one) == 40 and one["SNID"].astype(str).str.match(r"(TDE|KN_K17)\d+").all()
    assert (one["p_max"] >= 0.5).all()  # two classes: the top probability is at least 1/2


def test_stored_confusion_roc_predictions(tmp_path):
    """The extra numbers for the dashboard's views (#148 part 2)."""
    from elynx_data.benchmarks.stored import Predictions, confusion_rows, roc_rows

    rows = confusion_rows(["a", "a", "b", "b", "b"], ["a", "b", "b", "b", "a"], {"run": "x"})
    got = {(r["true"], r["pred"]): r["n"] for r in rows}
    assert got == {("a", "a"): 1, ("a", "b"): 1, ("b", "a"): 1, ("b", "b"): 2}
    assert all(r["run"] == "x" for r in rows)

    rng = np.random.default_rng(0)
    pos = np.r_[np.ones(500, bool), np.zeros(500, bool)]
    score = rng.normal(0, 1, 1000) + pos  # separable on average
    roc = roc_rows(pos, score, {"k": 1}, points=50)
    assert 40 <= len(roc) <= 53
    assert (roc[0]["fpr"], roc[0]["tpr"]) == (0.0, 0.0)
    assert (roc[-1]["fpr"], roc[-1]["tpr"]) == (1.0, 1.0)
    fpr = [r["fpr"] for r in roc]
    assert fpr == sorted(fpr)  # thresholds go down, so rates go up
    from sklearn.metrics import roc_auc_score

    assert roc[0]["auc"] == pytest.approx(roc_auc_score(pos, score))
    assert np.trapezoid([r["tpr"] for r in roc], fpr) == pytest.approx(roc[0]["auc"], abs=0.02)
    assert roc_rows(np.ones(5, bool), np.arange(5.0), {}) == []

    pr = Predictions(tmp_path)
    ids = pd.DataFrame({"DATASET": ["D"] * 3, "MODEL": ["m1", "m2", "m2"], "SNID": [1, 2, 3]})
    pr.add({"run": "x"}, ids, ["a", "b", "b"], ["a", "a", "b"], [0.9, 0.6, 0.7])
    out = pd.read_parquet(pr.write())
    assert list(out.columns) == ["run", "DATASET", "MODEL", "SNID", "true", "pred", "p_max"]
    assert out["SNID"].astype(str).tolist() == ["1", "2", "3"]
    assert Predictions(tmp_path / "none").write() is None


def test_domain_auc_finds_the_shifted_feature():
    pytest.importorskip("sklearn")
    from elynx_data.benchmarks.domain import domain_auc

    rng = np.random.default_rng(0)
    xa = rng.normal(size=(200, 3))
    xb = rng.normal(size=(200, 3))
    same = domain_auc(xa, xb, ["a", "b", "c"], trees=50, folds=3, jobs=1)
    assert 0.35 < same["auc"] < 0.65
    xb[:, 1] += 3.0  # best possible AUC: Phi(3 / sqrt(2)) = 0.98
    diff = domain_auc(xa, xb, ["a", "b", "c"], trees=50, folds=3, jobs=1)
    assert diff["auc"] > 0.9
    assert max(diff["importance"], key=diff["importance"].get) == "b"


def test_run_domain_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    from elynx_data.benchmarks.domain import run_domain

    rng = np.random.default_rng(1)

    def side(shift):
        n = 60
        return pd.DataFrame({
            "DATASET": "D", "MODEL": ["TDE"] * n, "SNID": [f"s{i}" for i in range(n)],
            "GROUP": "TDE", "SHARED": "TDE",
            "rise_r": rng.normal(shift, 1, n), "decline_r": rng.normal(0, 1, n),
        })  # fmt: skip

    side(0).to_parquet(tmp_path / "a.parquet")
    side(3).assign(SHARED="").to_parquet(tmp_path / "b.parquet")
    dc = {"trees": 50, "folds": 3, "jobs": 1, "host_features": False}
    cfg = {"run_dir": str(tmp_path / "run"), "class_map": None, "domain": dc}
    files = {"elynx": str(tmp_path / "a.parquet"), "elasticc": str(tmp_path / "b.parquet")}
    path = run_domain(cfg, files)
    res = json.loads((tmp_path / "run" / "T2" / "results.json").read_text())["results"]
    tde = [r for r in res["by_class"] if r["class"] == "TDE"][0]
    assert tde["auc"] > 0.9 and tde["top_feature"] == "rise_r"
    assert tde["auc_without_top"] < 0.75
    assert "AUC per class" in path.read_text()


def test_regress_metrics_and_common_range():
    from elynx_data.benchmarks.regress import common_range, metrics

    z = np.array([0.1, 0.2, 0.3])
    m = metrics(z, z + 0.011 * (1 + z), "z")
    assert m["bias"] == pytest.approx(0.011) and m["nmad"] == pytest.approx(0.0, abs=1e-12)
    assert m["outliers"] == 0.0
    m = metrics(np.zeros(4), np.array([-1.0, 1.0, 2.0, 0.0]), "tpeak")
    assert m["bias"] == pytest.approx(0.5) and "outliers" not in m
    za = pd.Series([0.1, 0.5, 0.9, 0.2])
    zb = pd.Series([0.3, 0.6, 1.5, 0.25])
    ca, cb = pd.Series(["A", "A", "A", "B"]), pd.Series(["A", "A", "A", "C"])
    ka, kb = common_range(za, ca, zb, cb)
    assert ka.tolist() == [False, True, True, False]  # A: 0.3-0.9; B has no partner
    assert kb.tolist() == [True, True, False, False]


def test_elynx_peakmag_from_truegrid(tmp_path):
    from elynx_data.benchmarks.regress import elynx_peakmag

    folder = tmp_path / "DS_SNIa-SALT2" / "parquet"
    folder.mkdir(parents=True)
    flux = 10 ** (-0.4 * (np.array([22.0, 21.0, 22.0]) - 27.5))
    pd.DataFrame({
        "SNID": ["1", "1", "2"], "SURVEY": ["LSST", "ZTF", "LSST"], "BAND": ["r", "r", "r"],
        "MJD_START": [100.0, 100.0, 100.0], "MJD_STEP": [0.5, 0.5, 0.5], "NGRID": [3, 3, 3],
        "SIM_FLUXCAL_TRUE": [flux, flux * 0, flux],
    }).to_parquet(folder / "DS_SNIa-SALT2-0001_TRUEGRID.parquet")  # fmt: skip
    df = pd.DataFrame({"DATASET": "DS", "MODEL": "SNIa-SALT2", "SNID": ["1", "2"],
                       "SIM_PEAKMJD": [100.5, 200.0]})  # fmt: skip
    m = elynx_peakmag(tmp_path, df)
    assert m.iloc[0] == pytest.approx(21.0) and np.isnan(m.iloc[1])  # 2: peak outside the grid


def test_on_grid_interpolates_in_wavelength():
    from elynx_data.benchmarks.survey_transfer import on_grid, wavelength_grid

    grid = wavelength_grid(4000, 8000, 3)  # log10: 3.602, 3.752, 3.903
    piv = {"x": np.log10(4000.0), "y": np.log10(8000.0)}
    f = {"ndet": 3.0, "peak_x": 2.0, "peak_y": 4.0, "rise_x": 5.0}
    out = on_grid(f, piv, grid)
    assert out["peak_w0"] == pytest.approx(2.0) and out["peak_w2"] == pytest.approx(4.0)
    assert out["peak_w1"] == pytest.approx(3.0)  # halfway in log wavelength
    # one band only: just its nearest grid point
    assert out["rise_w0"] == 5.0 and np.isnan(out["rise_w1"]) and np.isnan(out["rise_w2"])
    assert out["ndet"] == 3.0 and np.isnan(out["duration"])


def test_object_features_any_band_names():
    t = np.arange(0.0, 20.0, 2.0)
    out = object_features(60000 + t, np.array(["b1"] * len(t)), 10 - abs(t - 10) + 1,
                          np.ones_like(t), np.full(len(t), 4096), bands=("b1",))  # fmt: skip
    assert out["ndet_b1"] == len(t) and out["tpeak_b1"] == pytest.approx(10.0)
    assert "peak_r" not in out


def test_model_transfer_nn_folds_and_scores(tmp_path, monkeypatch):
    """T10nn's wiring: family folds per side, held-out models dropped, scores per setting."""
    pytest.importorskip("torch")
    from elynx_data.benchmarks import model_transfer_nn as mt
    from elynx_data.benchmarks.classes import BenchClassMap

    cmap = BenchClassMap.load(None)
    groups = cmap.group_of("elynx")
    ia = sorted(m for m, g in groups.items() if g == "SNIa")[:3]  # one broad class, 3 models
    tde = next(m for m, g in groups.items() if g == "TDE")
    models = {"elynx": ia + [tde], "elasticc": ia[:1] + [tde]}
    monkeypatch.setattr(mt, "make_exports", lambda cfg, paths: {s: tmp_path / s for s in models})
    monkeypatch.setattr(mt, "_export_models", lambda d, side, cm: np.array(models[Path(d).name]))
    calls = []

    def fake(train_dir, side, held, tests, kind, seed, cm, sc, dev):
        calls.append((side, tuple(held)))
        out = {}
        for name, (d, _side) in tests.items():
            ms = np.repeat(models[Path(d).name], 10)
            true = np.array([groups[m] for m in ms])
            pred = np.where(np.isin(ms, held), "TDE", true)  # held-out models go to TDE
            out[name] = (true, pred, ms)
        return out

    monkeypatch.setattr(mt, "train_predict", fake)
    cfg = {"run_dir": str(tmp_path / "run"), "class_map": None,
           "model_transfer": {"families": {"F": ia[:2]}},
           "model_transfer_nn": {"settings": ["elynx", "cross"], "seeds": [0]}}  # fmt: skip
    path = mt.run_model_transfer_nn(cfg, {})
    assert path.parent.name == "T10nn"
    # elynx only (no elasticc setting): one baseline and the family fold F
    assert calls == [("elynx", ()), ("elynx", tuple(ia[:2]))]
    res = json.loads((tmp_path / "run" / "T10nn" / "results.json").read_text())["results"]
    rows = {(r["setting"], r["held_out"]): r for r in res["folds"]}
    assert rows[("elynx", "F")]["recall_in"] == 1.0 and rows[("elynx", "F")]["recall_out"] == 0.0
    assert rows[("cross", "F")]["n_held"] == 10  # ELAsTiCC has only the first of the two


def test_sequence_networks_shapes_and_padding():
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.sequence import build_network

    x = torch.randn(3, 7, 6)
    mask = torch.ones(3, 7, dtype=torch.bool)
    mask[0, 4:] = False
    for kind in ("gru", "transformer"):
        net = build_network(kind, 6, 4, 5).eval()
        out = net(x, mask, torch.randn(3, 4))
        assert out.shape == (3, 5)
        # padded points must not change the transformer's answer for that object
        if kind == "transformer":
            plain = build_network(kind, 6, 0, 5).eval()
            x2 = x.clone()
            x2[0, 4:] = 99.0
            assert torch.allclose(plain(x2, mask)[0], plain(x, mask)[0], atol=1e-5)
    with pytest.raises(ValueError):
        build_network("lstm", 6, 0, 5)


def test_t12_picture_network_and_scaling():
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.host_pictures import build_picture_network, scale_images

    x = torch.randn(4, 9, 6)
    mask = torch.ones(4, 9, dtype=torch.bool)
    img = torch.randn(4, 3, 32, 32)
    net = build_picture_network("gru", 6, 4, 3, 5).eval()
    assert net(x, mask, torch.randn(4, 4), img).shape == (4, 5)
    assert build_picture_network("gru", 6, 0, 3, 5).eval()(x, mask, None, img).shape == (4, 5)
    assert build_picture_network("gru", 6, 0, 0, 5).eval()(x, mask).shape == (4, 5)
    # scaled by each image's own noise: the same picture at 10x the noise and flux looks the same
    gen = torch.Generator().manual_seed(0)
    noise = torch.randn(2, 3, 32, 32, generator=gen)
    gal = torch.zeros(2, 3, 32, 32)
    gal[..., 12:20, 12:20] = 20.0
    a, b = scale_images(gal + noise), scale_images(10 * (gal + noise))
    assert torch.allclose(a, b, atol=1e-5)
    # a 20-sigma pixel scales to asinh(20 / 3) / 3 = 0.87; noise pixels stay small
    assert a[..., 16, 16].min() > 0.75 > 0.5 > a[..., 0, 0].abs().max()
    assert torch.equal(scale_images(torch.zeros(1, 3, 32, 32)), torch.zeros(1, 3, 32, 32))


def test_t12_report(tmp_path):
    from elynx_data.benchmarks.host_pictures import write_report

    rows = []
    for seed in (0, 1):
        for v, ba in (("lc", 0.5), ("lc+cat", 0.55), ("lc+cat+img", 0.6)):
            lab = {"level": "fine", "variant": v, "pictures": "LSST", "test": "simulated"}
            rows.append({**lab, "seed": seed, "n_test": 10, "balanced_accuracy": ba + 0.01 * seed})
        for test, ba in (("simulated", 0.58), ("legacysurveys", 0.5)):
            lab = {"level": "fine", "variant": "lc+cat+img", "pictures": "DECAM", "test": test}
            rows.append({**lab, "seed": seed, "n_test": 8, "balanced_accuracy": ba})
    cfg = {"run_dir": str(tmp_path), "host_pictures": {"survey": "LSST"}, "name": "x"}
    path = write_report(cfg, rows)
    text = Path(path).read_text()
    assert "Balanced accuracy by version" in text and "T12b" in text and "legacysurveys" in text
    res = json.loads((tmp_path / "T12" / "results.json").read_text())["results"]
    assert len(res["runs"]) == len(rows)


def test_export_snid_number():
    from elynx_data.export import _snid_number

    assert _snid_number("123", "TDE") == 123
    assert _snid_number(45, "TDE") == 45
    assert _snid_number("CART:10021643", "CART") == 10021643
    with pytest.raises(ValueError):
        _snid_number("TDE:12", "CART")


def _fake_curve(seed=0, n=60, noise=1.0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(-20, 80, n))
    band = rng.integers(0, 3, n)
    true = 100 * np.exp(-0.5 * ((t - 10 - 3 * band) / 15) ** 2) * (1 + 0.2 * band)
    e = np.full(n, noise)
    f = true + rng.normal(0, noise, n)
    return {"t": t, "f": f, "e": e, "band": band, "det": f / e > 5, "true": true, "label": 0}


def test_interpolate_hiding_rules():
    from elynx_data.benchmarks.interpolate import hidden_sets, hide

    o = _fake_curve()
    rng = np.random.default_rng(0)
    h = hide(o, "points", rng)
    assert h is not None
    # 20% of the detections and 20% of the non-detections
    assert (h & o["det"]).sum() == round(0.2 * o["det"].sum())
    assert (h & ~o["det"]).sum() == round(0.2 * (~o["det"]).sum())
    h = hide(o, "band", rng)
    assert h is not None and len(np.unique(o["band"][h])) == 1
    assert (o["band"][h][0] == o["band"]).sum() == h.sum()
    few = {k: (v[:3] if isinstance(v, np.ndarray) else v) for k, v in o.items()}
    assert hide(few, "points", rng) is None
    # the same hidden points every time
    a, b = hidden_sets([o, o], "points", 3), hidden_sets([o, o], "points", 3)
    assert all((x == y).all() for x, y in zip(a, b, strict=True))


def test_interpolate_gp_and_linear_fill_in_a_smooth_curve():
    from elynx_data.benchmarks.interpolate import (
        fit_gp,
        hidden_sets,
        predict_gp,
        predict_linear,  # fmt: skip
        score,
    )

    pivot = np.array([4800.0, 6200.0, 7500.0])
    objs = [_fake_curve(s) for s in range(6)]
    hids = hidden_sets(objs, "points", 0)
    gp, lin = [], []
    for o, h in zip(objs, hids, strict=True):
        fit = fit_gp(o, ~h, pivot)
        assert 1.0 <= fit["lt"] <= 300.0
        gp.append(predict_gp(fit, np.column_stack([o["t"][h], pivot[o["band"][h]]])))
        lin.append(predict_linear(o, h, pivot))
    s_gp, s_lin = score(objs, hids, gp).iloc[0], score(objs, hids, lin).iloc[0]
    n_det = sum(int((h & o["det"]).sum()) for o, h in zip(objs, hids, strict=True))
    assert s_gp["n_points"] == n_det
    assert score(objs, hids, gp, points="all").iloc[0]["n_points"] == sum(
        int(h.sum()) for h in hids
    )
    # the GP's errors are about right and it is close to the truth
    assert 0.4 < s_gp["cover68"] <= 1.0 and s_gp["truth_abs_err"] < 10
    assert s_gp["nll"] < s_lin["nll"] + 5
    # perfect predictions with tiny errors give z = noise / error
    perfect = [(o["f"][h], np.full(int(h.sum()), 1e-9)) for o, h in zip(objs, hids, strict=True)]
    s = score(objs, hids, perfect).iloc[0]
    assert s["abs_err"] == 0 and s["cover68"] == 1.0


def test_interpolate_neural_process_shapes_padding_and_training():
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.interpolate import (
        _np_bands,
        build_np,
        hidden_sets,
        predict_np,  # fmt: skip
        score,
        train_np,
    )

    net = build_np(2).eval()
    ctx, cm, q = torch.randn(2, 9, 6), torch.ones(2, 9, dtype=torch.bool), torch.randn(2, 4, 3)
    cm[0, 5:] = False
    mu, logs = net(ctx, cm, q)
    assert mu.shape == (2, 4) and logs.shape == (2, 4)
    ctx2 = ctx.clone()
    ctx2[0, 5:] = 50.0  # padded context points must not matter
    assert torch.allclose(net(ctx2, cm, q)[0][0], mu[0], atol=1e-5)
    bf = _np_bands((np.array([4800.0, 6200.0, 7500.0]), np.array([0.2, 0.2, 0.2])))
    objs = [_fake_curve(s) for s in range(40)]
    sc = {"epochs": 2, "patience": 2, "batch_size": 16}
    net = train_np(objs[:30], objs[30:], bf, 0, sc, torch.device("cpu"))
    hids = hidden_sets(objs[30:], "band", 0)
    pred = predict_np(net, objs[30:], hids, bf, torch.device("cpu"))
    s = score(objs[30:], hids, pred).iloc[0]
    assert s["n_points"] > 0 and np.isfinite(s["nll"])


def test_forecast_cuts_and_baselines():
    from elynx_data.benchmarks.forecast import (
        forecast_sets,
        predict_simple,
        run_gp_forecast,
        score_forecasts,
    )

    pivot = np.array([4800.0, 6200.0, 7500.0])
    objs = [_fake_curve(s) for s in range(6)]
    for o in objs:  # times from the first detection, as in the exports
        o["t"] = o["t"] - o["t"][o["det"]][0]
    sets = forecast_sets(objs, 10.0)
    for o, s in zip(objs, sets, strict=True):
        assert s is not None
        vis, tgt = s
        assert (o["t"][vis] <= 10).all() and (o["t"][tgt] > 10).all()
        assert (o["t"][tgt] <= 40).all()
    # targets include non-detections (a fading source)
    late = forecast_sets(objs, 40.0)
    assert any(s is not None and (~o["det"][s[1]]).any() for o, s in zip(objs, late, strict=True))
    # nothing to forecast after the end of the curve
    assert all(s is None for s in forecast_sets(objs, 500.0))
    preds = {}
    for kind in ("last", "trend"):
        p = [predict_simple(o, s[0], s[1], pivot, kind) for o, s in zip(objs, sets, strict=True)]
        assert all(len(m) == int(s[1].sum()) and (v > 0).all()
                   for (m, v), s in zip(p, sets, strict=True))  # fmt: skip
        preds[kind] = p
    preds["gp"] = run_gp_forecast(objs, sets, pivot, None, 2)
    rows = {k: score_forecasts(objs, {10.0: (sets, p)}, None) for k, p in preds.items()}
    for r in rows.values():
        assert {x["cut"] for x in r} == {"10", "all"}
        assert {x["scored"] for x in r} == {"detected", "all"}
        for pts in ("detected", "all"):
            rr = [x for x in r if x["scored"] == pts]
            tot = [x for x in rr if x["horizon"] == "all"][0]["n_points"]
            assert sum(x["n_points"] for x in rr if x["cut"] == "all") == tot
        n = {x["scored"]: x["n_points"] for x in r if x["horizon"] == "all"}
        assert n["all"] >= n["detected"]
    # the GP knows the curve fades; the last value does not
    nll = {k: [x for x in r if x["horizon"] == "all" and x["scored"] == "detected"][0]["nll"]
           for k, r in rows.items()}  # fmt: skip
    assert nll["gp"] < nll["last"]


def test_forecast_gru_shapes_padding_and_training():
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.forecast import (
        build_forecaster,
        forecast_sets,
        predict_classes,
        predict_forecast,
        train_forecaster,
    )
    from elynx_data.benchmarks.interpolate import _np_bands

    net = build_forecaster(2, 3).eval()
    x, m, q = torch.randn(2, 9, 7), torch.ones(2, 9, dtype=torch.bool), torch.randn(2, 4, 4)
    m[0, 5:] = False
    logits, mu, logs = net(x, m, q)
    assert logits.shape == (2, 3) and mu.shape == (2, 4) and logs.shape == (2, 4)
    x2 = x.clone()
    x2[0, 5:] = 50.0  # padding after the last point must not matter
    assert torch.allclose(net(x2, m, q)[0][0], logits[0], atol=1e-5)
    assert net(x, m)[1] is None
    bf = _np_bands((np.array([4800.0, 6200.0, 7500.0]), np.array([0.2, 0.2, 0.2])))
    objs = []
    for s in range(40):
        o = _fake_curve(s)
        o["t"] = o["t"] - o["t"][o["det"]][0]
        o["label"] = s % 3
        objs.append(o)
    labels = np.array([0, 1, -1])  # export class 2 is not used at this level
    sc = {"epochs": 2, "patience": 2, "batch_size": 16}
    for mode in ("cut", "full"):
        net = train_forecaster(objs[:30], objs[30:], labels, 2, bf, mode, 0, sc,
                               torch.device("cpu"))  # fmt: skip
        y, p = predict_classes(net, objs[30:], labels, 5.0, bf, torch.device("cpu"))
        assert len(y) == sum(labels[o["label"]] >= 0 for o in objs[30:]) and set(p) <= {0, 1}
    sets = forecast_sets(objs[30:], 5.0)
    pred = predict_forecast(net, objs[30:], sets, 5.0, labels, bf, torch.device("cpu"))
    for s, pr in zip(sets, pred, strict=True):
        assert (s is None) == (pr is None)
        if pr is not None:
            assert len(pr[0]) == int(s[1].sum()) and (pr[1] > 0).all()


def test_neural_calibration_and_nll():
    """Calibration of honest widths is near ideal; the loss skips missing targets."""
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.neural import calibration, gaussian_nll

    rng = np.random.default_rng(0)
    true = rng.normal(0, 2.0, 20000)
    c = calibration(true, np.zeros_like(true), np.full_like(true, 2.0), 2.0)
    assert abs(c["cover68"] - 0.683) < 0.01 and abs(c["cover95"] - 0.95) < 0.01
    assert abs(c["pull_nmad"] - 1.0) < 0.03
    small = calibration(true, np.zeros_like(true), np.full_like(true, 0.5), 2.0)
    assert small["cover68"] < 0.3 and small["pull_nmad"] > 3 and small["nll"] > c["nll"]
    y = torch.tensor([[0.0, float("nan")], [1.0, 2.0]])
    ok = torch.isfinite(y)
    out = torch.zeros(2, 4)  # means 0, log widths 0
    assert torch.isclose(gaussian_nll(out, y, ok), torch.tensor((0 + 0.5 + 2.0) / 3))


def test_neural_one_survey_view():
    """Each object is shown through one survey that detected it, timed from its first detection."""
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.neural import one_survey

    # object 0: survey 0 at t=0..2 (detected from t=1), survey 1 at t=5,6 (detected)
    # object 1: survey 1 only, no detections -> dropped
    b = {
        "time": torch.tensor([[0.0, 1.0, 2.0, 5.0, 6.0], [3.0, 4.0, 0.0, 0.0, 0.0]]),
        "flux": torch.arange(10.0).reshape(2, 5),
        "flux_err": torch.ones(2, 5),
        "band": torch.tensor([[0, 0, 1, 2, 2], [2, 2, 0, 0, 0]]),
        "detected": torch.tensor([[0, 1, 1, 1, 1], [0, 0, 0, 0, 0]]),
        "survey": torch.tensor([[0, 0, 0, 1, 1], [1, 1, 0, 0, 0]]),
        "mask": torch.tensor([[1, 1, 1, 1, 1], [1, 1, 0, 0, 0]]).bool(),
        "class": torch.tensor([3, 4]),
        "index": torch.tensor([10, 11]),
    }
    only0 = torch.tensor([True, False])
    out, kept = one_survey(b, only0, None, 400, random=False)
    assert kept.tolist() == [True, False]
    assert out["time"][0].tolist() == [-1.0, 0.0, 1.0] and out["mask"].all()
    assert out["flux"][0].tolist() == [0.0, 1.0, 2.0] and out["index"].tolist() == [10]
    only1 = torch.tensor([False, True])
    out, _ = one_survey(b, only1, None, 400, random=False)
    assert out["time"][0].tolist() == [0.0, 1.0] and out["flux"][0].tolist() == [3.0, 4.0]
    gen = torch.Generator().manual_seed(0)
    seen = set()
    for _ in range(40):
        out, _ = one_survey(b, torch.tensor([True, True]), gen, 400)
        seen.add(int(out["mask"][0].sum()))
    assert seen == {3, 2}  # both surveys get drawn
    out, _ = one_survey(b, only0, None, 2, random=False)  # thinned evenly to at most 2 points
    assert int(out["mask"][0].sum()) == 2 and out["flux"][0].tolist() == [0.0, 2.0]
    assert one_survey(b, torch.tensor([False, False]), None, 400, random=False) is None


def test_openset_metrics_and_entropy():
    pytest.importorskip("sklearn")
    from elynx_data.benchmarks.openset import entropy, openset_metrics

    unknown = np.array([False] * 100 + [True] * 20)
    perfect = np.r_[np.linspace(0, 1, 100), np.linspace(2, 3, 20)]
    m = openset_metrics(perfect, unknown, 0.95)
    assert m["auc"] == pytest.approx(1.0) and m["caught"] == pytest.approx(1.0)
    assert m["n_known"] == 100 and m["n_unknown"] == 20
    # a score that ignores the label is no better than chance
    rng = np.random.default_rng(0)
    m = openset_metrics(rng.uniform(size=20000), rng.uniform(size=20000) < 0.3, 0.95)
    assert abs(m["auc"] - 0.5) < 0.02 and abs(m["caught"] - 0.05) < 0.01
    assert np.isnan(openset_metrics(perfect[:100], unknown[:100])["auc"])  # no unknowns
    assert entropy(np.array([[1.0, 0.0], [0.5, 0.5]])) == pytest.approx([0.0, np.log(2)], abs=1e-9)


def test_run_openset_end_to_end(tmp_path):
    pytest.importorskip("sklearn")
    from elynx_data.benchmarks.classify import model_path, run_classify
    from elynx_data.benchmarks.openset import run_openset

    rng = np.random.default_rng(1)

    def side(n, classes, shared):
        parts = []
        for cls, mu in classes:
            parts.append(pd.DataFrame({"DATASET": "D", "MODEL": cls,
                                       "SNID": [f"{cls}{i}" for i in range(n)],
                                       "GROUP": "TDE" if cls == "TDE" else "KN",
                                       "SHARED": cls if shared and cls != "AGN" else "",
                                       "rise_r": rng.normal(mu, 1, n),
                                       "decline_r": rng.normal(mu, 1, n)}))  # fmt: skip
        return pd.concat(parts, ignore_index=True)

    known = [("TDE", 0.0), ("KN_K17", 3.0)]
    side(150, known, True).to_parquet(tmp_path / "a.parquet")
    side(150, known + [("AGN", 12.0)], True).to_parquet(tmp_path / "b.parquet")
    paths = {"elynx": str(tmp_path / "a.parquet"), "elasticc": str(tmp_path / "b.parquet")}
    cfg = {"run_dir": str(tmp_path / "run"), "class_map": None,
           "classify": {"models": ["rf"], "seeds": [0], "host_features": False, "jobs": 1},
           "openset": {"trees": 50, "jobs": 1}}  # fmt: skip
    with pytest.raises(FileNotFoundError):  # T3's models are needed first
        run_openset(cfg, paths)
    run_classify(cfg, paths)
    assert model_path(tmp_path / "run" / "T3" / "models", "all", "fine", "lc", "rf").exists()
    path = run_openset(cfg, paths)
    assert "Per unknown class" in path.read_text() and "No saved T4 networks" in path.read_text()
    res = json.loads((tmp_path / "run" / "T9" / "results.json").read_text())["results"]
    by = {(r["source"], r["level"], r["score"]): r for r in res["summary"]}
    # AGN sits far from both known classes: the isolation forest catches it
    assert by[("isolation forest", "", "isolation score")]["auc"] > 0.95
    assert by[("isolation forest", "", "isolation score")]["n_unknown"] == 150
    assert {r["class"] for r in res["per_class"]} == {"AGN"}
    roc = [r for r in res["roc"] if r["source"] == "isolation forest"]
    assert roc and roc[0]["auc"] == pytest.approx(
        by[("isolation forest", "", "isolation score")]["auc"]
    )
    cm = res["confusion"]
    assert cm and {r["true"] for r in cm} == {"AGN"} and "score" not in cm[0]
    # each classifier is counted once: its 150 unknown objects
    per = pd.DataFrame(cm).groupby(["level", "features", "model"])["n"].sum()
    assert (per == 150).all()


def test_network_embed_feeds_the_head_and_saves(tmp_path):
    torch = pytest.importorskip("torch")
    from elynx_data.benchmarks.sequence import build_network, network_path

    x, mask = torch.randn(4, 9, 6), torch.ones(4, 9, dtype=torch.bool)
    mask[1, 5:] = False
    for kind in ("gru", "transformer"):
        net = build_network(kind, 6, 4, 3).eval()
        obj = torch.randn(4, 4)
        z = net.embed(x, mask, obj)
        assert z.shape == (4, 64 * 3)
        assert torch.allclose(net.head(z), net(x, mask, obj))
    p = network_path(tmp_path, "fine", "gru", True)
    assert p.name == "fine_gru_lc+photoz.pt"


def test_survey_model_transfer_effects():
    from elynx_data.benchmarks.survey_model_transfer import effects

    e = effects({"ref": 0.9, "t10": 0.7, "t8": 0.8, "t11": 0.4})
    assert e["drop_t10"] == pytest.approx(0.2) and e["drop_t8"] == pytest.approx(0.1)
    assert e["drop_t11"] == pytest.approx(0.5) and e["interaction"] == pytest.approx(0.2)


T11_MODELS = {"m1": "G1", "m2": "G1", "m3": "G1", "m4": "G2", "m5": "G2"}


def _t11_features(rng):
    """A made-up T8 feature table: G1 and G2 separable; survey Y sees only 5 objects per model."""
    rows = []
    for m, g in T11_MODELS.items():
        for i in range(60):
            for s in ("LSST", "X", "MU001", "MU002") + (("Y",) if i < 5 else ()):
                f = {f"peak_w{k}": (1.0 if g == "G1" else -1.0) + rng.normal(0, 0.5)
                     for k in range(3)}  # fmt: skip
                rows.append({"MODEL": m, "SNID": str(i), "SURVEY": s, "GROUP": g,
                             "SIM_REDSHIFT_CMB": 0.1, "ndet": 5, **f})  # fmt: skip
    return pd.DataFrame(rows)


def test_run_survey_model_transfer_end_to_end(tmp_path):
    """T11 on a made-up feature table: cells, effects, shared fits and skipped small cells."""
    import json

    from elynx_data.benchmarks.survey_model_transfer import run_survey_model_transfer

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _t11_features(np.random.default_rng(0)).to_parquet(run_dir / "survey_features.parquet")
    cfg = {"run_dir": str(run_dir), "class_map": None,
           "surveys": {"held_out": ["X", "Y"]},
           "model_transfer": {"families": {"F": ["m1", "m2"]}},
           "survey_model_transfer": {"seeds": [0], "rounds": 20, "jobs": 1,
                                     "min_test": 20}}  # fmt: skip
    path = run_survey_model_transfer(cfg)
    res = json.loads((path.parent / "results.json").read_text())["results"]
    cells = res["cells"]
    assert [(c["held_out"], c["family"]) for c in cells] == [("X", "F")]
    c = cells[0]
    assert c["n_test"] == 24  # 20% of 60 objects of each of the family's two models, seen by X
    assert {"recall_ref", "recall_t10", "recall_t8", "recall_t11", "interaction"} <= set(c)
    assert c["interaction"] == pytest.approx(c["drop_t11"] - c["drop_t8"] - c["drop_t10"])
    assert all(0 <= c[f"false_in_{k}"] <= 1 for k in ("ref", "t10", "t8", "t11"))
    (sk,) = res["skipped"]  # Y sees only 5 objects per model: too few test objects
    assert (sk["held_out"], sk["family"]) == ("Y", "F") and sk["n_test"] < 20
    assert "Skipped cells" in path.read_text() and "| seeds |" in path.read_text()


def test_t11_tests_on_elasticc(tmp_path):
    """ELAsTiCC's objects of the family's shared models are one more test set, never trained on."""
    import json

    from elynx_data.benchmarks.survey_model_transfer import run_survey_model_transfer

    rng = np.random.default_rng(1)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    _t11_features(rng).to_parquet(run_dir / "survey_features.parquet")
    # ELAsTiCC: 30 objects of m1's twin, 10 of m4's (G2), 15 of an unshared class
    ela = []
    for model, shared, n in (("e1", "m1", 30), ("e4", "m4", 10), ("other", "", 15)):
        g = T11_MODELS.get(shared, "")
        for i in range(n):
            f = {f"peak_w{k}": (1.0 if g == "G1" else -1.0) + rng.normal(0, 0.5) for k in range(3)}
            ela.append({"MODEL": model, "SNID": f"{model}:{i}", "SURVEY": "LSST", "SHARED": shared,
                        "GROUP": g, "SIM_REDSHIFT_CMB": 0.1, "ndet": 5, **f})  # fmt: skip
    pd.DataFrame(ela).to_parquet(run_dir / "survey_features_elasticc.parquet")
    cfg = {"run_dir": str(run_dir), "class_map": None, "tests": {"elasticc": str(tmp_path)},
           "surveys": {"held_out": ["X"]},
           "model_transfer": {"families": {"F": ["m1", "m2"], "H": ["m4", "m5"]}},
           "survey_model_transfer": {"seeds": [0, 1], "rounds": 20, "jobs": 1,
                                     "min_test": 20}}  # fmt: skip
    path = run_survey_model_transfer(cfg)
    res = json.loads((path.parent / "results.json").read_text())["results"]
    e = [c for c in res["cells"] if c["held_out"] == "ELASTICC"]
    assert [(c["family"], c["seed"]) for c in e] == [("F", 0), ("F", 1)]
    assert all(c["n_test"] == 30 for c in e)  # every e1 object, in every seed (none is trained on)
    assert all(c["recall_ref"] > 0.8 and 0 <= c["false_in_t11"] <= 1 for c in e)
    assert "ELASTICC" in path.read_text()
    # G2 has one family of two models out of two: no fold (a fold never holds out a whole class)
    assert not [c for c in res["cells"] if c["family"] == "H"]

    # no ELAsTiCC dataset: the test is skipped
    cfg["tests"] = {"elasticc": str(tmp_path / "missing")}
    path = run_survey_model_transfer(cfg)
    res = json.loads((path.parent / "results.json").read_text())["results"]
    assert {c["held_out"] for c in res["cells"]} == {"X"}


def test_elasticc_survey_features_from_converted_data(tmp_path):
    """T8's grid features for a converted ELAsTiCC dataset: LSST pivots, shared model, class."""
    import tarfile

    from elynx_data.benchmarks.survey_transfer import elasticc_survey_features

    head, phot = _snana_pair()
    tar_path = tmp_path / "t.tar"
    with tarfile.open(tar_path, "w") as tar:
        for kind, df in (("HEAD", head), ("PHOT", phot)):
            raw = _fits_bytes(df)
            info = tarfile.TarInfo(
                f"ELASTICC_TRAIN_TDE/ELASTICC_TRAIN_NONIaMODEL0-0001_{kind}.FITS.gz"
            )
            info.size = len(raw)
            tar.addfile(info, io.BytesIO(raw))
    elasticc.convert(tar_path, tmp_path / "ela")
    (tmp_path / "train").mkdir()
    cfg = {"run_dir": str(tmp_path / "run"), "train": str(tmp_path / "train"), "workers": 1,
           "tests": {"elasticc": str(tmp_path / "ela")}, "subsample": {"seed": 0},
           "surveys": {"grid": [3500, 25000, 8], "per_class": 10}}  # fmt: skip
    path = elasticc_survey_features(cfg, BenchClassMap.load())
    df = pd.read_parquet(path)
    assert sorted(df["SNID"]) == ["TDE:101", "TDE:7"]
    assert (df["SHARED"] == "TDE").all() and (df["SURVEY"] == "LSST").all()
    assert (df["GROUP"] == BenchClassMap.load().group_of("elynx")["TDE"]).all()
    assert {f"peak_w{k}" for k in range(8)} <= set(df.columns)
    assert sorted(df["SIM_REDSHIFT_CMB"]) == [0.1, 0.5]
    assert np.isfinite(df.filter(like="peak_w")).to_numpy().any(axis=1).all()
    assert elasticc_survey_features(cfg, BenchClassMap.load()) == path  # reused


def test_t11nn_cells_use_the_right_training_sets(tmp_path, monkeypatch):
    """T11 with T8's network: what each cell trains on, shared randomized-only networks, scores."""
    import json
    import types

    import elynx_data.benchmarks.neural as nn_mod
    import elynx_data.benchmarks.sequence as seq_mod
    import elynx_data.torch_data as td
    from elynx_data.benchmarks import survey_model_transfer as smt

    ex = tmp_path / "exports_t8"
    ex.mkdir()
    models = ["SNIa-SALT2", "SNIa-SALT3", "SNIa-91T-Nugent", "SNII-NMF", "SNII+HostXT_V19"]
    (ex / "manifest.json").write_text(json.dumps({"class_map": {"labels": models}}))
    surveys = ["LSST", "ZTF", "JWST", "MUA001", "MUA002"]
    loader = types.SimpleNamespace(dataset=types.SimpleNamespace(surveys=surveys))
    monkeypatch.setattr(td, "make_loader", lambda *a, **k: loader)
    monkeypatch.setattr(nn_mod, "survey_export", lambda cfg, cmap: ex)
    monkeypatch.setattr(nn_mod, "_device", lambda nc: types.SimpleNamespace(type="cpu"))
    monkeypatch.setattr(seq_mod, "_Encoder", lambda *a: None)
    trained = []

    def fake_train(export_dir, allowed, labels, n_classes, kind, seed, nc, device, enc, loaders):
        trained.append((tuple(bool(a) for a in allowed), tuple(int(v) for v in labels)))
        # a network that knows the classes it was trained on, and guesses class 0 otherwise
        return {"knows": {int(v) for v in labels if v >= 0}}

    def fake_test(net, loader, survey, n_surveys, labels, nc, device, enc):
        y = np.repeat([v for v in labels if v >= 0], 10)
        p = np.array([v if v in net["knows"] else 0 for v in y])
        return y, p

    monkeypatch.setattr(nn_mod, "train_survey_classifier", fake_train)
    monkeypatch.setattr(nn_mod, "test_survey_classifier", fake_test)
    cfg = {
        "run_dir": str(tmp_path),
        "class_map": None,
        "model_transfer": {"families": {"SALT": ["SNIa-SALT2", "SNIa-SALT3"]}},
        "survey_model_transfer_nn": {"held_out": ["JWST"], "seeds": [0], "min_test": 5},
    }
    path = smt.run_survey_model_transfer_nn(cfg)
    res = json.loads((path.parent / "results.json").read_text())["results"]
    (c,) = [x for x in res["cells"] if x["family"] == "SALT"]
    real_wo_x = (True, True, False, False, False)
    rand = (False, False, False, True, True)
    allowed = [a for a, _ in trained]
    assert allowed.count(rand) == 2  # t8 and t11: shared, trained once each per seed
    assert {a for a in allowed} == {real_wo_x, rand}  # the held-out survey is never trained on
    salt = [models.index(m) for m in ("SNIa-SALT2", "SNIa-SALT3")]
    left_out = [lab for a, lab in trained if any(lab[i] == -1 for i in salt)]
    assert len(left_out) == 2  # t10 and t11 don't see the family's labels
    assert all(all(lab[i] == -1 for i in salt) for lab in left_out)
    assert c["recall_ref"] == 1.0 and c["recall_t8"] == 1.0  # SNIa still known through 91T
    assert c["interaction"] == pytest.approx(c["drop_t11"] - c["drop_t8"] - c["drop_t10"])
    assert path.parent.name == "T11nn" and "T8's network" in path.read_text()


def test_t14_alert_photometry_to_fluxcal():
    """ZTF alert detections and limits become elynx-style points (issue #143)."""
    from elynx_data.benchmarks.real_ztf import bright, to_fluxcal

    lc = pd.DataFrame({
        "mjd": [1.0, 2.0, 3.0, 4.0], "fid": [1, 2, 2, 3],
        "magpsf": [17.5, 18.0, 18.0, np.nan], "sigmapsf": [0.1, 0.1, 0.1, np.nan],
        "diffmaglim": [20.0, 20.0, 20.0, 20.5], "isdiffpos": [1, -1, 1, np.nan],
        "detected": [True, True, True, False],
    })  # fmt: skip
    p = to_fluxcal(lc)
    assert list(p["BAND"]) == ["g", "r", "i"]  # the negative difference detection is dropped
    assert np.isclose(p["FLUXCAL"].iloc[0], 10 ** (-0.4 * (17.5 - 27.5)))
    assert np.isclose(p["FLUXCALERR"].iloc[0], p["FLUXCAL"].iloc[0] * 0.1 * np.log(10) / 2.5)
    assert list(p["PHOTFLAG"]) == [4096, 4096, 0]
    assert p["FLUXCAL"].iloc[2] == 0 and np.isclose(
        p["FLUXCALERR"].iloc[2], 10 ** (-0.4 * (20.5 - 27.5)) / 5
    )
    rows = pd.DataFrame({"peak_w0": [np.log10(10 ** (-0.4 * (18.9 - 27.5))), 3.0],
                         "peak_w1": [np.nan, np.nan]})  # fmt: skip
    assert list(bright(rows, 19.0)) == [True, False]


def test_t14_end_to_end(tmp_path, monkeypatch):
    """T14 with made-up real and simulated objects: classes matched, dropped ones listed."""
    import json

    from elynx_data.benchmarks.real_ztf import run_real_ztf

    rng = np.random.default_rng(0)
    data = tmp_path / "ztf_bts"
    (data / "catalog").mkdir(parents=True)
    (data / "lc").mkdir()
    cat = []
    for i in range(40):
        typ = ["SN Ia", "SN II", "nova"][i % 3]
        cat.append({"ZTFID": f"ZTF{i:03d}", "type": typ, "redshift": 0.05, "peakt": 100.0})
        bright_ia = typ == "SN Ia"
        t = 58099.5 + np.arange(-5, 40, 2.0)
        mag = (
            (17.0 if bright_ia else 18.5)
            + 0.05 * np.abs(t - 58099.5)
            + rng.normal(0, 0.05, len(t))
        )
        lc = pd.DataFrame({"mjd": t, "fid": np.where(np.arange(len(t)) % 2, 1, 2), "magpsf": mag,
                           "sigmapsf": 0.05, "diffmaglim": 20.5, "isdiffpos": 1, "rb": 0.9,
                           "drb": 0.9, "detected": True})  # fmt: skip
        if i != 4:  # one SN II without a light curve
            lc.to_csv(data / "lc" / f"ZTF{i:03d}.csv.gz", index=False)
    pd.DataFrame(cat).to_csv(data / "catalog" / "bts_trans_19.csv", index=False)

    def fake(n_obj, surveys):
        rows = []
        for m, g, pk in (("SNIa-SALT3", "SNIa", 4.0), ("SNII-NMF", "SNII", 3.5)):
            for i in range(n_obj):
                for s in surveys:
                    f = {f"peak_w{k}": pk + rng.normal(0, 0.05) for k in range(8)}
                    rows.append({"MODEL": m, "SNID": str(i), "SURVEY": s, "GROUP": g, "ndet": 10,
                                 "SIM_REDSHIFT_CMB": 0.05, **f})  # fmt: skip
        return pd.DataFrame(rows)

    run_dir = tmp_path / "run"
    (run_dir / "T14_sim").mkdir(parents=True)
    fake(50, ["ZTF"]).to_parquet(run_dir / "T14_sim" / "alert_features.parquet")
    fake(50, ["LSST", "ZTF", "MU001"]).to_parquet(run_dir / "survey_features.parquet")
    cfg = {"run_dir": str(run_dir), "class_map": None, "train": str(tmp_path),
           "subsample": {"seed": 0},
           "real_ztf": {"data": str(data), "sim_dataset": str(tmp_path), "seeds": [0],
                        "min_real": 5, "rounds": 20, "jobs": 1}}  # fmt: skip
    path = run_real_ztf(cfg)
    res = json.loads((path.parent / "results.json").read_text())["results"]
    summ = {r["train"]: r for r in res["summary"]}
    assert set(summ) == {"ztf_sim", "real_wo_ztf", "randomized"}
    assert all(0 <= r["real"] <= 1 and 0 <= r["sim"] <= 1 for r in summ.values())
    used = {r["TYPE"]: r["objects"] for r in res["real_counts"]}
    assert used == {"SN Ia": 14, "SN II": 12}  # novae have no elynx model; one SN II has no curve
    reasons = {(r["TYPE"], r["reason"]) for r in res["dropped"]}
    assert reasons == {("nova", "no elynx model"), ("SN II", "no light curve")}
