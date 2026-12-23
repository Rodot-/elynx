"""Named splits stored inside a dataset (issue #187)."""

import pandas as pd
import pytest
import yaml
from conftest import write_dataset

from elynx_data.named_splits import (
    check,
    list_splits,
    load_family,
    load_split,
    make_base,
    parse_name,
    write_child,
)


@pytest.fixture
def ds(tmp_path, monkeypatch):
    monkeypatch.setenv("ELYNX_OUTPUT_DIR", str(tmp_path))
    return write_dataset(tmp_path, "ELYNX_FULL_09", new_style=True, seed=3)


def test_base_is_disjoint_and_stored(ds):
    fam = make_base(ds)
    t = pd.read_parquet(ds / "SPLITS" / "base.parquet")
    assert set(t["split"]) == {"train", "val", "test"}
    assert not t.duplicated(["DATASET", "SNID"]).any()
    assert (t.groupby("group")["split"].nunique() == 1).all()  # templates stay together
    info = yaml.safe_load((ds / "SPLITS" / "base.yaml").read_text())
    assert info["rows"]["fractions"] == {"train": 0.8, "val": 0.1, "test": 0.1}
    assert sum(info["objects"].values()) == len(t)
    assert fam.counts().sum() == len(t)
    assert check(ds) == []
    assert "ELYNX_FULL_09_{TRAIN,VAL,TEST}`" in (ds / "SPLITS" / "README.md").read_text()
    with pytest.raises(FileExistsError):
        make_base(ds)


def test_stored_table_is_the_truth(ds):
    """Loading reads the stored draw; another seed later doesn't change it unless forced."""
    a = make_base(ds, seed=1).split.table.sort_values(["DATASET", "SNID"])
    b = load_family(ds).split.table.sort_values(["DATASET", "SNID"])
    assert (a["split"].to_numpy() == b["split"].to_numpy()).all()
    c = make_base(ds, seed=2, force=True).split.table.sort_values(["DATASET", "SNID"])
    assert (a["split"].to_numpy() != c["split"].to_numpy()).any()


def test_names(ds):
    make_base(ds)
    write_child(ds, "EARLY", window=(-30, 30), note="first month")
    assert parse_name("ELYNX_FULL_09_TEST") == (ds, "test", "base")
    assert parse_name("ELYNX_FULL_09_VAL_EARLY") == (ds, "val", "EARLY")
    fam, part = load_split("ELYNX_FULL_09_TEST_EARLY")
    assert part == "test" and fam.part_name("test") == "ELYNX_FULL_09_TEST_EARLY"
    assert fam.prepare_kwargs() == {"window": (-30.0, 30.0)}
    with pytest.raises(ValueError, match="not <DATASET>"):
        parse_name("NOPE_TEST")
    with pytest.raises(FileNotFoundError, match="no split 'LATE'"):
        load_split("ELYNX_FULL_09_TEST_LATE")


def test_children_only_narrow(ds):
    base = make_base(ds)
    models = sorted(base.catalog().table["MODEL"].unique())
    fam = write_child(ds, "FEW", models=models[:2], surveys={"train": ["LSST"], "test": ["ZTF"]})
    assert set(fam.catalog().table["MODEL"]) == set(models[:2])
    # parts never change: every object keeps its base part
    m = fam.split.table.merge(base.split.table, on=["DATASET", "SNID"], suffixes=("", "_b"))
    assert len(m) == len(fam.split.table) and (m["split"] == m["split_b"]).all()
    assert fam.loader_kwargs("train") == {"surveys": ["LSST"]}
    assert fam.loader_kwargs("val") == {}
    test = fam.catalog("test").table
    assert len(test) == (fam.split.table["split"] == "test").sum()
    # a grandchild may narrow further but not widen
    write_child(ds, "FEW_ONE", parent="FEW", models=models[:1])
    with pytest.raises(ValueError, match="only narrow"):
        write_child(ds, "WIDE", parent="FEW", models=models[:3])
    assert not (ds / "SPLITS" / "WIDE.yaml").exists()
    with pytest.raises(ValueError, match="only narrow"):
        write_child(ds, "WIDE2", parent="FEW", surveys={"train": ["LSST", "ZTF"]})
    write_child(ds, "EARLY", window=(-30, 30))
    with pytest.raises(ValueError, match="wider"):
        write_child(ds, "EARLY_WIDE", parent="EARLY", window=(-30, 100))
    tab = list_splits(ds)
    assert list(tab["split"]) == ["base", "EARLY", "FEW", "FEW_ONE"]
    assert check(ds) == []


def test_check_finds_problems(ds, tmp_path):
    make_base(ds)
    t = pd.read_parquet(ds / "SPLITS" / "base.parquet")
    t = t.iloc[5:]  # 5 objects of the dataset in no part
    g = t["group"].iloc[0]
    t.loc[t["group"] == g, "split"] = ["train", "test"] * (int((t["group"] == g).sum()) // 2) + (
        ["train"] if (t["group"] == g).sum() % 2 else []
    )
    t.to_parquet(ds / "SPLITS" / "base.parquet", index=False)
    (ds / "SPLITS" / "BAD.yaml").write_text("name: BAD\nparent: base\nsurvey: [LSST]\n")
    probs = check(ds)
    assert any("in no part" in p for p in probs)
    assert any("BAD.yaml" in p and "unknown keys" in p for p in probs)
    if (t["group"] == g).sum() > 1:
        assert any("more than one part" in p for p in probs)


def test_bad_child_names(ds):
    make_base(ds)
    for bad in ("base", "early", "A-B", ""):
        with pytest.raises(ValueError, match="capitals"):
            write_child(ds, bad)


def test_cli_and_run_file_hook(ds):
    """``elynx split`` commands, and the run file's ``splits`` section at the end of a run."""
    from elynx.cli import app
    from elynx.pipeline import make_splits
    from typer.testing import CliRunner

    logs: list[str] = []
    make_splits(ds, {"seed": 4}, logs.append)
    assert "ELYNX_FULL_09_TRAIN" in logs[-1]
    make_splits(ds, {"seed": 5}, logs.append)  # a second run keeps the split
    assert logs[-1].startswith("splits: kept the existing split")
    r = CliRunner()
    out = r.invoke(app, ["split", "child", "ELYNX_FULL_09", "EARLY", "--window", "30", "30"])
    assert out.exit_code == 0, out.output
    assert yaml.safe_load((ds / "SPLITS" / "EARLY.yaml").read_text())["window"] == [-30.0, 30.0]
    out = r.invoke(app, ["split", "child", "ELYNX_FULL_09", "S", "--train-surveys", "LSST",
                         "--test-surveys", "ZTF"])  # fmt: skip
    assert out.exit_code == 0, out.output
    fam, part = load_split("ELYNX_FULL_09_VAL_S")
    assert fam.loader_kwargs(part) == {"surveys": ["ZTF"]}
    assert r.invoke(app, ["split", "check", "ELYNX_FULL_09"]).output.strip() == "ok"
    assert "EARLY" in r.invoke(app, ["split", "list", "ELYNX_FULL_09"]).output
    out = r.invoke(app, ["split", "make", "ELYNX_FULL_09"])
    assert out.exit_code != 0  # base exists


def test_benchmarks_use_a_stored_split(ds):
    """Benchmark run file ``split:``: T3/T5 train on the train part and test on the test part."""
    from elynx_data.benchmarks.classify import _stored_parts, elynx_parts

    fam = make_base(ds)
    _stored_parts.cache_clear()
    cat = fam.catalog()
    frame = cat.table[["DATASET", "SNID"]].sample(frac=0.5, random_state=0)  # a subsample
    y = pd.Series(cat.table.loc[frame.index, "MODEL"].to_numpy())
    tr, te = elynx_parts(frame, y, 0.2, 7, {"split": "ELYNX_FULL_09_TEST"})
    part = frame.merge(fam.split.table, on=["DATASET", "SNID"])["split"].to_numpy()
    assert (tr == (part == "train")).all() and (te == (part == "test")).all()
    assert not (tr & te).any() and ((~tr) & (~te)).sum() == (part == "val").sum()
    tr2, te2 = elynx_parts(frame, y, 0.2, 8, {"split": "ELYNX_FULL_09_TEST"})
    assert (te == te2).all()  # the same for every seed
    tr3, te3 = elynx_parts(frame, y, 0.2, 7, {})
    assert te3.sum() > 0 and (tr3 == ~te3).all()  # no split named: a random draw
    with pytest.raises(ValueError, match="no object"):
        elynx_parts(frame.assign(SNID="x"), y, 0.2, 7, {"split": "ELYNX_FULL_09_TEST"})
