"""Catalog, class maps and splits."""

import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

from elynx_data import Catalog, ClassMap, Split
from elynx_data.classmap import DROPPED, builtin_maps
from elynx_data.splits import SPLITS


def test_import_does_not_load_elynx():
    code = (
        "import sys, elynx_data; assert 'elynx' not in sys.modules and 'lightcurvelynx' not "
        "in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


# ---------------------------------------------------------------------- catalog
def test_catalog_keys_are_dataset_and_snid(datasets):
    cat = Catalog.open(datasets)
    assert len(cat) == 2 * 1220
    assert set(cat.table["DATASET"]) == {"OLD_DS", "NEW_DS"}
    assert cat.table.duplicated(["SNID"]).any()  # the SNIDs overlap ...
    assert not cat.table.duplicated(["DATASET", "SNID"]).any()  # ... the keys do not
    assert "SIM_TEMPLATE_KEY" in cat.columns_by_dataset["NEW_DS"]
    assert "SIM_TEMPLATE_KEY" not in cat.columns_by_dataset["OLD_DS"]


def test_catalog_columns_and_models(datasets):
    cat = Catalog.open(datasets, columns=["NOBS"], models=["TDE", "SNIa-SALT3"])
    assert cat.models == ["SNIa-SALT3", "TDE"]
    assert {"NOBS", "SIM_CLASSID", "SNID"} <= set(cat.table) and "NDET_LSST" not in cat.table


def test_catalog_filter(datasets):
    cat = Catalog.open(datasets)
    f = cat.filter(
        classids=[2224],
        z_true=(0.2, 0.5),
        surveys=["LSST", "ZTF"],
        min_detections=2,
        min_points=50,
    )
    t = f.table
    assert len(f) > 0 and (t["SIM_CLASSID"] == 2224).all()
    assert t["SIM_REDSHIFT_CMB"].between(0.2, 0.5).all()
    assert (t["NDET_LSST"] >= 2).all() and (t["NDET_ZTF"] >= 2).all() and (t["NOBS"] >= 50).all()
    assert len(cat.filter(where=lambda t: t["MODEL"] == "TDE")) == 100
    with pytest.raises(KeyError):
        cat.filter(surveys=["NOSUCH"])


def test_catalog_rejects_two_datasets_with_one_name(tmp_path):
    from conftest import write_dataset

    a = write_dataset(tmp_path / "a" if (tmp_path / "a").mkdir() is None else None, "DS", True, 1)
    b = write_dataset(tmp_path / "b" if (tmp_path / "b").mkdir() is None else None, "DS", True, 2)
    with pytest.raises(ValueError, match="two datasets"):
        Catalog.open([a, b])


# ---------------------------------------------------------------------- class maps
def test_builtin_maps():
    assert builtin_maps() == ["broad", "model", "thermonuclear_vs_cc"]
    assert len(ClassMap.load("broad").labels) == 12


def test_broad_and_binary_maps(datasets):
    cat = Catalog.open(datasets)
    lab = ClassMap.load("broad").assign(cat)
    names = np.array(ClassMap.load("broad").labels)[lab]
    assert set(names[cat.table["MODEL"] == "SNIIP-Nugent"]) == {"SNII"}
    cm = ClassMap.load("thermonuclear_vs_cc")
    lab = cm.assign(cat)
    assert (lab[cat.table["MODEL"] == "TDE"] == DROPPED).all()
    assert (lab[cat.table["MODEL"] == "SNIa-91bg"] == cm.labels.index("thermonuclear")).all()


def test_model_map_is_fixed_after_first_use(datasets):
    cat = Catalog.open(datasets)
    cm = ClassMap.load("model")
    lab = cm.assign(cat)
    assert cm.labels == cat.models and (lab >= 0).all()
    assert (cm.assign(cat.filter(models=["TDE"])) == cm.labels.index("TDE")).all()


def test_custom_map_rules(datasets, tmp_path):
    cat = Catalog.open(datasets)
    cm = ClassMap.load(
        {"name": "x", "unlisted": "other", "classes": {"Ia": ["SNIa-*"], "II": [2224]}}
    )
    assert cm.labels == ["Ia", "II", "other"]
    lab = cm.assign(cat)
    assert (lab[cat.table["MODEL"] == "TDE"] == 2).all()
    with pytest.raises(ValueError, match="several labels"):
        ClassMap.load({"classes": {"a": ["SNII*"], "b": [2224]}}).assign(cat)
    with pytest.raises(ValueError, match="no label"):
        ClassMap.load({"unlisted": "error", "classes": {"a": ["TDE"]}}).assign(cat)
    cm.save(tmp_path / "m.yaml")
    again = ClassMap.load(str(tmp_path / "m.yaml"))
    assert again.labels == cm.labels and (again.assign(cat) == lab).all()
    rep = cm.report(cat)
    assert rep["objects"].sum() == len(cat)


# ---------------------------------------------------------------------- splits
@pytest.mark.parametrize("method", ["template", "random", "model", "host"])
def test_split_is_repeatable_and_has_no_overlap(datasets, method):
    cat = Catalog.open(datasets)
    s = Split.make(cat, method, seed=3)
    s.check()
    assert len(s.table) == len(cat)
    # the same split whatever order the catalog is in
    shuffled = Catalog(cat.table.sample(frac=1, random_state=0), cat.columns_by_dataset, cat.paths)
    pd.testing.assert_frame_equal(Split.make(shuffled, method, seed=3).table, s.table)
    if method != "model":  # few models per class: another seed may give the same split
        assert not Split.make(cat, method, seed=4).table.equals(s.table)


def test_template_split(datasets):
    cat = Catalog.open(datasets)
    s = Split.make(cat, "template", fractions=(0.8, 0.1, 0.1), seed=1, min_templates=20)
    t = s.table
    fb = s.info["random_fallback"]
    # SALT3 has no templates; SNIIP-Nugent 1, SNIb-Templates 7: random. The others are split by
    # template.
    assert set(fb) == {"SNIa-SALT3", "SNIIP-Nugent", "SNIb-Templates"}
    assert fb["SNIIP-Nugent"] == 1
    # the same template in both datasets is in one split (old and new template columns agree)
    v19 = t[t["MODEL"] == "SNII+HostXT_V19"]
    assert v19.groupby("group")["split"].nunique().max() == 1
    assert set(v19["DATASET"]) == {"OLD_DS", "NEW_DS"}
    assert v19["group"].nunique() == 24
    assert set(t.loc[t["MODEL"] == "SNII-NMF", "group"]) <= {
        f"SNII-NMF:{k}" for k in range(147)
    }  # no "7.0"
    # sizes close to the fractions, for each model
    for m in ("SNII+HostXT_V19", "SNII-NMF", "SNIa-SALT3"):
        share = t[t["MODEL"] == m]["split"].value_counts(normalize=True)
        assert abs(share["train"] - 0.8) < 0.08 and share["val"] > 0.03 and share["test"] > 0.03
    rep = s.report()
    assert rep.loc["SNIIP-Nugent", "method"].startswith("random")
    assert rep.loc["TDE", "warning"] == ""  # 100 objects -> 10 per val/test


def test_model_split_keeps_each_model_whole(datasets):
    cat = Catalog.open(datasets)
    t = Split.make(cat, "model", seed=0).table
    assert (t.groupby("MODEL")["split"].nunique() == 1).all()
    assert t.loc[t["MODEL"] == "TDE", "split"].iloc[0] == "train"  # only model of its class


def test_host_split_mixes_old_and_new_columns(datasets):
    cat = Catalog.open(datasets)
    s = Split.make(cat, "host", seed=0)
    assert s.table["group"].str.startswith("host:").all()
    s.check()


def test_split_save_load_and_table(datasets, tmp_path):
    cat = Catalog.open(datasets)
    s = Split.make(cat, seed=5)
    for name in ("s.parquet", "s.csv"):
        s.save(tmp_path / name)
        back = Split.load(tmp_path / name)
        pd.testing.assert_frame_equal(back.table, s.table, check_dtype=False)
        assert back.info == s.info
    own = s.table[["DATASET", "SNID", "split"]]
    u = Split.from_table(own, cat)
    assert (u.of(cat) == s.of(cat)).all()
    with pytest.raises(ValueError, match="no split"):
        Split.from_table(own.iloc[1:], cat)
    with pytest.raises(ValueError, match="unknown split"):
        Split.from_table(own.assign(split="dev"), cat)
    assert set(s.of(cat)) == set(SPLITS)


def test_bad_fractions(datasets):
    cat = Catalog.open(datasets)
    with pytest.raises(ValueError):
        Split.make(cat, fractions=(0.8, 0.3, 0.1))
    s = Split.make(cat, "random", fractions=(0.9, 0.1, 0.0))
    assert "test" not in set(s.table["split"])


def test_open_by_name(datasets, monkeypatch):
    """A dataset can be given by name when ELYNX_OUTPUT_DIR holds it; otherwise the error says how to fix it."""
    old, new = datasets
    monkeypatch.setenv("ELYNX_OUTPUT_DIR", str(new.parent))
    monkeypatch.chdir(new.parent.parent)
    assert Catalog.open(["NEW_DS"]).paths["NEW_DS"] == str(new)
    with pytest.raises(FileNotFoundError, match="also not in ELYNX_OUTPUT_DIR"):
        Catalog.open(["NO_SUCH_DS"])
    monkeypatch.delenv("ELYNX_OUTPUT_DIR")
    with pytest.raises(FileNotFoundError, match="set ELYNX_OUTPUT_DIR"):
        Catalog.open(["NEW_DS"])
