"""Catalog and splits on the real datasets (run with ``pytest -m slow``).

The datasets are looked for in $ELYNX_OUTPUT_DIR; the tests are skipped when it is not set or they are not there."""

import os
from pathlib import Path

import pytest

from elynx_data import Catalog, ClassMap, Split

pytestmark = pytest.mark.slow
ROOT = Path(os.environ.get("ELYNX_OUTPUT_DIR", "/nonexistent"))
NAMES = ["ELYNX_TRAIN_01", "ELYNX_TRAIN_02", "ELYNX_TRAIN_03"]


@pytest.fixture(scope="module")
def cat():
    if not all((ROOT / n).is_dir() for n in NAMES):
        pytest.skip("real datasets not found: set ELYNX_OUTPUT_DIR to the folder that holds them")
    return Catalog.open([ROOT / n for n in NAMES], columns=["SIM_REDSHIFT_CMB", "NOBS", "HOSTGAL_OBJID", "SIM_HOST_OBJID"])


def test_all_objects_read(cat):
    assert len(cat) > 500_000 and cat.table["MODEL"].nunique() == 40
    assert (ClassMap.load("broad").assign(cat) >= 0).all()


@pytest.mark.parametrize("method", ["template", "model", "host"])
def test_no_leaks(cat, method):
    s = Split.make(cat, method, seed=0)
    s.check()
    assert len(s.table) == len(cat)


def test_export_two_models(tmp_path):
    from elynx_data import ExportReader, Prepare, export

    if not (ROOT / "ELYNX_TRAIN_03").is_dir():
        pytest.skip("TRAIN_03 not found: set ELYNX_OUTPUT_DIR to the folder that holds it")
    c = Catalog.open([ROOT / "ELYNX_TRAIN_03"], models=["TDE", "SNIa-91bg"])
    man = export(c, Split.make(c, seed=0), Prepare(objects=["photoz"]), tmp_path / "ex", log=lambda *a: None)
    n = sum(man["counts"][s]["objects"] for s in ("train", "val", "test"))
    assert n + sum(man["dropped"].values()) == len(c)
    r = ExportReader(tmp_path / "ex", "train")
    o = r[0]
    assert o["points"]["time"].min() >= -30 and o["points"]["time"].max() <= 100
