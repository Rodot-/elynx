"""Catalog and splits on the real datasets (run with ``pytest -m slow``)."""

from pathlib import Path

import pytest

from elynx_data import Catalog, ClassMap, Split

pytestmark = pytest.mark.slow
ROOT = Path("/media/rodot/NVMe/SimulatedLightCurves")
NAMES = ["ELYNX_TRAIN_01", "ELYNX_TRAIN_02", "ELYNX_TRAIN_03"]


@pytest.fixture(scope="module")
def cat():
    if not all((ROOT / n).is_dir() for n in NAMES):
        pytest.skip("real datasets not available")
    return Catalog.open([ROOT / n for n in NAMES], columns=["SIM_REDSHIFT_CMB", "NOBS", "HOSTGAL_OBJID", "SIM_HOST_OBJID"])


def test_all_objects_read(cat):
    assert len(cat) > 500_000 and cat.table["MODEL"].nunique() == 40
    assert (ClassMap.load("broad").assign(cat) >= 0).all()


@pytest.mark.parametrize("method", ["template", "model", "host"])
def test_no_leaks(cat, method):
    s = Split.make(cat, method, seed=0)
    s.check()
    assert len(s.table) == len(cat)
