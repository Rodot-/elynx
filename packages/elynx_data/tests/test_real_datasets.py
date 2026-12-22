"""Catalog and splits on the real datasets (run with ``pytest -m slow``).

The datasets are looked for in $ELYNX_OUTPUT_DIR; the tests are skipped when it is not set or they
are not there."""

import os
from pathlib import Path

import pytest

from elynx_data import Catalog, ClassMap, Split

pytestmark = pytest.mark.slow
ROOT = Path(os.environ.get("ELYNX_OUTPUT_DIR", "/nonexistent"))
NAMES = ["ELYNX_TRAIN_01", "ELYNX_TRAIN_02", "ELYNX_TRAIN_03_dev"]  # TRAIN_03 was deleted (#168)


@pytest.fixture(scope="module")
def cat():
    if not all((ROOT / n).is_dir() for n in NAMES):
        pytest.skip("real datasets not found: set ELYNX_OUTPUT_DIR to the folder that holds them")
    return Catalog.open(
        [ROOT / n for n in NAMES],
        columns=["SIM_REDSHIFT_CMB", "NOBS", "HOSTGAL_OBJID", "SIM_HOST_OBJID"],
    )


def test_all_objects_read(cat):
    assert len(cat) > 400_000 and cat.table["MODEL"].nunique() == 40
    assert (ClassMap.load("broad").assign(cat) >= 0).all()


@pytest.mark.parametrize("method", ["template", "model", "host"])
def test_no_leaks(cat, method):
    s = Split.make(cat, method, seed=0)
    s.check()
    assert len(s.table) == len(cat)


def test_export_two_models(tmp_path):
    from elynx_data import ExportReader, Prepare, export

    if not (ROOT / "ELYNX_TRAIN_03_dev").is_dir():
        pytest.skip("TRAIN_03_dev not found: set ELYNX_OUTPUT_DIR to the folder that holds it")
    c = Catalog.open([ROOT / "ELYNX_TRAIN_03_dev"], models=["TDE", "SNIa-91bg"])
    man = export(
        c, Split.make(c, seed=0), Prepare(objects=["photoz"]), tmp_path / "ex", log=lambda *a: None
    )
    n = sum(man["counts"][s]["objects"] for s in ("train", "val", "test"))
    assert n + sum(man["dropped"].values()) == len(c)
    r = ExportReader(tmp_path / "ex", "train")
    o = r[0]
    assert o["points"]["time"].min() >= -30 and o["points"]["time"].max() <= 100


def test_loaders_on_real_export(tmp_path):
    """Loaders on a real export with band features: batches match the files; leave-one-survey-out
    works."""
    import numpy as np

    from elynx_data import Balance, ExportReader, Prepare, export, leave_out, make_loader
    from elynx_data.encodings import band_table

    if not (ROOT / "ELYNX_TRAIN_03_dev").is_dir():
        pytest.skip("TRAIN_03_dev not found: set ELYNX_OUTPUT_DIR to the folder that holds it")
    c = Catalog.open([ROOT / "ELYNX_TRAIN_03_dev"], models=["TDE", "SNIa-91bg", "SNIax"])
    prep = Prepare(
        points=["flux", "flux_err", "band", "psf_fwhm"],
        targets=["class", "redshift"],
        band_features=["curve_summary", "depth"],
    )
    export(c, Split.make(c, seed=0), prep, tmp_path / "ex", log=lambda *a: None)
    r = ExportReader(tmp_path / "ex", "train")
    loader = make_loader(
        tmp_path / "ex",
        "train",
        batch_size=None,
        max_points=50_000,
        bucket=True,
        balance=Balance(by=["class"], max_repeat=5),
        num_workers=2,
    )
    for b in loader:
        for row in range(0, len(b["index"]), 17):
            o = r[int(loader.dataset.objects[int(b["index"][row])])]
            n = int(b["length"][row])
            assert np.array_equal(b["flux"][row, :n].numpy(), o["points"]["flux"])
    vals, present, names = band_table(loader)
    assert present.all() and vals.shape[0] == len(r.manifest["bands"])
    lo = leave_out(tmp_path / "ex", survey="ZTF", batch_size=128)
    ztf = [k for k, n in enumerate(loader.dataset.band_names) if n.startswith("ZTF:")]
    assert all(not np.isin(b["band"][b["mask"]].numpy(), ztf).any() for b in lo["train"])


@pytest.mark.parametrize("name", NAMES)
def test_noiseless_curve_matches_true_flux(tmp_path, name):
    """The noiseless-curve target, read at the observation times, equals each observation's true
    flux."""
    import numpy as np

    from elynx_data import ExportReader, Prepare, export

    if not (ROOT / name).is_dir():
        pytest.skip(f"{name} not found: set ELYNX_OUTPUT_DIR to the folder that holds it")
    c = Catalog.open([ROOT / name], models=["SNIa-SALT3", "TDE"])
    prep = Prepare(
        points=["flux", "band", "true_flux"],
        targets=["class", "noiseless"],
        allow_truth=True,
        true_curve_step=0.5,
        true_curve_bands="all",
    )
    man = export(c, Split.make(c, "random", seed=0), prep, tmp_path / "ex", log=lambda *a: None)
    assert man["true_curve"]["files_missing"] == 0
    times = np.array(man["true_curve"]["times"])
    r = ExportReader(tmp_path / "ex", "test")
    n_pts, bad = 0, 0
    for i in range(0, len(r), max(len(r) // 200, 1)):
        o = r[i]
        p, e = o["points"], o["entries"]
        for row, b in enumerate(e["band"]):
            sel = p["band"] == b
            m = e["mask"][row]
            if not sel.any() or m.sum() < 2:
                continue
            t = p["time"][sel]
            inside = (t >= times[m].min()) & (t <= times[m].max())
            if not inside.any():
                continue
            got = np.interp(t[inside], times[m], e["flux"][row][m])
            want = p["true_flux"][sel][inside]
            # the grid is 0.5 days apart, so allow for the curve changing between grid points
            bad += int((np.abs(got - want) > 0.05 * np.abs(want).max() + 1.0).sum())
            n_pts += int(inside.sum())
    assert n_pts > 1000 and bad / n_pts < 0.01, (bad, n_pts)
