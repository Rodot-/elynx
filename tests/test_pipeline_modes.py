"""Output-directory safety (--overwrite / --append / --resume) and provenance records."""

import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import elynx.pipeline as pl
from elynx.config import load_config
from elynx.io import read_provenance


class _Sampler:
    mode = "uniform"


def _patch(monkeypatch, calls):
    monkeypatch.setattr(
        pl, "build_surveys", lambda cfg: [SimpleNamespace(name="LSST", meta={}, kind="survey")]
    )
    monkeypatch.setattr(pl, "MWDust", lambda cfg: None)
    monkeypatch.setattr(pl, "build_model", lambda ccfg: SimpleNamespace(meta={}))
    monkeypatch.setattr(
        pl, "make_context", lambda *a, **k: SimpleNamespace(zrange=(0.0, 1.0), zsampler=_Sampler())
    )

    def fake_run_class(ctx, n_target, seed, id_start, sink=None, **kw):
        calls.append((seed, id_start))
        recs = []
        for i in range(n_target):
            phot = pd.DataFrame(
                {
                    "MJD": [1.0],
                    "BAND": ["g"],
                    "SURVEY": ["LSST"],
                    "PHOTFLAG": [4096],
                    "FLUXCAL": [1.0],
                    "FLUXCALERR": [0.1],
                    "SIM_FLUXCAL_TRUE": [1.0],
                    "SIM_MAGOBS": [27.5],
                    "PSF_SIG1": [1.0],
                    "SKY_SIG": [1.0],
                    "ZEROPT": [30.0],
                    "MJD_NATIVE": [1.0],
                    "EXPTIME": [30.0],
                }
            )
            recs.append(
                {
                    "head": {"SNID": id_start + i, "SIM_REDSHIFT_CMB": 0.1},
                    "phot": phot,
                    "grid": None,
                }
            )
        sink(recs)
        return {"n_sim": n_target, "n_accepted": n_target}

    monkeypatch.setattr(pl, "run_class", fake_run_class)


def _cfg(out, classes, mode="create", **kw):
    ov = {
        "classes": classes,
        "output_dir": str(out),
        "run_mode": mode,
        "class_sizes.mode": "fixed",
        "n_per_class": 3,
        "format": "both",
        "hosts.enabled": False,
        "trigger.surveys": "any",
    }
    ov.update(kw)
    return load_config(None, ov)


def test_output_dir_required():
    with pytest.raises(ValueError):
        pl.dataset_dir({})


def test_create_overwrite_append_resume(monkeypatch, tmp_path):
    calls = []
    _patch(monkeypatch, calls)
    out = tmp_path / "DS"
    pl.generate(_cfg(out, ["CART", "ILOT"]), log=lambda *a: None)
    assert (out / "DS_CART" / "DS_CART.README").exists()

    # existing directory -> error without --overwrite
    with pytest.raises(pl.DatasetExistsError):
        pl.generate(_cfg(out, ["CART"]), log=lambda *a: None)
    # --overwrite -> warning, folder regenerated
    (out / "DS_CART" / "stale.txt").write_text("x")
    with pytest.warns(UserWarning):
        pl.generate(_cfg(out, ["CART"], overwrite=True), log=lambda *a: None)
    assert not (out / "DS_CART" / "stale.txt").exists()

    # --append refuses existing model folders, accepts new ones and marks them
    with pytest.raises(pl.DatasetExistsError):
        pl.generate(_cfg(out, ["ILOT"], mode="append"), log=lambda *a: None)
    with pytest.raises(ValueError):
        pl.generate(
            _cfg(out, ["PISN"], mode="append", **{"cosmology.H0": 67.0}), log=lambda *a: None
        )
    pl.generate(_cfg(out, ["PISN"], mode="append"), log=lambda *a: None)
    readme = (out / "DS_PISN" / "DS_PISN.README").read_text()
    assert "# APPENDED" in readme and '"APPEND"' in readme
    prov = read_provenance(next((out / "DS_PISN").glob("*HEAD.FITS.gz")))
    assert prov["APPENDED"] is True and "APPNDATE" in prov
    pq = read_provenance(next((out / "DS_PISN" / "parquet").glob("*HEAD.parquet")))
    assert pq["APPENDED"] == "True" and "APPEND_DATE" in pq
    head = pd.read_parquet(next((out / "DS_PISN" / "parquet").glob("*HEAD.parquet")))
    assert set(head["SIM_RUN_ID"]) == {
        3
    }  # runs: create, overwrite, append (refused runs are not counted)
    summ = {s["model"]: s for s in json.loads((out / "A_MODEL_SUMMARY.json").read_text())}
    assert summ["PISN"]["appended"] and not summ["ILOT"]["appended"]
    hist = (out / "A_HISTORY.TXT").read_text()
    assert "mode=append" in hist and "mode=overwrite" in hist
    meta = json.loads((out / "A_DATASET.json").read_text())
    blocks = meta["snid_blocks"]
    assert len(set(blocks.values())) == 3  # disjoint SNID ranges, stable across runs

    # forced append of an incompatible run is recorded
    pl.generate(
        _cfg(out, ["TDE"], mode="append", force_append=True, **{"cosmology.H0": 67.0}),
        log=lambda *a: None,
    )
    assert "--force-append" in (out / "A_HISTORY.TXT").read_text()

    # --resume skips complete classes and regenerates partial folders, with the same seeds
    (out / "DS_ILOT" / "DS_ILOT.README").unlink()
    calls.clear()
    pl.generate(_cfg(out, ["CART", "ILOT", "PISN"], mode="resume"), log=lambda *a: None)
    assert len(calls) == 1 and calls[0][0] == pl.class_seed(load_config()["seed"], "ILOT")
    assert calls[0][1] == blocks["ILOT"]


def test_class_seed_independent():
    a, b = pl.class_seed(1, "A"), pl.class_seed(1, "B")
    assert a != b and a == pl.class_seed(1, "A") and np.uint64(a) < 2**62


def test_negative_flux_must_match_dataset(monkeypatch, tmp_path):
    _patch(monkeypatch, [])
    out = tmp_path / "DS"
    pl.generate(_cfg(out, ["CART"], negative_flux="keep"), log=lambda *a: None)
    meta = json.loads((out / "A_DATASET.json").read_text())
    meta["fingerprint"].pop("negative_flux")  # as datasets made before the setting
    (out / "A_DATASET.json").write_text(json.dumps(meta))
    for mode in ("append", "resume"):
        with pytest.raises(ValueError, match="negative_flux"):
            pl.generate(_cfg(out, ["ILOT"], mode, negative_flux="zero"), log=lambda *a: None)
    pl.generate(_cfg(out, ["ILOT"], "append", negative_flux="keep"), log=lambda *a: None)


def test_exptime_only_in_new_datasets(monkeypatch, tmp_path):
    """New datasets store EXPTIME; datasets made before it never get it, also not with --append or --resume."""
    from astropy.table import Table

    _patch(monkeypatch, [])
    new, old = tmp_path / "NEW", tmp_path / "OLD"
    pl.generate(_cfg(new, ["CART"]), log=lambda *a: None)
    phot = pd.read_parquet(next((new / "NEW_CART" / "parquet").glob("*PHOT.parquet")))
    assert (phot["EXPTIME"] == 30.0).all()
    fits_phot = Table.read(next((new / "NEW_CART").glob("*PHOT.FITS.gz"))).to_pandas()
    assert "EXPTIME" in fits_phot

    pl.generate(_cfg(old, ["CART"]), log=lambda *a: None)
    meta = json.loads((old / "A_DATASET.json").read_text())
    meta.pop("phot_columns")  # as datasets made before EXPTIME
    (old / "A_DATASET.json").write_text(json.dumps(meta))
    pl.generate(_cfg(old, ["ILOT"], "append"), log=lambda *a: None)
    phot = pd.read_parquet(next((old / "OLD_ILOT" / "parquet").glob("*PHOT.parquet")))
    assert "EXPTIME" not in phot
    fits_phot = Table.read(next((old / "OLD_ILOT").glob("*PHOT.FITS.gz"))).to_pandas()
    assert "EXPTIME" not in fits_phot
