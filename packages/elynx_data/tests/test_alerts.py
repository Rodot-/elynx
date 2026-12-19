"""LSST alerts and DIA tables in ELAsTiCC's format (issue #35)."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from conftest import write_dataset

fastavro = pytest.importorskip("fastavro")

from elynx_data.alerts import (  # noqa: E402
    FLUXCAL_TO_NJY,
    ID_STRIDE,
    alert_schema,
    write_alerts,
)

MODELS = {"SNIa-SALT3": (2222, 12, None), "TDE": (2243, 8, 40)}


@pytest.fixture
def ds(tmp_path):
    """A small dataset with positions, host columns and missing-value placeholders."""
    ddir = write_dataset(tmp_path, "AL_DS", new_style=True, seed=5, models=MODELS)
    rng = np.random.default_rng(0)
    for f in sorted(ddir.glob("*/parquet/*_HEAD.parquet")):
        h = pd.read_parquet(f)
        h["RA"] = rng.uniform(0, 360, len(h))
        h["DEC"] = rng.uniform(-60, 0, len(h))
        h["MWEBV"] = 0.03
        h["REDSHIFT_FINAL"] = h["SIM_REDSHIFT_CMB"]
        h["SIM_PEAKMJD"] = 60100.0
        h.to_parquet(f, index=False)
    return ddir


def _read(path):
    with open(path, "rb") as fh:
        return list(fastavro.reader(fh))


def _lsst(ddir):
    p = pd.concat(pd.read_parquet(f) for f in sorted(ddir.glob("*/parquet/*_PHOT.parquet")))
    return p[p["SURVEY"] == "LSST"]


def test_schema_matches_elasticc_v0_9_1():
    """Same parsing canonical form as ELAsTiCC's alert_schema files (checked 2026-12-19)."""
    from fastavro.schema import expand_schema, fingerprint, to_parsing_canonical_form

    form = to_parsing_canonical_form(expand_schema(fastavro.parse_schema(alert_schema())))
    assert fingerprint(form, "CRC-64-AVRO") == "5919ec744b503370"


def test_alerts_one_per_detection_with_history(ds, tmp_path):
    out = tmp_path / "alerts_out"
    m = write_alerts(ds, out, history_days=60.0)
    lsst = _lsst(ds)
    n_det = int(((lsst["PHOTFLAG"] & 4096) > 0).sum())
    assert m["counts"]["alerts"] == n_det
    assert m["counts"]["sources"] == n_det
    files = sorted((out / "alerts").glob("*.avro"))
    assert len(files) == m["nights"]
    alerts = []
    for f in files:
        recs = _read(f)
        t = [r["diaSource"]["midPointTai"] for r in recs]
        assert t == sorted(t)  # time order within a night
        assert all(math.floor(x - 0.5) == int(f.stem) for x in t)
        alerts += recs
    assert len(alerts) == n_det
    assert len({a["alertId"] for a in alerts}) == n_det
    for a in alerts:
        src, t = a["diaSource"], a["diaSource"]["midPointTai"]
        assert a["alertId"] == src["diaSourceId"]
        assert (
            src["diaSourceId"] // ID_STRIDE == src["diaObjectId"] == a["diaObject"]["diaObjectId"]
        )
        for p in a["prvDiaSources"] + a["prvDiaForcedSources"]:
            assert t - 60.0 <= p["midPointTai"] < t
    # the history is complete: every earlier LSST point of the object within 60 days
    a = max(alerts, key=lambda r: len(r["prvDiaForcedSources"]))
    obj = lsst[lsst["SNID"].astype(int) == a["diaObject"]["diaObjectId"]]
    t = a["diaSource"]["midPointTai"]
    assert len(a["prvDiaForcedSources"]) == int(((obj.MJD < t) & (obj.MJD >= t - 60)).sum())


def test_tables_ids_units_and_nulls(ds, tmp_path):
    out = tmp_path / "a"
    write_alerts(ds, out, flux_unit="nJy", alerts=False)
    assert not (out / "alerts").exists()
    forced = pd.read_parquet(out / "DiaForcedSource")
    src = pd.read_parquet(out / "DiaSource")
    obj = pd.read_parquet(out / "DiaObject")
    truth = pd.read_parquet(out / "Truth")
    lsst = _lsst(ds)
    lsst = lsst[lsst["SNID"].astype(int).isin(obj["diaObjectId"])]
    assert len(forced) == len(lsst)
    assert set(obj["diaObjectId"]) == set(truth["diaObjectId"])
    assert forced["diaForcedSourceId"].is_unique
    assert set(src["diaSourceId"]) <= set(forced["diaForcedSourceId"])
    # k counts each object's LSST points in time order
    f = forced.sort_values(["diaObjectId", "midPointTai"])
    k = f["diaForcedSourceId"] - f["diaObjectId"] * ID_STRIDE
    assert (k.to_numpy() == f.groupby("diaObjectId").cumcount().to_numpy()).all()
    # nJy: FLUXCAL * 36.3
    one = lsst.sort_values(["SNID", "MJD"]).iloc[0]
    row = f.iloc[0]
    assert row["psFlux"] == pytest.approx(one["FLUXCAL"] * FLUXCAL_TO_NJY, rel=1e-6)
    # placeholders become nulls; columns elynx doesn't have are null
    assert obj["hostgal_zspec"].isna().all()  # -9 in the dataset
    assert obj["hostgal_mag_r"].isna().any() and obj["hostgal_mag_r"].notna().any()
    assert obj["hostgal2_ra"].isna().all() and obj["hostgal_zphot_q050"].isna().all()
    assert set(truth["classId"]) == {2222, 2243}


def test_refuses_to_overwrite_and_checks_inputs(ds, tmp_path):
    out = tmp_path / "a"
    write_alerts(ds, out, alerts=False, classes=["TDE"])
    keep = out / "notes.txt"
    keep.write_text("mine")
    with pytest.raises(FileExistsError):
        write_alerts(ds, out, alerts=False)
    m = write_alerts(ds, out, alerts=False, overwrite=True)
    assert keep.read_text() == "mine"  # only our own output is replaced
    assert json.loads((out / "manifest.json").read_text())["classes"] == m["classes"]
    with pytest.raises(ValueError, match="not in"):
        write_alerts(ds, tmp_path / "b", classes=["Nope"])
    with pytest.raises(ValueError, match="flux_unit"):
        write_alerts(ds, tmp_path / "c", flux_unit="mag")
