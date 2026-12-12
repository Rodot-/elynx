"""Export of simulated objects to a dozynki database (issue #60)."""

from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from elynx.dozynki import FLUXCAL_NJY, _points, broad_class, export_dozynki

KINDS = {
    "antares",
    "alerce",
    "fink",
    "xmatch",
    "archival",
    "babamul",
    "antares_catalogs",
    "skybot",
}


def _write_class(
    root: Path, cls: str, classid: int, snids: list[str], n_lsst_det: list[int]
) -> None:
    d = root / f"{root.name}_{cls}" / "parquet"
    d.mkdir(parents=True)
    n = len(snids)
    head = pd.DataFrame(
        {
            "SNID": snids,
            "RA": np.linspace(10, 20, n),
            "DEC": np.linspace(-30, -20, n),
            "SIM_CLASSID": classid,
            "NDET_LSST": n_lsst_det,
            "HOSTGAL_RA": np.linspace(10, 20, n) + 1e-4,
            "HOSTGAL_DEC": np.linspace(-30, -20, n),
            "HOSTGAL_DDLR": 0.5,
            "HOSTGAL_SNSEP": 0.36,
            "HOSTGAL_MAG_g": 21.0,
            "HOSTGAL_MAG_r": 20.5,
            "HOSTGAL_MAG_z": 20.0,
            "HOSTGAL_OBJID": 7.0,
            "HOSTGAL_PHOTOZ": 0.1,
            "HOSTGAL_PHOTOZ_ERR": 0.02,
            "HOSTGAL_SPECZ": -9.0,
        }
    )
    head.to_parquet(d / f"{root.name}_{cls}-0001_HEAD.parquet", index=False)
    rows = []
    for s in snids:
        rows += [
            (s, 60000.0, "g", "LSST", 4096, 100.0, 5.0),  # detection
            (s, 60001.0, "r", "LSST", 0, 2.0, 5.0),  # LSST non-detection: no alert
            (s, 60002.0, "g", "ZTF", 4096, 80.0, 10.0),  # ZTF detection
            (s, 60003.0, "r", "ZTF", 0, 1.0, 10.0),  # ZTF upper limit
            (s, 60004.0, "J", "ROMAN", 4096, 50.0, 1.0),  # other surveys are left out
        ]
    phot = pd.DataFrame(
        rows, columns=["SNID", "MJD", "BAND", "SURVEY", "PHOTFLAG", "FLUXCAL", "FLUXCALERR"]
    )
    phot.to_parquet(d / f"{root.name}_{cls}-0001_PHOT.parquet", index=False)


@pytest.fixture()
def dataset(tmp_path: Path) -> Path:
    root = tmp_path / "ELYNX_T"
    _write_class(root, "SNIa", 2222, [str(i) for i in range(1, 11)], [1] * 10)
    _write_class(root, "TDE", 2243, ["11", "12", "13"], [1, 0, 1])
    return root


def test_broad_class() -> None:
    assert broad_class(2222) == "SN-like"
    assert broad_class(2232) == "Fast" and broad_class(2243) == "Long"
    assert broad_class(1111) == "Other"


def test_points_follow_the_alert_stream(dataset: Path) -> None:
    head = pd.read_parquet(next(dataset.rglob("*SNIa-0001_HEAD.parquet"))).iloc[0]
    phot = pd.read_parquet(next(dataset.rglob("*SNIa-0001_PHOT.parquet")))
    pts = _points(head, phot[phot.SNID == head.SNID])
    assert [(p["survey"], p["kind"]) for p in pts] == [
        ("lsst", "detection"),
        ("ztf", "detection"),
        ("ztf", "upper_limit"),
    ]
    lsst = pts[0]
    assert np.isclose(lsst["diff_flux"], 100 * FLUXCAL_NJY)
    assert np.isclose(lsst["mag"], 27.5 - 2.5 * np.log10(100))
    assert np.isclose(lsst["lim_mag"], 27.5 - 2.5 * np.log10(25))
    assert pts[1]["magnr"] == 21.0 and pts[1]["distnr"] == pytest.approx(0.36)
    assert pts[2]["alert_id"] is None


def test_export_fills_every_cache_entry(dataset: Path, tmp_path: Path) -> None:
    out = tmp_path / "doz"
    res = export_dozynki(dataset, out, n_per_class=4, seed=1, log=lambda s: None)
    assert res["n_objects"] == {"SNIa": 4, "TDE": 2}  # the TDE without LSST detections is left out
    con = sqlite3.connect(out / "dozynki.sqlite")
    queue = con.execute("SELECT object_id, source, status, n_det FROM queue").fetchall()
    assert len(queue) == 6 and {q[1] for q in queue} == {"elynx"}
    assert {q[2] for q in queue} == {"pending"} and {q[3] for q in queue} == {2}
    for (oid,) in con.execute("SELECT object_id FROM queue"):
        kinds = {k for (k,) in con.execute("SELECT kind FROM cache WHERE object_id = ?", (oid,))}
        assert kinds == KINDS
    oid = "12" if ("12",) in con.execute("SELECT object_id FROM queue") else queue[-1][0]
    alerce = json.loads(
        con.execute(
            "SELECT payload FROM cache WHERE kind = 'alerce' AND object_id = ?", (oid,)
        ).fetchone()[0]
    )
    if oid in ("11", "13"):
        assert alerce["lsst"]["elynx_broad_class"]["top"] == "Long"
        assert alerce["lsst"]["elynx_class"]["probs"] == {"TDE": 1.0}
    xm = json.loads(con.execute("SELECT payload FROM cache WHERE kind = 'xmatch'").fetchone()[0])
    host = xm["host_candidates"][0]
    assert host["d_dlr"] == 0.5 and host["sep"] == pytest.approx(host["dlr"] * 0.5)
    assert host["z_spec"] is None and host["z_phot_median"] == 0.1
    # the same seed picks the same objects; an existing file is not replaced
    with pytest.raises(FileExistsError):
        export_dozynki(dataset, out, n_per_class=4, seed=1, log=lambda s: None)
    again = export_dozynki(dataset, tmp_path / "doz2", n_per_class=4, seed=1, log=lambda s: None)
    ids = [r[0] for r in sqlite3.connect(again["path"]).execute("SELECT object_id FROM queue")]
    assert sorted(ids) == sorted(q[0] for q in queue)


def test_unknown_class(dataset: Path, tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="classes not in"):
        export_dozynki(dataset, tmp_path / "x", classes=["KN"], log=lambda s: None)
    with pytest.raises(ValueError, match="not a dataset folder"):
        export_dozynki(tmp_path / "nothing", tmp_path / "x", log=lambda s: None)


@pytest.mark.skipif(
    not os.environ.get("DOZYNKI_REPO"), reason="set DOZYNKI_REPO to a dozynki checkout"
)
def test_dozynki_opens_it_without_network(dataset: Path, tmp_path: Path) -> None:
    """dozynki's own code reads every object from the cache (no broker is asked)."""
    import subprocess
    import sys

    res = export_dozynki(dataset, tmp_path / "doz", n_per_class=3, log=lambda s: None)
    script = Path(__file__).parent / "dozynki_check.py"
    run = subprocess.run(
        [sys.executable, "-I", str(script), os.environ["DOZYNKI_REPO"], str(res["path"])],
        capture_output=True,
        text=True,
        check=False,
    )
    assert run.returncode == 0, run.stderr[-2000:]
    assert "no network calls made" in run.stdout
