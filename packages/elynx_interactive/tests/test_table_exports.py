"""Explorer table exports (#154 part 3): rows, faded objects, fillers, files, permissions, CLI."""

import json
import time

import numpy as np
import pandas as pd
import pytest
from astropy.table import Table
from elynx_interactive import tables
from elynx_interactive.data import Dataset
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient
from typer.testing import CliRunner

import elynx
from elynx import runs
from elynx.cli import app as cli

TOKEN, AGENT = "t", "a"
VIEW = {
    "x": "REDSHIFT_FINAL", "y": "HOSTGAL_LOGMASS",
    "filters": [{"column": "REDSHIFT_FINAL", "max": 0.5, "state": "faded"}],
    "computed": [{"name": "z2", "op": "*", "a": "REDSHIFT_FINAL", "b": 2}],
}  # fmt: skip


@pytest.fixture
def clients(tiny, tmp_path, monkeypatch):
    monkeypatch.setattr(elynx, "OUTPUT_DIR", tmp_path / "out")
    started = []
    monkeypatch.setattr(runs, "start", lambda argv, **kw: started.append(argv) or
                        runs.Run(tmp_path / "state" / "runs" / "fake"))  # fmt: skip
    app = create_app([tiny], TOKEN, agent_token=AGENT)
    user = TestClient(app, headers={"x-elynx-token": TOKEN})
    agent = TestClient(app, headers={"x-elynx-agent-token": AGENT})
    return user, agent, started, tmp_path


def spec(tiny, **kw):
    cols = ["SNID", "MODEL", "REDSHIFT_FINAL", "z2"]
    return {"dataset": str(tiny), "view": VIEW, "columns": cols, **kw}


def test_rows_faded_and_files(tiny, tmp_path):
    d = Dataset(tiny)
    z = d.column("REDSHIFT_FINAL").astype(float)
    t = tables.frame(d, spec(tiny))
    assert len(t) == int((z <= 0.5).sum()) and list(t.columns) == [
        "SNID",
        "MODEL",
        "REDSHIFT_FINAL",
        "z2",
    ]
    assert np.allclose(t["z2"], 2 * t["REDSHIFT_FINAL"])
    both = tables.frame(d, spec(tiny, include_faded=True))
    assert len(both) == len(z) and both["FADED"].sum() == int((z > 0.5).sum())
    p = tables.plan(d, spec(tiny, include_faded=True), tmp_path, ["csv"])
    assert p["rows"] == len(z) and p["mode"] == "direct"
    assert any("adds" in w for w in p["warnings"])  # faded objects warned about
    nofilter = tables.plan(
        d,
        {**spec(tiny), "view": {"x": "REDSHIFT_FINAL", "y": "HOSTGAL_LOGMASS"}},
        tmp_path,
        ["csv"],
    )
    assert any("No filter" in w for w in nofilter["warnings"])
    steps = []
    files = tables.write(
        d, spec(tiny), tmp_path / "t", list(tables.FORMATS), progress=lambda s, f: steps.append(f)
    )
    assert {f.name for f in files} == {
        "table.csv",
        "table.parquet",
        "table.fits",
        "table.ecsv",
        "view.json",
        "README.md",
    }
    assert steps[-1] == 1.0 and steps == sorted(steps)
    for name, read in [("table.csv", pd.read_csv), ("table.parquet", pd.read_parquet)]:
        assert len(read(tmp_path / "t" / name)) == len(t)
    for name in ("table.fits", "table.ecsv"):
        assert len(Table.read(tmp_path / "t" / name)) == len(t)
    assert "z2` = REDSHIFT_FINAL" in (tmp_path / "t/README.md").read_text()
    with pytest.raises(FileExistsError):
        tables.write(d, spec(tiny), tmp_path / "t", ["csv"])
    with pytest.raises(ValueError, match="unknown columns"):
        tables.frame(d, {**spec(tiny), "columns": ["NOPE"]})


def test_missing_values(tiny, monkeypatch):
    from elynx_interactive import viewdata

    real = viewdata.View.column

    def with_fillers(self, name):  # host mass -999 (no host) for every third object
        a = real(self, name)
        if name == "HOSTGAL_LOGMASS":
            a = a.astype(float).copy()
            a[::3] = -999.0
        return a

    monkeypatch.setattr(viewdata.View, "column", with_fillers)
    d = Dataset(tiny)
    base = {**spec(tiny), "view": {"x": "REDSHIFT_FINAL"}, "columns": ["HOSTGAL_LOGMASS"]}
    kept = tables.frame(d, base)["HOSTGAL_LOGMASS"]
    empty = tables.frame(d, {**base, "missing_empty": True})["HOSTGAL_LOGMASS"]
    assert (kept == -999).sum() > 0
    assert empty.isna().sum() == (kept == -999).sum() and not (empty == -999).any()


def test_api_progress_permissions_and_overwrite(clients, tiny):
    user, agent, started, tmp = clients
    body = {
        "dataset": 0,
        "view": VIEW,
        "columns": ["SNID", "z2"],
        "formats": ["csv", "parquet"],
        "name": "tab",
    }
    p = user.post("/api/exports/table/preview", json=body).json()
    assert (
        p["mode"] == "direct" and p["folder"].endswith("exports/tables/tab") and not p["existing"]
    )
    assert agent.post("/api/exports/table", json={**body, "confirmed": True}).status_code == 403
    assert user.post("/api/exports/table", json=body).status_code == 400  # not confirmed
    r = user.post("/api/exports/table", json={**body, "confirmed": True}).json()
    for _ in range(100):
        j = user.get(f"/api/exports/table/jobs/{r['job']}").json()
        if j["state"] != "running":
            break
        time.sleep(0.05)
    assert j["state"] == "finished" and j["fraction"] == 1.0, j
    assert user.post("/api/exports/table/preview", json=body).json()["existing"] == [
        "table.csv",
        "table.parquet",
    ]
    r = user.post("/api/exports/table", json={**body, "confirmed": True}).json()
    assert r["exists"] is True
    user.put("/api/settings/agents", json={"values": {"enabled": True, "data_exports": True}})
    r = agent.post("/api/exports/table", json={**body, "confirmed": True, "overwrite": True})
    assert r.status_code == 403 and r.json()["detail"].endswith("delete_overwrite")
    # large tables run in the background as `elynx export-table`
    tables.DIRECT_CELLS, old = 1, tables.DIRECT_CELLS
    try:
        r = user.post("/api/exports/table", json={**body, "name": "big", "confirmed": True}).json()
    finally:
        tables.DIRECT_CELLS = old
    assert r["run_id"] == "fake" and started[-1][0] == "export-table"
    assert json.loads((tmp / "out/exports/tables/big/view.json").read_text())["columns"] == [
        "SNID",
        "z2",
    ]
    for bad in ({"columns": []}, {"formats": ["xls"]}, {"name": "../x"}):
        assert user.post("/api/exports/table/preview", json={**body, **bad}).status_code == 400


def test_cli_remakes_and_switches_dataset(tiny, tmp_path):
    d = Dataset(tiny)
    tables.write(d, spec(tiny), tmp_path / "a", ["csv"])
    a, b = tmp_path / "a", tmp_path / "b"
    args = ["export-table", str(a / "view.json"), "-o", str(b), "-f", "parquet", "-d", str(tiny)]
    r = CliRunner().invoke(cli, args)
    assert r.exit_code == 0, r.output
    assert len(pd.read_parquet(tmp_path / "b/table.parquet")) == len(
        pd.read_csv(tmp_path / "a/table.csv")
    )


def test_browse_missing_folder(clients):
    user, _, _, tmp = clients
    r = user.get(
        "/api/browse", params={"path": str(tmp / "new/deeper"), "missing_ok": True}
    ).json()
    assert (
        r["missing"] is True and r["path"] == str(tmp / "new/deeper") and r["parent"] == str(tmp)
    )
    assert user.get("/api/browse", params={"path": str(tmp / "new")}).status_code == 404
