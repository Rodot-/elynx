"""Data exports from the page: plan, warnings before replacing, permissions, starting a run."""

import pytest
from elynx_interactive.data import Dataset
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient

import elynx
from elynx import runs

TOKEN, AGENT = "t", "a"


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


def test_formats_and_preview(clients, tiny):
    user, _, _, tmp = clients
    f = user.get("/api/exports/data/formats").json()
    assert {x["key"] for x in f["formats"]} == {"hats", "dozynki", "alerts", "seldon"}
    assert f["folder"].endswith("exports/data")
    snids = [str(s) for s in Dataset(tiny).column("SNID")[:5]]
    p = user.post(
        "/api/exports/data/preview",
        json={"dataset": 0, "snids": snids, "formats": ["alerts"], "name": "sel"},
    ).json()
    assert p["steps"] == ["subset", "alerts"] and p["objects"] == 5
    assert p["argv"][:2] == ["export-selection", str(tiny)]
    assert "--ids" in p["argv"] and p["folder"] == str((tmp / "out/exports/data/sel").resolve())
    assert p["disk_bytes"] > 0 and p["existing"] == []
    whole = user.post(
        "/api/exports/data/preview", json={"dataset": 0, "formats": ["alerts"], "name": "all"}
    ).json()
    assert whole["steps"] == ["alerts"] and "--ids" not in whole["argv"]
    for bad in (
        {"formats": [], "name": "x"},
        {"formats": ["nope"], "name": "x"},
        {"formats": ["alerts"], "name": "../x"},
        {"formats": ["alerts"], "name": "x", "snids": []},
    ):
        assert (
            user.post("/api/exports/data/preview", json={"dataset": 0, **bad}).status_code == 400
        )


def test_start_needs_box_confirmation_and_warns_before_replacing(clients, tiny):
    user, agent, started, tmp = clients
    body = {"dataset": 0, "snids": ["1", "2"], "formats": ["alerts"], "name": "sel"}
    assert agent.post("/api/exports/data", json={**body, "confirmed": True}).status_code == 403
    assert user.post("/api/exports/data", json=body).status_code == 400  # not confirmed
    r = user.post("/api/exports/data", json={**body, "confirmed": True}).json()
    assert r["run_id"] == "fake" and started[-1][0] == "export-selection"
    folder = tmp / "out/exports/data/sel"
    assert (folder / "selection_ids.txt").read_text().split() == ["1", "2"]
    # a folder from something else: the page is told first, and replacing needs the second box
    (folder / "ALERTS").mkdir()
    r = user.post("/api/exports/data", json={**body, "confirmed": True}).json()
    assert r["exists"] is True and r["existing"] == ["ALERTS"]
    user.put("/api/settings/agents", json={"values": {"enabled": True, "data_exports": True}})
    assert agent.post("/api/exports/data", json={**body, "confirmed": True}).json()["exists"]
    r = agent.post("/api/exports/data", json={**body, "confirmed": True, "overwrite": True})
    assert r.status_code == 403 and r.json()["detail"].endswith("delete_overwrite")
    r = user.post("/api/exports/data", json={**body, "confirmed": True, "overwrite": True}).json()
    assert started[-1][-1] == "--overwrite" and r["run_id"] == "fake"
