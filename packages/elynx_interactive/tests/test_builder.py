"""The run builder's API: settings form, checks, saving, previews, starting and run controls."""

import json
import subprocess
import sys
import time

import pytest
import yaml
from elynx_interactive import builder
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient

from elynx import CONFIG_DIR, estimate, runs, schema

TOKEN = "t"


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("ELYNX_NO_RUN_REGISTRY", raising=False)
    monkeypatch.delenv("ELYNX_RUN_ID", raising=False)
    monkeypatch.setattr(builder, "run_files_dir", lambda: tmp_path / "run_files")


@pytest.fixture
def client():
    return TestClient(create_app([], TOKEN), headers={"x-elynx-token": TOKEN})


def test_every_command_is_in_the_builder_or_left_out_on_purpose():
    """A new CLI command must be startable from the page or listed in LEFT_OUT with a reason."""
    cmds = builder.all_commands()
    can = set(builder.launchable())
    missing = [c for c in cmds if c not in can and c not in builder.LEFT_OUT]
    assert missing == [], f"add these to builder.LAUNCHABLE or builder.LEFT_OUT: {missing}"
    stale = [c for c in builder.LEFT_OUT if c not in cmds]
    assert stale == [], f"no such commands any more: {stale}"
    assert {"generate", "add-survey", "add-spectra", "bench classify"} <= can


def test_every_setting_is_in_the_form(client):
    info = client.get("/api/builder/info").json()
    keys = {s["key"] for s in info["settings"]}
    assert keys == set(schema.by_key())
    assert {s["group"] for s in info["settings"]} <= set(info["groups"])
    assert info["caps"]["nice"] == 10 and info["caps"]["cpus"] >= 1
    kinds = {s["kind"] for s in info["sources"]}
    assert {"empty", "shipped"} <= kinds


def test_every_option_of_a_launchable_command_has_a_field():
    for name in builder.launchable():
        form = builder.command_form(name)
        for p in form["params"]:
            assert p["flag"] or p["argument"], (name, p)
            assert p["type"] in ("bool", "choice", "path", "int", "float", "str"), (name, p)


def test_load_check_and_save(client, tmp_path):
    src = {"kind": "shipped", "path": str(CONFIG_DIR / "runs" / "test_100.yaml")}
    r = client.post("/api/builder/load", json=src).json()
    assert r["config"] == yaml.safe_load(open(src["path"]))
    form = {**r["form"], "redshift.max": "0.5", "format": "csv", "classes": "[TDE, SLSN-I]"}
    c = client.post("/api/builder/check", json={"form": form, "start": r["config"]}).json()
    assert any(p.startswith("format:") for p in c["problems"])
    assert {"key": "redshift.max", "old": "(not set)", "new": 0.5} in c["diff"]
    assert "redshift:" in c["yaml"]
    form["format"] = "parquet"
    c = client.post("/api/builder/check", json={"form": form, "start": r["config"]}).json()
    assert c["problems"] == []
    assert c["estimate"]["objects"] == 200 and c["estimate"]["disk_bytes"][0] > 0
    s = client.post("/api/builder/save", json={"form": form, "name": "mine"}).json()
    saved = yaml.safe_load(open(s["path"]))
    assert saved["redshift"]["max"] == 0.5 and saved["classes"] == ["TDE", "SLSN-I"]
    again = client.post("/api/builder/save", json={"form": form, "name": "mine"}).json()
    assert again["exists"] and "path" not in again
    replace = {"form": form, "name": "mine", "overwrite": True}
    assert client.post("/api/builder/save", json=replace).status_code == 200
    bad_name = client.post("/api/builder/save", json={"form": form, "name": "../x"})
    assert bad_name.status_code == 400
    # a start point that isn't listed is refused
    assert (
        client.post("/api/builder/load", json={"kind": "saved", "path": "/etc/passwd"}).status_code
        == 404
    )


def test_form_round_trip():
    cfg = yaml.safe_load(open(CONFIG_DIR / "runs" / "training.yaml"))
    back, problems = builder.from_form(builder.to_form(cfg))
    assert problems == [] and back == cfg
    on, _ = builder.from_form({"spectra.visits": "all"})
    assert on == {"spectra": {"visits": "all"}}
    off, _ = builder.from_form({"spectra": "null", "spectra.visits": "all"})
    assert off == {"spectra": None}


def test_build_argv():
    argv = builder.build_argv("generate", {
        "output_dir": "/d/DS", "config": "/d/r.yaml", "classes": ["TDE", "KN_K17"], "n": "5",
        "overwrite": True, "resume": False, "seed": "",
    })  # fmt: skip
    assert argv == ["generate", "--output-dir", "/d/DS", "--config", "/d/r.yaml", "--class", "TDE",
                    "--class", "KN_K17", "--n", "5", "--overwrite"]  # fmt: skip
    with pytest.raises(ValueError, match="needed"):
        builder.build_argv("generate", {})
    with pytest.raises(ValueError, match="unknown"):
        builder.build_argv("generate", {"output_dir": "x", "nope": 1})
    with pytest.raises(ValueError, match="can't be started"):
        builder.build_argv("export-hats", {})


def test_preview_and_launch_need_confirmation(client, tmp_path, monkeypatch):
    body = {"command": "generate", "values": {"output_dir": str(tmp_path / "DS"), "n": 3,
            "classes": ["TDE"]}, "caps": {"memory": "2G", "cpus": 1, "nice": 12}}  # fmt: skip
    p = client.post("/api/launch/preview", json=body).json()
    assert p["argv"][:3] == ["generate", "--output-dir", str(tmp_path / "DS")]
    assert p["command"].startswith("elynx runs start --memory 2G --cpus 1 --nice 12 -- generate")
    assert p["estimate"]["objects"] == 3
    assert client.post("/api/launch", json=body).status_code == 400  # not confirmed
    started = []
    monkeypatch.setattr(runs, "start", lambda argv, **kw: started.append((argv, kw)) or
                        runs.Run(tmp_path / "state" / "runs" / "fake"))  # fmt: skip
    r = client.post("/api/launch", json={**body, "confirmed": True}).json()
    assert r["run_id"] == "fake"
    assert started[0][1] == {"memory": "2G", "cpus": 1.0, "nice": 12}


def test_cancel_and_resume_buttons(client, tmp_path):
    """A real child process: cancel it from the API, then resume asks for a new run."""
    code = (
        "import sys,time; from elynx import runs\n"
        "with runs.track(['generate','-o',sys.argv[1]]):\n"
        "    runs.event('class_done', cls='A', written=1, simulated=2, seconds=1.0, jobs=1)\n"
        "    time.sleep(60)\n"
    )
    out = str(tmp_path / "DS")
    p = subprocess.Popen([sys.executable, "-c", code, out])
    try:
        for _ in range(100):
            rs = runs.all_runs()
            if rs and rs[0].state() == "running":
                break
            time.sleep(0.1)
        run = runs.all_runs()[0]
        assert client.post(f"/api/runs/{run.id}/cancel", json={"mode": "bad"}).status_code == 400
        msg = client.post(f"/api/runs/{run.id}/cancel", json={"mode": "now"}).json()["message"]
        assert "cancelled" in msg
        p.wait(timeout=30)
    finally:
        p.kill()
    started = []
    orig = runs.start
    runs.start = lambda argv, **kw: started.append((argv, kw)) or runs.Run(tmp_path / "x")
    try:
        r = client.post(f"/api/runs/{run.id}/resume", json={"caps": {"nice": 15}}).json()
    finally:
        runs.start = orig
    assert started[0][0] == ["generate", "-o", out, "--resume"]
    assert started[0][1]["nice"] == 15 and r["command"].endswith("--resume")
    # the measured time per object of class A is used by later estimates
    assert estimate.measured_class_seconds()["A"]["worker_seconds"] == pytest.approx(1.0)
    st = json.loads((run.folder / "status.json").read_text())
    assert st["state"] == "cancelled"
