"""Assistants: their own token, permissions from the Settings page, view control and the log."""

import json
import os
import stat

import pytest
from elynx_interactive import builder, permissions
from elynx_interactive.server import create_app
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient

TOKEN, AGENT = "t", "a"


@pytest.fixture(autouse=True)
def _dirs(tmp_path, monkeypatch):
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.setenv("ELYNX_SETTINGS_DIR", str(tmp_path / "settings"))
    monkeypatch.setattr(builder, "run_files_dir", lambda: tmp_path / "run_files")


@pytest.fixture
def app():
    return create_app([], TOKEN, agent_token=AGENT)


@pytest.fixture
def user(app):
    return TestClient(app, headers={"x-elynx-token": TOKEN})


@pytest.fixture
def agent(app):
    return TestClient(app, headers={"x-elynx-agent-token": AGENT})


def _routes(app):
    out = []
    for r in app.routes:
        if isinstance(r, APIRoute):
            for m in r.methods:
                if m not in ("GET", "HEAD"):
                    out.append(f"{m} {r.path}")
    return out


def test_every_action_has_a_permission(app):
    """A new POST/PUT route must be in permissions.ROUTES (read, view, user only or boxes)."""
    routes = _routes(app)
    missing = [r for r in routes if r not in permissions.ROUTES]
    assert missing == [], f"add these to permissions.ROUTES: {missing}"
    stale = [r for r in permissions.ROUTES if r not in routes]
    assert stale == [], f"no such routes any more: {stale}"
    for need in permissions.ROUTES.values():
        if isinstance(need, list):
            assert need and set(need) <= set(permissions.KEYS)
        else:
            assert need in ("read", "view", "user only")


def test_wrong_agent_token_is_refused(app):
    c = TestClient(app, headers={"x-elynx-agent-token": "wrong"})
    assert c.get("/api/info").status_code == 401


def test_agent_reads_but_cannot_write_by_default(agent, user):
    assert agent.get("/api/info").json()["agent"] is True
    assert user.get("/api/info").json()["agent"] is False
    assert agent.get("/api/runs").status_code == 200
    assert agent.post("/api/builder/check", json={"form": {}}).status_code == 200
    calls = {
        "/api/builder/save": {"form": {}, "name": "x"},
        "/api/launch": {"command": "generate", "values": {}, "confirmed": True},
        "/api/runs/none/cancel": {"mode": "now"},
        "/api/runs/none/resume": {},
    }
    for path, body in calls.items():
        r = agent.post(path, json=body)
        assert r.status_code == 403, path
        assert r.json()["detail"].startswith("permission denied: ")
    log = user.get("/api/settings/agents/log").json()
    assert sum(e["outcome"] == "refused" for e in log) == 4


def test_boxes_allow_exactly_what_they_say(agent, user, tmp_path):
    # the main box alone allows nothing
    user.put("/api/settings/agents", json={"values": {"enabled": True}})
    assert agent.post("/api/builder/save", json={"form": {}, "name": "x"}).status_code == 403
    # edit_run_files: saving works, replacing still needs delete_overwrite
    user.put("/api/settings/agents", json={"values": {"edit_run_files": True}})
    r = agent.post("/api/builder/save", json={"form": {}, "name": "x"})
    assert r.status_code == 200 and (tmp_path / "run_files" / "x.yaml").is_file()
    body = {"form": {}, "name": "x", "overwrite": True}
    assert agent.post("/api/builder/save", json=body).json()["detail"].endswith("delete_overwrite")
    # dataset runs and benchmark runs are separate boxes
    start = {"command": "bench classify", "values": {}, "confirmed": True}
    assert agent.post("/api/launch", json=start).json()["detail"].endswith("start_benchmark_runs")
    # unticking the main box takes everything back
    user.put("/api/settings/agents", json={"values": {"enabled": False}})
    assert agent.post("/api/builder/save", json={"form": {}, "name": "y"}).status_code == 403
    helped = agent.get("/api/agent/help").json()
    assert helped["allowed_now"] == [] and helped["main_switch"] is False


def test_agent_can_never_change_settings(agent, user):
    r = agent.put(
        "/api/settings/agents", json={"values": {"enabled": True, "latex_exports": True}}
    )
    assert r.status_code == 403
    assert user.get("/api/settings/agents").json()["values"]["enabled"] is False
    assert agent.post("/api/view/current", json={"view": {}}).status_code == 403
    assert user.put("/api/settings/agents", json={"values": {"nope": True}}).status_code == 400
    assert user.put("/api/settings/agents", json={"values": {"enabled": "yes"}}).status_code == 400


def test_view_control_and_refusals_reach_open_pages(agent, user):
    user.post("/api/view/current", json={"view": {"page": "runs"}})
    assert agent.get("/api/view").json()["view"] == {"page": "runs"}
    with user.stream("GET", "/api/live?once=true") as r:
        r.read()  # connect first: messages after this are sent
    assert agent.put("/api/view", json={"view": {"page": "benchmarks"}, "note": "T9"}).json()
    agent.post("/api/launch", json={"command": "generate", "values": {}, "confirmed": True})
    bus = [(k, p) for _, k, p in user.app.state.bus["items"]]
    assert ("view", {"view": {"page": "benchmarks"}, "note": "T9", "by": "assistant"}) in bus
    refused = [p for k, p in bus if k == "notice"]
    assert refused and refused[0]["permission"] == "start_dataset_runs"
    assert "Start dataset runs" in refused[0]["text"]


def test_connection_file_only_for_this_user():
    p = permissions.write_connection("http://127.0.0.1:1", "secret")
    assert stat.S_IMODE(os.stat(p).st_mode) == 0o600
    d = json.loads(p.read_text())
    assert d["token"] == "secret" and d["header"] == "X-Elynx-Agent-Token"
    permissions.remove_connection()
    assert not p.exists()


def test_skill_ships_with_the_package():
    from importlib import resources

    text = resources.files("elynx_interactive").joinpath("agent/SKILL.md").read_text()
    assert text.startswith("---\nname: elynx-dashboard")
    assert "permission denied" in text and "X-Elynx-Agent-Token" in text
