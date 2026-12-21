"""The Runs page's API: run list, one run's progress, log tail and the live channel."""

import json

import pytest
from elynx_interactive import live
from elynx_interactive.server import create_app
from fastapi.testclient import TestClient

from elynx import runs

TOKEN = "t"


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("ELYNX_NO_RUN_REGISTRY", raising=False)
    monkeypatch.delenv("ELYNX_RUN_ID", raising=False)


@pytest.fixture
def client():
    return TestClient(create_app([], TOKEN), headers={"x-elynx-token": TOKEN})


def _generate_run(out):
    """A finished generate run with two classes, one step event and a log."""
    with runs.track(["generate", "-o", str(out)]) as r:
        runs.event(
            "class_start", cls="A", target=10, index=1, total=2, message="[A] started (1/2)"
        )
        runs.event("progress", cls="A", accepted=10, target=10, message="[A] 10/10")
        runs.event("class_done", cls="A", written=10, simulated=40, message="[A] done")
        runs.event(
            "class_start", cls="B", target=20, index=2, total=2, message="[B] started (2/2)"
        )
        runs.event("progress", cls="B", accepted=5, target=20, message="[B] 5/20")
        mid = live.progress(r.events())
        (r.folder / "log.txt").write_text("line 1\nline 2\n")
    return r, mid


def test_progress_from_class_events(tmp_path):
    r, mid = _generate_run(tmp_path / "DS")
    # class A done, class B a quarter done: (1 + 0.25) / 2
    assert mid["fraction"] == pytest.approx(0.625)
    assert [c["cls"] for c in mid["classes"]] == ["A", "B"]
    assert mid["classes"][0]["done"] and not mid["classes"][1]["done"]
    assert live.progress(r.events(), elapsed=100.0)["left_s"] == pytest.approx(60.0)


def test_progress_from_steps_and_results(tmp_path):
    with runs.track(["bench", "classify", "-o", str(tmp_path / "B")]) as r:
        runs.step("fine lc seed 0", 1, 4)
        runs.step("fine lc seed 1", 2, 4)
        runs.event("results", folder=str(tmp_path / "B" / "T3"), message="results written")
    p = live.progress(r.events())
    assert p["fraction"] == pytest.approx(0.25)  # step 2 started: 1 of 4 done
    assert p["step"]["step"] == "fine lc seed 1" and p["steps"] == 2
    assert p["results"] == [str(tmp_path / "B" / "T3")]


def test_benchmark_steps_report_through_elynx(tmp_path):
    from elynx_data.benchmarks.progress import Steps

    with runs.track(["bench", "regress", "-o", str(tmp_path / "B")]) as r:
        steps = Steps("T5", total=2)
        steps("z lc seed 0")
        steps("z lc seed 1")
    ev = [e for e in r.events() if e["kind"] == "step"]
    assert [(e["test"], e["index"], e["total"]) for e in ev] == [("T5", 1, 2), ("T5", 2, 2)]
    # outside a recorded run it does nothing
    Steps("T5", 1)("nothing recorded")


def test_runs_list_and_detail(client, tmp_path):
    r, _ = _generate_run(tmp_path / "DS")
    lst = client.get("/api/runs").json()
    assert lst["registry"].endswith("runs")
    (x,) = lst["runs"]
    assert x["id"] == r.id and x["state"] == "finished" and not x["active"]
    assert x["kind"] == "generate" and x["folder"] == str((tmp_path / "DS").resolve())
    d = client.get(f"/api/runs/{r.id}").json()
    assert d["progress"]["class_total"] == 2 and d["resources"] is None
    assert [c["title"] for c in d["commands"]] == ["Details in a terminal", "Follow the log"]
    assert d["events"][-1]["kind"] == "end"
    assert client.get("/api/runs/nope").status_code == 404


def test_log_tail_with_offsets(client, tmp_path):
    r, _ = _generate_run(tmp_path / "DS")
    first = client.get(f"/api/runs/{r.id}/log").json()
    assert first["text"] == "line 1\nline 2\n" and first["skipped"] == 0
    with open(r.folder / "log.txt", "a") as f:
        f.write("line 3\n")
    nxt = client.get(f"/api/runs/{r.id}/log", params={"offset": first["offset"]}).json()
    assert nxt["text"] == "line 3\n"
    # a long log: only its end comes back, and the rest is counted
    (r.folder / "log.txt").write_text("x" * (live.LOG_BYTES + 100))
    big = live.log_tail(r.id)
    assert len(big["text"]) == live.LOG_BYTES and big["skipped"] == 100


def test_live_channel_sends_runs_run_and_log(client, tmp_path):
    r, _ = _generate_run(tmp_path / "DS")
    text = client.get("/api/live", params={"run": r.id, "once": True}).text
    events = {}
    for block in text.strip().split("\n\n"):
        lines = dict(line.split(": ", 1) for line in block.splitlines() if ": " in line)
        if "event" in lines:
            events[lines["event"]] = json.loads(lines["data"])
    assert set(events) == {"runs", "run", "log"}
    assert events["runs"][0]["id"] == r.id and events["run"]["id"] == r.id
    assert events["log"]["text"].startswith("line 1")
    bad = client.get("/api/live", params={"run": "nope", "once": True}).text
    assert "event: error" in bad


def test_live_run_shows_resources_and_cancel(client, tmp_path):
    with runs.track(["generate", "-o", str(tmp_path / "DS")]) as r:
        d = client.get(f"/api/runs/{r.id}").json()
        assert d["active"] and d["state"] == "running"
        res = d["resources"]
        assert res["rss_mb"] > 0 and res["processes"] >= 1
        titles = [c["title"] for c in d["commands"]]
        assert "Cancel" in titles and "Cancel after the current class" in titles


def test_live_api_needs_the_token(tmp_path):
    c = TestClient(create_app([], TOKEN))
    assert c.get("/api/runs").status_code == 401
    assert c.get("/api/live", params={"once": True}).status_code == 401
