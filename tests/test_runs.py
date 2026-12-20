"""Run registry (``elynx runs``): records, folder lock, cancel from another process, resume."""

import json
import os
import subprocess
import sys
import time

import pytest

from elynx import runs


@pytest.fixture(autouse=True)
def _state(tmp_path, monkeypatch):
    monkeypatch.setenv("ELYNX_STATE_DIR", str(tmp_path / "state"))
    monkeypatch.delenv("ELYNX_NO_RUN_REGISTRY", raising=False)
    monkeypatch.delenv("ELYNX_RUN_ID", raising=False)


def test_untracked_commands_are_not_recorded():
    with runs.track(["inspect", "x"]) as r:
        assert r is None
    with runs.track(["generate", "--help"]) as r:
        assert r is None
    assert runs.all_runs() == []


def test_track_records_start_events_and_end(tmp_path):
    out = tmp_path / "DS"
    with runs.track(["generate", "-o", str(out), "--class", "X"]) as r:
        assert runs.current() is r
        runs.event("progress", cls="X", accepted=1, target=2, message="[X] 1/2")
        runs.event("progress", every=60, message="kept")
        runs.event("progress", every=60, message="throttled away")
        assert r.state() == "running"
        assert r.info["output_dir"] == str(out.resolve()) and r.info["lock"]
    assert runs.current() is None
    assert r.state() == "finished" and r.status["exit_code"] == 0
    kinds = [e["kind"] for e in r.events()]
    assert kinds == ["start", "progress", "progress", "end"]
    assert r.summary()["last"] == "finished (exit 0)"


def test_failure_and_exit_codes_are_recorded():
    with pytest.raises(RuntimeError), runs.track(["bench", "classify"]) as r:
        raise RuntimeError("boom")
    assert r.state() == "failed" and "boom" in r.status["error"]
    with pytest.raises(SystemExit), runs.track(["bench", "classify"]) as r2:
        raise SystemExit(2)
    assert r2.state() == "failed" and r2.status["exit_code"] == 2


def test_folder_lock_refuses_a_second_writer(tmp_path):
    out = str(tmp_path / "DS")
    with runs.track(["generate", "-o", out]) as r:
        runs._current = None  # as if the second command were another process
        try:
            with pytest.raises(SystemExit) as e, runs.track(["add-survey", "-d", out]):
                pass
        finally:
            runs._current = r
        assert e.value.code == 3
        assert runs.busy_folder(str((tmp_path / "DS").resolve())).id == r.id
    assert [x.id for x in runs.all_runs()] == [r.id]  # the refused command left no record


def test_interrupted_when_the_process_is_gone():
    folder = runs.state_dir() / "20260101-000000-x-1"
    folder.mkdir()
    p = subprocess.Popen([sys.executable, "-c", "pass"])
    p.wait()
    import socket

    (folder / "run.json").write_text(json.dumps(
        {"pid": p.pid, "host": socket.gethostname(), "proc_start": "1", "argv": ["generate", "-o",
         "x", "--overwrite"], "command": "elynx generate"}))  # fmt: skip
    r = runs.get("20260101")
    assert r.state() == "interrupted"
    assert runs.resume_argv(r) == ["generate", "-o", "x", "--resume"]
    assert "marked as interrupted" in runs.cancel(r)
    assert r.state() == "interrupted"


def test_resume_refuses_commands_without_resume():
    with runs.track(["export-hats", "-d", "x"]) as r:
        pass
    with pytest.raises(ValueError):
        runs.resume_argv(r)


CHILD = """
import sys, time
from elynx import runs
with runs.track(["generate", "-o", sys.argv[1]]):
    runs.event("progress", message="working")
    print("ready", flush=True)
    time.sleep(60)
"""


def test_cancel_from_another_process(tmp_path):
    p = subprocess.Popen([sys.executable, "-c", CHILD, str(tmp_path / "DS")],
                         stdout=subprocess.PIPE, env=os.environ.copy(),
                         start_new_session=True)  # fmt: skip
    assert p.stdout is not None and p.stdout.readline().strip() == b"ready"
    (r,) = runs.all_runs()
    assert r.state() == "running" and r.info["pgid"] == r.info["pid"]
    # a different session: only the registry is shared
    msg = runs.cancel(runs.get(r.id), wait=20)
    p.wait(timeout=20)
    assert "cancelled" in msg and r.state() == "cancelled"
    assert r.events()[-1]["kind"] == "end"


def test_prune_keeps_live_and_recent_runs():
    with runs.track(["subset", "-d", "x"]) as r:
        pass
    old = time.time() - 40 * 86400
    os.utime(r.folder / "status.json", (old, old))
    assert runs.prune(30) == [r.id] and runs.all_runs() == []


def test_cli_runs_list_and_show(tmp_path):
    from typer.testing import CliRunner

    from elynx.cli import app

    with runs.track(["generate", "-o", str(tmp_path / "DS")]) as r:
        runs.event("progress", message="[X] 5/10")
    res = CliRunner().invoke(app, ["runs", "list", "--all", "--json"])
    assert res.exit_code == 0, res.output
    (row,) = json.loads(res.output)
    assert row["id"] == r.id and row["state"] == "finished"
    res = CliRunner().invoke(app, ["runs", "show", r.id[:15]])
    assert res.exit_code == 0 and "[X] 5/10" in res.output


def test_start_detached_runs_without_this_session(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    r = runs.start(["checksums", "--help"], use_systemd=False)
    t0 = time.time()
    while not (r.folder / "output.txt").stat().st_size and time.time() - t0 < 60:
        time.sleep(0.2)
    assert "Usage" in (r.folder / "output.txt").read_text()
    with pytest.raises(ValueError):
        runs.start(["inspect", "x"])
