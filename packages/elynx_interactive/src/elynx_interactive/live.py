"""Following runs live: the run registry (``elynx runs``) read for the dashboard, read-only.

Every long elynx command records itself in the run registry (``elynx.runs``): its command,
folder, progress events, heartbeat and log. This module turns those records into what the Runs
page shows: a list with live states, one run's progress (per class for ``generate``, per step for
the ``add-*`` commands and benchmarks), its log, and the memory, CPU and GPU memory of its
processes. Nothing here changes a run; the page shows the ``elynx runs`` commands to copy.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import socket
import subprocess
import time
from datetime import datetime
from pathlib import Path
from typing import Any

from elynx import runs

#: States of a run that is still going.
ACTIVE = {"starting", "running", "stopping", "unresponsive"}
LOG_BYTES = 64 * 1024  # first look at a log: its last 64 kB


def _seconds(a: str | None, b: str | None = None) -> float | None:
    try:
        t0 = datetime.fromisoformat(str(a))
        t1 = datetime.fromisoformat(str(b)) if b else datetime.now(t0.tzinfo)
    except ValueError:
        return None
    return max(0.0, (t1 - t0).total_seconds())


def progress(events: list[dict], elapsed: float | None = None) -> dict:
    """Progress from a run's events.

    Parameters
    ----------
    events : list of dict
        From ``events.jsonl``.
    elapsed : float, optional
        Seconds since the start, for the time left.

    Returns
    -------
    dict
        ``fraction`` (0-1, or None when unknown), ``left_s`` (rough seconds left, or None),
        ``classes`` (``generate``: per class target, accepted, written, done), ``step``
        (the latest step event), ``steps`` (how many step events), and ``results`` (benchmark
        result folders written so far).
    """
    classes: dict[str, dict[str, Any]] = {}
    total_classes = None
    last_step = None
    n_steps = 0
    results: list[str] = []
    for e in events:
        k = e.get("kind")
        if k == "class_start":
            c = classes.setdefault(str(e.get("cls")), {"done": False})
            c.update(target=e.get("target"), accepted=0, index=e.get("index"))
            total_classes = e.get("total") or total_classes
        elif k == "progress" and e.get("cls") is not None:
            c = classes.setdefault(str(e.get("cls")), {"done": False})
            c.update(accepted=e.get("accepted"), target=e.get("target") or c.get("target"))
        elif k == "class_done":
            c = classes.setdefault(str(e.get("cls")), {})
            c.update(done=True, written=e.get("written"), accepted=e.get("written"))
        elif k == "step":
            last_step, n_steps = e, n_steps + 1
        elif k == "results" and e.get("folder"):
            if e["folder"] not in results:
                results.append(str(e["folder"]))
    fraction = None
    if classes and total_classes:
        done = sum(1 for c in classes.values() if c.get("done"))
        cur = 0.0
        for c in classes.values():
            if not c.get("done") and c.get("target"):
                cur = min(1.0, float(c.get("accepted") or 0) / float(c["target"]))
        fraction = min(1.0, (done + cur) / float(total_classes))
    elif last_step and last_step.get("total"):
        fraction = min(1.0, (float(last_step["index"]) - 1) / float(last_step["total"]))
    left = None
    if fraction and elapsed and 0.02 < fraction < 1:
        left = elapsed * (1 - fraction) / fraction
    return {
        "fraction": fraction,
        "left_s": left,
        "classes": [{"cls": k, **v} for k, v in classes.items()],
        "class_total": total_classes,
        "step": last_step,
        "steps": n_steps,
        "results": results,
    }


# ------------------------------------------------------------------------------- resources
_cpu_last: dict[str, tuple[float, float]] = {}
_gpu_cache: dict[str, Any] = {"t": 0.0, "pids": {}}


def _gpu_by_pid() -> dict[int, float]:
    """GPU memory in MB per process (``nvidia-smi``), refreshed at most every 2 s."""
    if time.time() - _gpu_cache["t"] < 2.0:
        return dict(_gpu_cache["pids"])
    out: dict[int, float] = {}
    exe = shutil.which("nvidia-smi")
    if exe:
        with contextlib.suppress(OSError, subprocess.SubprocessError, ValueError):
            text = subprocess.run(
                [exe, "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                capture_output=True, text=True, timeout=5, check=True,
            ).stdout  # fmt: skip
            for line in text.splitlines():
                pid, mb = (x.strip() for x in line.split(","))
                out[int(pid)] = out.get(int(pid), 0.0) + float(mb)
    _gpu_cache.update(t=time.time(), pids=out, has_gpu=exe is not None)
    return out


def resources(run: runs.Run) -> dict | None:
    """Memory, CPU and GPU memory of a live run's processes (the process and its children).

    Returns
    -------
    dict or None
        ``rss_mb``, ``cpu_percent`` (100 = one core; None on the first look), ``processes``,
        ``gpu_mb`` (None without ``nvidia-smi``). None if the run isn't alive on this machine.
    """
    import psutil

    info = run.info
    if info.get("host") != socket.gethostname() or not run.alive():
        return None
    try:
        p = psutil.Process(int(info["pid"]))
        procs = [p, *p.children(recursive=True)]
    except (psutil.Error, KeyError, ValueError):
        return None
    rss, cpu, pids = 0, 0.0, set()
    for q in procs:
        with contextlib.suppress(psutil.Error):
            rss += q.memory_info().rss
            t = q.cpu_times()
            cpu += t.user + t.system
            pids.add(q.pid)
    now = time.time()
    last = _cpu_last.get(run.id)
    _cpu_last[run.id] = (now, cpu)
    pct = None
    if last and now > last[0]:
        pct = max(0.0, 100.0 * (cpu - last[1]) / (now - last[0]))
    gpu = _gpu_by_pid()
    has_gpu = bool(_gpu_cache.get("has_gpu"))
    return {
        "rss_mb": rss / 2**20,
        "cpu_percent": pct,
        "processes": len(pids),
        "gpu_mb": sum(v for k, v in gpu.items() if k in pids) if has_gpu else None,
    }


# ------------------------------------------------------------------------------- runs
_events_cache: dict[str, tuple[tuple[int, float], list[dict]]] = {}


def events(run: runs.Run) -> list[dict]:
    """A run's events, read again only when ``events.jsonl`` has changed."""
    p = run.folder / "events.jsonl"
    try:
        st = p.stat()
    except OSError:
        return []
    key = (st.st_size, st.st_mtime)
    hit = _events_cache.get(run.id)
    if hit and hit[0] == key:
        return hit[1]
    ev = run.events()
    _events_cache[run.id] = (key, ev)
    return ev


def summary(run: runs.Run) -> dict:
    """One run for the list: id, state, command, folder, times, progress and its last message."""
    info, st = run.info, run.status
    ev = events(run)
    state = run.state()
    elapsed = _seconds(info.get("started"), st.get("ended"))
    prog = progress(ev, elapsed)
    argv = info.get("argv") or []
    return {
        "id": run.id,
        "state": state,
        "active": state in ACTIVE,
        "command": info.get("command", ""),
        "kind": " ".join(argv[:2]) if argv[:1] == ["bench"] else (argv[0] if argv else ""),
        "folder": info.get("output_dir") or "",
        "host": info.get("host", ""),
        "launcher": info.get("launcher", ""),
        "started": info.get("started", ""),
        "ended": st.get("ended", ""),
        "duration_s": elapsed,
        "fraction": prog["fraction"],
        "left_s": prog["left_s"],
        "last": ev[-1].get("message", ev[-1].get("kind")) if ev else "",
        "error": st.get("error", ""),
    }


def list_runs() -> list[dict]:
    """Every run in the registry, newest first."""
    out = []
    for r in reversed(runs.all_runs()):
        with contextlib.suppress(OSError, ValueError):
            out.append(summary(r))
    return out


def detail(run_id: str) -> dict:
    """Everything about one run: the list fields plus record, progress, events and resources.

    Raises
    ------
    KeyError
        If no run matches.
    """
    r = runs.get(run_id)
    info, st = r.info, r.status
    ev = events(r)
    out = summary(r)
    out.update(
        info={k: v for k, v in info.items() if k != "env"},
        env=info.get("env", {}),
        status=st,
        progress=progress(ev, out["duration_s"]),
        events=ev[-300:],
        n_events=len(ev),
        resources=resources(r) if out["active"] else None,
        commands=_commands(r, out["state"]),
    )
    return out


def _commands(r: runs.Run, state: str) -> list[dict]:
    cmds = [{"title": "Details in a terminal", "command": f"elynx runs show {r.id}"}]
    if state in ACTIVE:
        cmds.append({"title": "Cancel", "command": f"elynx runs cancel {r.id}"})
        if (r.info.get("argv") or [""])[0] in runs.STEPPED:
            cmds.append(
                {
                    "title": "Cancel after the current class",
                    "command": f"elynx runs cancel --after-step {r.id}",
                }
            )
    elif r.info.get("resumable") and state in ("interrupted", "cancelled", "failed"):
        cmds.append({"title": "Resume", "command": f"elynx runs resume {r.id}"})
    cmds.append({"title": "Follow the log", "command": f"elynx runs logs -f {r.id}"})
    return cmds


def log_tail(run_id: str, offset: int | None = None, max_bytes: int = LOG_BYTES) -> dict:
    """New log text since ``offset`` (bytes), or the end of the log when ``offset`` is None.

    Returns
    -------
    dict
        ``text``, ``offset`` (where the next read starts), ``skipped`` (bytes left out before
        the text) and ``exists``.
    """
    p = runs.get(run_id).folder / "log.txt"
    if not p.exists():
        return {"text": "", "offset": 0, "skipped": 0, "exists": False}
    size = p.stat().st_size
    if offset is None or offset > size:  # first look, or the log was replaced
        start = max(0, size - max_bytes)
        skipped = start
    else:
        start = max(offset, size - max_bytes)
        skipped = start - offset
    with open(p, "rb") as f:
        f.seek(start)
        data = f.read(size - start)
    return {
        "text": data.decode("utf-8", "replace"),
        "offset": size,
        "skipped": skipped,
        "exists": True,
    }


def fingerprint(obj: Any) -> str:
    """A short text that changes when ``obj`` changes (to send updates only when needed)."""
    return json.dumps(obj, sort_keys=True, default=str)


def registry_folder() -> Path:
    """Where the run records are (``elynx settings``: ``runs.state_dir``)."""
    return runs.state_dir()
