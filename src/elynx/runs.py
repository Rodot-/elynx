"""Run registry: a record on disk of every long elynx run, readable from any session.

Long commands (``elynx generate``, the ``add-*`` commands, exports, ``elynx bench ...``) write a
small folder when they start, whether they were started from a terminal, by ``elynx runs start`` or
(later) by the dashboard. Any other session (a new terminal, the dashboard, an agent) can then list
the runs, follow their progress and logs, cancel them or resume them. Closing the window that
started a run doesn't stop it if it was started with ``elynx runs start``.

Each run folder (``<state dir>/runs/<run id>/``) holds:

- ``run.json``: the command, folder, machine, user, process ids, start time, elynx version;
- ``status.json``: written when the run ends (``finished``, ``failed`` or ``cancelled``, and
  the exit code);
- ``heartbeat``: touched every 30 s while the run is alive;
- ``events.jsonl``: progress events (one JSON object per line);
- ``log.txt``: the run's log messages (all output, for runs started with ``elynx runs start``).

A run with no ``status.json`` whose process is gone (for example after a reboot) is
``interrupted``; ``elynx runs resume`` restarts it where it stopped when its command supports
``--resume``.

The state folder is ``$ELYNX_STATE_DIR``, else ``$XDG_STATE_HOME/elynx``, else
``~/.local/state/elynx``. ``ELYNX_NO_RUN_REGISTRY=1`` turns recording off.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import getpass
import json
import os
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

HEARTBEAT_SECONDS = 30.0
STALE_SECONDS = 300.0  # no heartbeat for this long while the process exists: "unresponsive"

#: Commands that are recorded (first word after ``elynx``; ``bench`` covers all its tests).
TRACKED = {
    "generate", "add-survey", "add-host-images", "add-host-seds", "add-spectra",
    "add-real-host-images", "checksums", "subset", "export-hats", "export-dozynki", "alerts",
    "visit-stamps", "package-zenodo", "rebuild", "bench", "yields", "export-selection",
    "export-table",
}  # fmt: skip
#: Commands that accept ``--resume`` (``elynx runs resume`` adds it).
RESUMABLE = {"generate", "add-survey", "export-selection"}
#: Commands that check for a stop request between steps (``runs.cancel: after_step``).
STEPPED = {"generate", "export-selection"}
#: Options that name the folder a command writes to (used for the folder lock).
OUTPUT_OPTIONS = ("--output-dir", "-o", "--dataset", "-d", "--out")
#: Commands that don't write into the dataset given by ``--dataset``/``-d`` (no folder lock).
NO_LOCK = {"checksums", "subset", "export-hats", "export-dozynki", "alerts", "export-selection",
           "visit-stamps", "package-zenodo", "bench", "yields", "export-table"}  # fmt: skip

_current: Run | None = None
_stop_reason = ""  # set when the current run is being cancelled (signal or checkpoint)


def state_dir() -> Path:
    """The folder holding the registry (created if missing).

    Returns
    -------
    Path
        ``$ELYNX_STATE_DIR``, else the ``runs.state_dir`` setting (``elynx settings``), else
        ``$XDG_STATE_HOME/elynx``, else ``~/.local/state/elynx``.
    """
    from elynx import settings

    env = os.environ.get("ELYNX_STATE_DIR") or settings.get("runs.state_dir")
    if env:
        base = Path(env).expanduser()
    else:
        xdg = os.environ.get("XDG_STATE_HOME")
        base = (Path(xdg) if xdg else Path.home() / ".local" / "state") / "elynx"
    d = base / "runs"
    d.mkdir(parents=True, exist_ok=True)
    return d


def _boot_id() -> str:
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return ""


def _proc_start(pid: int) -> str:
    """Start time of a process in clock ticks since boot ("" if unknown).

    Guards against a new process reusing an old run's process id.
    """
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
        return stat.rsplit(")", 1)[1].split()[19]
    except (OSError, IndexError):
        return ""


def _now() -> str:
    return dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=1))
    tmp.replace(path)


def output_folder(argv: list[str]) -> str | None:
    """The folder a command writes to, from its options (None if it has none).

    Parameters
    ----------
    argv : list of str
        The command's arguments after ``elynx``.

    Returns
    -------
    str or None
        The resolved path.
    """
    for i, a in enumerate(argv):
        for opt in OUTPUT_OPTIONS:
            if a == opt and i + 1 < len(argv):
                return str(Path(argv[i + 1]).expanduser().resolve())
            if a.startswith(opt + "=") and opt.startswith("--"):
                return str(Path(a.split("=", 1)[1]).expanduser().resolve())
    return None


class Run:
    """One run's record on disk.

    Parameters
    ----------
    folder : Path
        The run's folder in the registry.
    """

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        self.id = self.folder.name
        self._last_event = 0.0

    @property
    def info(self) -> dict:
        """The contents of ``run.json``."""
        try:
            return json.loads((self.folder / "run.json").read_text())
        except (OSError, ValueError):
            return {}

    @property
    def status(self) -> dict:
        """The contents of ``status.json`` (empty while the run hasn't ended)."""
        try:
            return json.loads((self.folder / "status.json").read_text())
        except (OSError, ValueError):
            return {}

    def alive(self) -> bool:
        """Whether the run's process is still running (same boot, same process)."""
        info = self.info
        pid = int(info.get("pid", 0) or 0)
        if not pid or info.get("host") != socket.gethostname():
            return False
        if info.get("boot_id") and info["boot_id"] != _boot_id():
            return False
        start = _proc_start(pid)
        return bool(start) and start == info.get("proc_start", start)

    def heartbeat_age(self) -> float | None:
        """Seconds since the last heartbeat (None if there was none)."""
        hb = self.folder / "heartbeat"
        return time.time() - hb.stat().st_mtime if hb.exists() else None

    def state(self) -> str:
        """The run's state.

        Returns
        -------
        str
            ``starting``, ``running``, ``stopping`` (asked to stop after its current step),
            ``unresponsive``, ``finished``, ``failed``, ``cancelled``,
            ``interrupted``, or ``elsewhere`` (on another machine, can't check).
        """
        st = self.status.get("state")
        if st:
            return str(st)
        info = self.info
        if not info:
            return "starting"
        if info.get("host") != socket.gethostname():
            return "elsewhere"
        if not self.alive():
            return "interrupted"
        age = self.heartbeat_age()
        if age is not None and age > STALE_SECONDS:
            return "unresponsive"
        if (self.folder / "stop_requested").exists():
            return "stopping"
        return "running"

    def event(self, kind: str, *, every: float = 0.0, **data: Any) -> None:
        """Append a progress event to ``events.jsonl``.

        Parameters
        ----------
        kind : str
            Short name, for example ``class_start`` or ``progress``.
        every : float, optional
            Skip the event if the previous throttled one was less than this many seconds ago.
        **data
            JSON-serializable values.
        """
        now = time.time()
        if every and now - self._last_event < every:
            return
        if every:
            self._last_event = now
        line = json.dumps({"time": _now(), "kind": kind, **data}, default=str)
        with open(self.folder / "events.jsonl", "a") as f:
            f.write(line + "\n")

    def events(self) -> list[dict]:
        """All events so far."""
        p = self.folder / "events.jsonl"
        if not p.exists():
            return []
        out = []
        for line in p.read_text().splitlines():
            with contextlib.suppress(ValueError):
                out.append(json.loads(line))
        return out

    def summary(self) -> dict:
        """The fields ``elynx runs list`` shows."""
        info, st = self.info, self.status
        ev = self.events()
        return {
            "id": self.id,
            "state": self.state(),
            "command": info.get("command", ""),
            "folder": info.get("output_dir") or "",
            "started": info.get("started", ""),
            "ended": st.get("ended", ""),
            "launcher": info.get("launcher", ""),
            "last": ev[-1].get("message", ev[-1].get("kind")) if ev else "",
        }


def all_runs() -> list[Run]:
    """Every run in the registry, oldest first."""
    return [Run(d) for d in sorted(state_dir().iterdir()) if d.is_dir()]


def get(run_id: str) -> Run:
    """A run by id, or by a unique start of its id.

    Raises
    ------
    KeyError
        If no run (or more than one) matches.
    """
    hits = [r for r in all_runs() if r.id == run_id] or [
        r for r in all_runs() if r.id.startswith(run_id)
    ]
    if len(hits) != 1:
        raise KeyError(f"{len(hits)} runs match {run_id!r}")
    return hits[0]


def current() -> Run | None:
    """The run this process records, if any (for progress events)."""
    return _current


def event(kind: str, *, every: float = 0.0, **data: Any) -> None:
    """Record a progress event for the current run (does nothing outside a recorded run)."""
    if _current is not None:
        with contextlib.suppress(OSError):
            _current.event(kind, every=every, **data)


def step(label: str, index: int, total: int | None = None, *, every: float = 0.0) -> None:
    """Record that step ``index`` (of ``total``) of the current run starts.

    The Runs page and ``elynx runs show`` show it as "step 3/40: label". Does nothing outside a
    recorded run.

    Parameters
    ----------
    label : str
        What the step is, for example a class name.
    index : int
        The step's number, from 1.
    total : int, optional
        How many steps there are, when known.
    every : float, optional
        Skip the event if the previous throttled one was less than this many seconds ago.
    """
    of = f"/{total}" if total else ""
    event(
        "step", every=every, step=label, index=index, total=total,
        message=f"step {index}{of}: {label}",
    )  # fmt: skip


class StopRequested(KeyboardInterrupt):
    """Raised at a checkpoint when ``elynx runs cancel`` asked the run to stop after a step."""


def checkpoint(step: str = "") -> None:
    """Stop here if a stop after the current step was requested (``runs.cancel: after_step``).

    Call this between steps that leave the outputs complete (for ``generate``: after each class),
    so that ``elynx runs resume`` continues from the next step.

    Parameters
    ----------
    step : str, optional
        The step just finished, for the record.

    Raises
    ------
    StopRequested
        If a stop was requested.
    """
    global _stop_reason
    if _current is not None and (_current.folder / "stop_requested").exists():
        _stop_reason = f"stopped after {step or 'a step'} (elynx runs cancel)"
        raise StopRequested(_stop_reason)


def _new_id() -> str:
    import secrets

    host = socket.gethostname()
    return f"{dt.datetime.now():%Y%m%d-%H%M%S}-{host}-{os.getpid()}-{secrets.token_hex(2)}"


def busy_folder(folder: str, exclude: str = "") -> Run | None:
    """A live run on this machine writing to ``folder``, if any."""
    for r in all_runs():
        if r.id != exclude and r.info.get("output_dir") == folder and r.info.get("lock"):
            if r.state() in ("running", "stopping", "unresponsive", "starting"):
                return r
    return None


@contextlib.contextmanager
def track(argv: list[str]) -> Iterator[Run | None]:
    """Record a command in the registry while it runs.

    Parameters
    ----------
    argv : list of str
        The arguments after ``elynx``. Commands not in :data:`TRACKED`, ``--help`` calls, and runs
        with ``ELYNX_NO_RUN_REGISTRY=1`` are not recorded.

    Yields
    ------
    Run or None
        The run's record.

    Raises
    ------
    SystemExit
        With code 3 if another live run is writing to the same folder.
    """
    global _current, _stop_reason
    cmd = argv[0] if argv else ""
    if (
        cmd not in TRACKED
        or "--help" in argv
        or os.environ.get("ELYNX_NO_RUN_REGISTRY") == "1"
        or _current is not None
    ):
        yield None
        return
    import elynx

    run_id = os.environ.get("ELYNX_RUN_ID") or _new_id()
    folder = state_dir() / run_id
    out = output_folder(argv)
    lock = out is not None and cmd not in NO_LOCK
    if lock and out is not None:
        other = busy_folder(out, exclude=run_id)
        if other is not None:
            sys.stderr.write(
                f"elynx: {out} is in use by run {other.id} ({other.info.get('command')}). "
                f"Wait for it, or cancel it with: elynx runs cancel {other.id}\n"
            )
            raise SystemExit(3)
    folder.mkdir(parents=True, exist_ok=True)
    info = {
        "id": run_id,
        "argv": list(argv),
        "command": "elynx " + shlex.join(argv),
        "cwd": os.getcwd(),
        "output_dir": out,
        "lock": lock,
        "host": socket.gethostname(),
        "user": getpass.getuser(),
        "pid": os.getpid(),
        "pgid": os.getpgid(0),
        "proc_start": _proc_start(os.getpid()),
        "boot_id": _boot_id(),
        "started": _now(),
        "elynx_version": elynx.__version__,
        "launcher": os.environ.get("ELYNX_RUN_LAUNCHER", "terminal"),
        "unit": os.environ.get("ELYNX_RUN_UNIT", ""),
        "resumable": cmd in RESUMABLE,
        "stepped": cmd in STEPPED,
        "env": {
            k: v for k, v in os.environ.items() if k.startswith("ELYNX_") and "TOKEN" not in k
        },
    }
    _write_json(folder / "run.json", info)
    run = Run(folder)
    (folder / "heartbeat").touch()
    stop = threading.Event()

    def beat() -> None:
        while not stop.wait(HEARTBEAT_SECONDS):
            with contextlib.suppress(OSError):
                (folder / "heartbeat").touch()

    threading.Thread(target=beat, daemon=True, name="elynx-heartbeat").start()
    import logging

    handler = logging.FileHandler(folder / "log.txt")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
    logging.getLogger().addHandler(handler)

    _stop_reason = ""

    def on_term(signum: int, frame: Any) -> None:
        global _stop_reason
        _stop_reason = f"cancelled (signal {signum})"
        raise KeyboardInterrupt(_stop_reason)

    old = signal.signal(signal.SIGTERM, on_term)
    _current = run
    run.event("start", message=info["command"])
    state, code, error = "finished", 0, ""
    try:
        yield run
    except KeyboardInterrupt as e:
        state, code, error = "cancelled", 130, str(e)
        raise
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
        state = "finished" if code == 0 else "failed"
        raise
    except BaseException as e:
        state, code, error = "failed", 1, f"{type(e).__name__}: {e}"
        raise
    finally:
        if _stop_reason:  # the CLI may have turned the interrupt into an exit code
            state, error = "cancelled", error or _stop_reason
            _stop_reason = ""
        stop.set()
        signal.signal(signal.SIGTERM, old)
        logging.getLogger().removeHandler(handler)
        handler.close()
        _current = None
        with contextlib.suppress(OSError):
            run.event("end", state=state, message=f"{state} (exit {code})")
            end = {"state": state, "exit_code": code, "ended": _now(), "error": error,
                   **peak_memory()}  # fmt: skip
            _write_json(folder / "status.json", end)


def peak_memory() -> dict[str, float]:
    """The most memory this process and its largest worker process used so far, in MB.

    Recorded in ``status.json`` when a run ends, so the run builder can estimate the memory a
    similar run needs.

    Returns
    -------
    dict
        ``peak_rss_mb`` (this process) and ``peak_worker_rss_mb`` (the largest finished child
        process; 0 if there were none).
    """
    import resource

    kb = 1024.0  # ru_maxrss is in kB on Linux
    return {
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / kb, 1),
        "peak_worker_rss_mb": round(
            resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / kb, 1
        ),
    }


def start(
    argv: list[str], memory: str | None = None, cpus: float | None = None, nice: int = 10,
    use_systemd: bool | None = None,
) -> Run:  # fmt: skip
    """Start an elynx command detached from this session, recorded in the registry.

    Parameters
    ----------
    argv : list of str
        The arguments after ``elynx`` (must be a recorded command).
    memory : str, optional
        Memory cap, for example ``"30G"`` (needs systemd).
    cpus : float, optional
        CPU cap in cores (needs systemd).
    nice : int, optional
        Process niceness (default 10).
    use_systemd : bool, optional
        Start it as a ``systemd --user`` service (default: when ``systemd-run`` exists). The run
        then survives the terminal closing; to survive logging out, the user needs lingering
        (``loginctl enable-linger``).

    Returns
    -------
    Run
        The new run's record (its ``run.json`` appears once the process has started).

    Raises
    ------
    ValueError
        If the command isn't one that is recorded.
    """
    if not argv or argv[0] not in TRACKED:
        raise ValueError(f"not a long elynx command: {argv[:1]} (allowed: {sorted(TRACKED)})")
    run_id = _new_id()
    folder = state_dir() / run_id
    folder.mkdir(parents=True)
    exe = [sys.executable, "-m", "elynx.cli", *argv]
    env = {**os.environ, "ELYNX_RUN_ID": run_id, "ELYNX_RUN_LAUNCHER": "elynx runs start"}
    systemd = shutil.which("systemd-run") is not None if use_systemd is None else use_systemd
    log = folder / "output.txt"
    if systemd:
        unit = f"elynx-run-{run_id}".replace(".", "-")
        env["ELYNX_RUN_UNIT"] = unit
        cmd = ["systemd-run", "--user", "--collect", "--quiet", f"--unit={unit}",
               f"--working-directory={os.getcwd()}", f"--nice={nice}",
               f"--property=StandardOutput=append:{log}",
               f"--property=StandardError=append:{log}"]  # fmt: skip
        if memory:
            cmd.append(f"--property=MemoryMax={memory}")
        if cpus:
            cmd.append(f"--property=CPUQuota={int(float(cpus) * 100)}%")
        keep = ("ELYNX_", "PYTHON", "PATH", "HOME", "CUDA", "XDG_STATE", "CONDA", "LD_LIBRARY")
        cmd += [f"--setenv={k}={v}" for k, v in env.items() if k.startswith(keep)]
        cmd += exe
        subprocess.run(cmd, check=True)
    else:
        with open(log, "ab") as f:
            subprocess.Popen(
                ["nice", "-n", str(nice), *exe], stdout=f, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, env=env, start_new_session=True,
            )  # fmt: skip
    return Run(folder)


def cancel(run: Run, force: bool = False, wait: float = 120.0, mode: str | None = None) -> str:
    """Stop a running run; it records ``cancelled``.

    Parameters
    ----------
    run : Run
    force : bool, optional
        Kill it at once (``SIGKILL``) instead of asking it to stop.
    wait : float, optional
        For ``mode="now"``: seconds to wait for it to stop before killing it.
    mode : {"now", "after_step"}, optional
        ``now``: stop at once (the unfinished step is redone by ``resume``). ``after_step``: stop
        after the step it is working on (for ``generate``: the current class); commands without
        steps stop at once. Default: the ``runs.cancel`` setting.

    Returns
    -------
    str
        What happened, in words.
    """
    from elynx import settings

    mode = mode or settings.get("runs.cancel")
    if run.status:
        return f"run {run.id} already ended ({run.status.get('state')})"
    info = run.info
    if not run.alive():
        if info.get("host") not in (None, socket.gethostname()):
            return f"run {run.id} runs on {info.get('host')}; cancel it there"
        _write_json(run.folder / "status.json",
                    {"state": "interrupted", "exit_code": None, "ended": _now(),
                     "error": "process gone; marked by elynx runs cancel"})  # fmt: skip
        return f"run {run.id} wasn't running any more; marked as interrupted"
    if mode == "after_step" and not force and info.get("stepped"):
        (run.folder / "stop_requested").write_text(_now())
        return (f"run {run.id}: asked to stop after its current step; it keeps running until "
                f"then (stop at once: elynx runs cancel {run.id} --now)")  # fmt: skip
    pid = int(info["pid"])
    sig = signal.SIGKILL if force else signal.SIGTERM
    with contextlib.suppress(ProcessLookupError):
        if info.get("pgid") == pid:
            os.killpg(pid, sig)
        else:
            os.kill(pid, sig)
    t0 = time.time()
    while run.alive() and time.time() - t0 < wait:
        time.sleep(0.5)
    if run.alive():
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
        time.sleep(0.5)
    if not run.status:  # killed before it could record itself
        _write_json(run.folder / "status.json",
                    {"state": "cancelled", "exit_code": -int(sig), "ended": _now(),
                     "error": "stopped by elynx runs cancel"})  # fmt: skip
    return f"run {run.id} {run.status.get('state', 'stopped')}"


def resume_argv(run: Run) -> list[str]:
    """The command that continues a run where it stopped.

    Raises
    ------
    ValueError
        If the command can't be resumed.
    """
    argv = list(run.info.get("argv", []))
    if not argv or argv[0] not in RESUMABLE:
        raise ValueError(
            f"run {run.id} ({argv[:1]}) can't be resumed; resumable: {sorted(RESUMABLE)}"
        )
    for flag in ("--overwrite", "--append"):
        while flag in argv:
            argv.remove(flag)
    if "--resume" not in argv:
        argv.append("--resume")
    return argv


def prune(older_than_days: float) -> list[str]:
    """Delete the records of runs that ended more than ``older_than_days`` days ago.

    Only registry records are deleted, never the runs' outputs.

    Returns
    -------
    list of str
        The deleted run ids.
    """
    cutoff = time.time() - older_than_days * 86400
    gone = []
    for r in all_runs():
        st = r.folder / "status.json"
        if st.exists() and st.stat().st_mtime < cutoff:
            shutil.rmtree(r.folder)
            gone.append(r.id)
    return gone


def _opt(argv: list[str], *names: str) -> list[str]:
    out = []
    for i, a in enumerate(argv):
        for n in names:
            if a == n and i + 1 < len(argv):
                out.append(argv[i + 1])
            elif n.startswith("--") and a.startswith(n + "="):
                out.append(a.split("=", 1)[1])
    return out


def generate_config(argv: list[str]) -> dict:
    """The full configuration a ``generate`` command line would use (for estimates).

    Reads the options that change the size of a run (``--config``, ``--class``, ``--n``,
    ``--n-class``, ``--n-total``, ``--surveys``, ``--format``, ``--jobs``, ``--set``).

    Parameters
    ----------
    argv : list of str
        The arguments after ``elynx``.

    Returns
    -------
    dict
    """
    import yaml

    from elynx.config import load_config

    n = _opt(argv, "--n")
    n_total = _opt(argv, "--n-total")
    surveys = _opt(argv, "--surveys")
    ov: dict[str, Any] = {
        "classes": _opt(argv, "--class") or None,
        "n_per_class": int(n[-1]) if n else None,
        "class_sizes.mode": "fixed" if n else ("rate" if n_total else None),
        "class_sizes.n_total": int(n_total[-1]) if n_total else None,
        "surveys": surveys[-1].split(",") if surveys else None,
        "format": _opt(argv, "--format")[-1] if _opt(argv, "--format") else None,
        "jobs": int(_opt(argv, "--jobs")[-1]) if _opt(argv, "--jobs") else None,
    }
    for item in _opt(argv, "--set"):
        k, _, v = item.partition("=")
        ov[k] = yaml.safe_load(v)
    files = _opt(argv, "--config", "-c")
    try:
        cfg = load_config(files[-1] if files else None, ov)
    except OSError:
        cfg = load_config(None, ov)
    per = {k: int(v) for k, _, v in (x.partition("=") for x in _opt(argv, "--n-class"))}
    if per:
        cfg.setdefault("class_sizes", {}).setdefault("per_class", {}).update(per)
    return cfg


def estimate_needs(argv: list[str]) -> dict[str, Any]:
    """A rough estimate of what a command needs (see :mod:`elynx.estimate`).

    Parameters
    ----------
    argv : list of str
        The arguments after ``elynx``.

    Returns
    -------
    dict
        ``disk_bytes`` (the middle estimate; None if unknown), ``objects``, ``note`` (how it was
        estimated) and ``estimate`` (the full result with ranges).
    """
    from elynx import estimate

    out: dict[str, Any] = {"disk_bytes": None, "objects": None, "note": "no estimate",
                           "estimate": None}  # fmt: skip
    cmd = argv[0] if argv else ""
    if cmd not in estimate.ESTIMATED:
        return out
    try:
        if cmd == "generate":
            est = estimate.estimate(cmd, generate_config(argv))
        else:
            est = estimate.estimate(
                cmd, None, dataset=output_folder(argv),
                surveys=len(_opt(argv, "--survey", "-s")) or 1,
                jobs=int(_opt(argv, "--jobs")[-1]) if _opt(argv, "--jobs") else None,
            )  # fmt: skip
    except Exception as e:  # never block a start because the estimate failed
        out["note"] = f"no estimate ({type(e).__name__}: {e})"
        return out
    out["estimate"] = est
    if est["disk_bytes"] is None:
        return out
    low = estimate.table()["range_factor"][0]
    mid = est["disk_bytes"][0] / low
    out.update(objects=est["objects"], disk_bytes=mid,
               note=f"{est['objects']:,} objects; " + "; ".join(est["notes"]))  # fmt: skip
    return out


def _mem_available() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def _parse_size(text: str) -> float:
    units = {"K": 1e3, "M": 1e6, "G": 1e9, "T": 1e12}
    t = text.strip().upper().rstrip("B")
    return float(t[:-1]) * units[t[-1]] if t and t[-1] in units else float(t)


def check_resources(argv: list[str], memory: str | None = None,
                    cpus: float | None = None) -> list[str]:  # fmt: skip
    """Problems with a run's needs against this machine's free resources (empty if it fits).

    Parameters
    ----------
    argv : list of str
        The arguments after ``elynx``.
    memory : str, optional
        The memory cap asked for (``"30G"``).
    cpus : float, optional
        The CPU cap asked for, in cores.

    Returns
    -------
    list of str
        One plain-language warning per problem.
    """
    warn = []
    need = estimate_needs(argv)
    folder = output_folder(argv)
    where = Path(folder) if folder else Path.cwd()
    probe = where
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free
    if need["disk_bytes"] is not None and need["disk_bytes"] > free:
        warn.append(f"disk: needs about {need['disk_bytes'] / 1e9:.1f} GB ({need['note']}), "
                    f"but only {free / 1e9:.1f} GB is free at {probe}")  # fmt: skip
    elif free < 5e9:
        warn.append(f"disk: only {free / 1e9:.1f} GB free at {probe}")
    avail = _mem_available()
    if memory and avail is not None and _parse_size(memory) > avail:
        warn.append(f"memory: the cap asks for {memory}, but only {avail / 1e9:.1f} GB is "
                    "available now")  # fmt: skip
    ncpu = os.cpu_count() or 1
    if cpus and cpus > ncpu:
        warn.append(f"cores: the cap asks for {cpus:g} cores, but this machine has {ncpu}")
    return warn
