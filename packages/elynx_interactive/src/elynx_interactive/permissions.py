"""What assistants (agents) may do through the dashboard, and a log of what they did (#144).

Requests carrying the *agent token* (header ``X-Elynx-Agent-Token``) are an assistant's; requests
with the browser's token are the user's and are never limited. With no box ticked an assistant can
read everything the pages show and change what is on screen. Anything that writes files or runs
commands needs the main switch plus that action's box on the Settings page. Only the browser may
change those boxes.

This guards an assistant that uses the dashboard as intended. It is not a sandbox: a program
running as the same user can read these files or run ``elynx`` directly.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import yaml

AGENT_HEADER = "x-elynx-agent-token"

# Every permission, in the order the Settings page shows them.
PERMISSIONS: list[dict[str, str]] = [
    {
        "key": "latex_exports",
        "title": "LaTeX and paper exports",
        "allows": "Write LaTeX tables, macros, figures and .bib files for a paper.",
        "writes": "$ELYNX_OUTPUT_DIR/exports/latex/<name> (or a folder named on the page)",
        "risks": "Can replace a paper's generated files with new numbers. Copying a table as "
        "text needs no box.",
    },
    {
        "key": "data_exports",
        "title": "Data exports",
        "allows": "Export datasets or selections (Parquet, HATS, alerts, SELDON...).",
        "writes": "new folders under $ELYNX_OUTPUT_DIR or the folder you name",
        "risks": "Uses disk space (exports can be tens of GB).",
    },
    {
        "key": "edit_run_files",
        "title": "Edit run files",
        "allows": "Save run files from the New run page.",
        "writes": "$ELYNX_OUTPUT_DIR/run_files (or the folder named on the page)",
        "risks": "A saved file is used by later runs; replacing one also needs 'Delete or "
        "overwrite'.",
    },
    {
        "key": "start_dataset_runs",
        "title": "Start dataset runs",
        "allows": "Start generate, add-survey, add-host-images, add-host-seds, add-spectra and "
        "yields (Measure class sizes now).",
        "writes": "the output folder of the run",
        "risks": "Uses this machine's cores, memory and disk for hours; within the limits on "
        "the New run page.",
    },
    {
        "key": "start_benchmark_runs",
        "title": "Start benchmark runs",
        "allows": "Start elynx bench tests.",
        "writes": "the benchmark output folder",
        "risks": "Uses cores, memory and the GPU for hours.",
    },
    {
        "key": "cancel_resume",
        "title": "Cancel or resume runs",
        "allows": "Cancel a run, or resume one that stopped.",
        "writes": "the run's folder (resume continues writing it)",
        "risks": "Cancelling loses the unfinished class or step.",
    },
    {
        "key": "delete_overwrite",
        "title": "Delete or overwrite",
        "allows": "Replace an existing file (for example a saved run file of the same name).",
        "writes": "files that already exist",
        "risks": "What is replaced can't be brought back.",
    },
]
KEYS = [p["key"] for p in PERMISSIONS]
TITLES = {p["key"]: p["title"] for p in PERMISSIONS}

# Every route that isn't a GET, and what it needs from an assistant. A test checks that this list
# covers every such route, so a new action can't skip the check.
# "read": no box (it only reads or returns text); "view": changes what is on screen, no box;
# "user only": never for assistants; else the permission keys the route may need.
ROUTES: dict[str, str | list[str]] = {
    "POST /api/datasets": "read",
    "POST /api/datasets/{i}/points": "read",
    "POST /api/datasets/{i}/ids": "read",
    "POST /api/explorer/computed": "read",
    "PUT /api/settings/ui": "user only",
    "POST /api/datasets/{i}/code": "read",
    "POST /api/datasets/{i}/export_commands": "read",
    "POST /api/benchmarks": "read",
    "POST /api/benchmarks/{i}/tests/{test}/tables/{table}/aggregate": "read",
    "POST /api/benchmarks/{i}/tests/{test}/tables/{table}/latex": "read",
    "POST /api/benchmarks/{i}/tests/{test}/tables/{table}/code": "read",
    "POST /api/benchmarks/{i}/tests/{test}/predictions": "read",
    "POST /api/builder/load": "read",
    "POST /api/builder/check": "read",
    "POST /api/launch/preview": "read",
    "POST /api/export/preview": "read",
    "POST /api/exports/data/preview": "read",
    "POST /api/exports/data": ["data_exports", "delete_overwrite"],
    "POST /api/exports/table/preview": "read",
    "POST /api/exports/table": ["data_exports", "delete_overwrite"],
    "POST /api/export": ["latex_exports", "delete_overwrite"],
    "POST /api/builder/save": ["edit_run_files", "delete_overwrite"],
    "POST /api/launch": ["start_dataset_runs", "start_benchmark_runs"],
    "POST /api/runs/{run_id}/cancel": ["cancel_resume"],
    "POST /api/runs/{run_id}/resume": ["cancel_resume"],
    "PUT /api/view": "view",
    "POST /api/view/current": "user only",
    "PUT /api/settings/agents": "user only",
}


def used_by() -> dict[str, list[str]]:
    """For each permission, the actions (routes) that need it."""
    out: dict[str, list[str]] = {k: [] for k in KEYS}
    for route, need in ROUTES.items():
        if isinstance(need, list):
            for k in need:
                out[k].append(route)
    return out


def settings_path() -> Path:
    """``agent_permissions.yaml`` next to the elynx settings (``elynx settings show``)."""
    from elynx import settings

    return settings.settings_file().parent / "agent_permissions.yaml"


def ui_dir() -> Path:
    """The dashboard's own state folder (agent connection file and log), created if missing."""
    from elynx import runs

    d = runs.state_dir() / "ui"
    d.mkdir(parents=True, exist_ok=True)
    return d


def log_path() -> Path:
    """The log of assistant actions (one JSON object per line)."""
    return ui_dir() / "agent_log.jsonl"


def connection_path() -> Path:
    """Where ``elynx ui`` writes the address and agent token for assistants."""
    return ui_dir() / "agent.json"


def load() -> dict[str, bool]:
    """The current permissions: ``enabled`` (the main box) and one entry per permission."""
    out = {"enabled": False, **{k: False for k in KEYS}}
    p = settings_path()
    if p.is_file():
        try:
            stored = yaml.safe_load(p.read_text()) or {}
        except yaml.YAMLError:
            stored = {}  # a broken file allows nothing
        for k in out:
            out[k] = stored.get(k) is True
    return out


def save(values: dict[str, Any]) -> dict[str, bool]:
    """Store the permissions (only the browser calls this). Unknown keys are refused."""
    unknown = set(values) - {"enabled", *KEYS}
    if unknown:
        raise ValueError(f"unknown permissions: {sorted(unknown)}")
    new = load()
    for k, v in values.items():
        if not isinstance(v, bool):
            raise ValueError(f"{k} must be true or false")
        new[k] = v
    p = settings_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    text = "# What assistants may do through the elynx dashboard (change on its Settings page).\n"
    p.write_text(text + yaml.safe_dump(new, sort_keys=False))
    return new


def allowed(key: str, perms: dict[str, bool] | None = None) -> bool:
    """True if an assistant may use permission ``key`` now."""
    perms = perms if perms is not None else load()
    return bool(perms.get("enabled")) and bool(perms.get(key))


def write_connection(url: str, token: str) -> Path:
    """Write the address and agent token to a file only this user can read (mode 600)."""
    p = connection_path()
    data = {
        "url": url,
        "header": "X-Elynx-Agent-Token",
        "token": token,
        "pid": os.getpid(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "help": url.rstrip("/") + "/api/agent/help",
    }
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        json.dump(data, f, indent=1)
    os.chmod(p, 0o600)
    return p


def remove_connection() -> None:
    """Remove the connection file if this process wrote it (at shutdown)."""
    p = connection_path()
    try:
        if json.loads(p.read_text()).get("pid") == os.getpid():
            p.unlink()
    except (OSError, ValueError):
        pass


def log(route: str, permission: str | None, outcome: str, summary: str = "") -> None:
    """Add one assistant action (``allowed``, ``refused`` or ``done``) to the log."""
    entry = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "route": route,
        "permission": permission,
        "outcome": outcome,
        "summary": summary[:500],
    }
    with open(log_path(), "a") as f:
        f.write(json.dumps(entry) + "\n")


def read_log(n: int = 200) -> list[dict]:
    """The newest ``n`` log entries, newest first."""
    p = log_path()
    if not p.is_file():
        return []
    lines = p.read_text().splitlines()[-n:]
    out = []
    for line in reversed(lines):
        try:
            out.append(json.loads(line))
        except ValueError:
            continue
    return out


def refusal(key: str) -> dict[str, str]:
    """The body of a refusal: what was missing and what to ask the user."""
    return {
        "detail": f"permission denied: {key}",
        "permission": key,
        "ask": f"Ask the user to tick 'Allow agents to write files or run commands' and "
        f"'{TITLES.get(key, key)}' on the dashboard's Settings page; don't work around it.",
    }
