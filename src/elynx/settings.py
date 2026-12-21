"""User settings for elynx tools (``elynx settings``; later also the dashboard's Settings page).

Settings are stored per user in ``$ELYNX_SETTINGS_DIR/settings.yaml``, else
``$XDG_CONFIG_HOME/elynx/settings.yaml``, else ``~/.config/elynx/settings.yaml``. An environment
variable, where one exists, wins over the file (for example ``ELYNX_STATE_DIR`` over
``runs.state_dir``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml

#: Every setting: default value, allowed values (or a type) and what it does.
SETTINGS: dict[str, dict[str, Any]] = {
    "runs.state_dir": {
        "default": "",
        "type": str,
        "help": "Folder for the run records (empty: ~/.local/state/elynx). ELYNX_STATE_DIR wins.",
    },
    "runs.cancel": {
        "default": "now",
        "choices": ["now", "after_step"],
        "help": "How 'elynx runs cancel' stops a run: at once (the unfinished step is redone by "
        "resume), or after the step it is working on (for generate: the current class).",
    },
    "runs.check_resources": {
        "default": True,
        "type": bool,
        "help": "Before 'elynx runs start', compare the run's needs with free disk, memory and "
        "cores, and ask to confirm when they don't fit.",
    },
    "ui.auto_filter_missing": {
        "default": True,
        "type": bool,
        "help": "Dashboard explorer: hide missing values (NaN, -999, -9 fillers) of the plotted "
        "columns with a removable 'missing(COLUMN)' filter.",
    },
    "ui.max_faded_points": {
        "default": 50000,
        "type": int,
        "help": "Dashboard explorer: at most this many faded points (objects failing a faded "
        "filter) are drawn, a random sample; more makes the page slower.",
    },
}


def settings_file() -> Path:
    """Where the settings are stored (the file may not exist yet)."""
    env = os.environ.get("ELYNX_SETTINGS_DIR")
    if env:
        return Path(env) / "settings.yaml"
    xdg = os.environ.get("XDG_CONFIG_HOME")
    return (Path(xdg) if xdg else Path.home() / ".config") / "elynx" / "settings.yaml"


def _load() -> dict:
    p = settings_file()
    if not p.exists():
        return {}
    data = yaml.safe_load(p.read_text()) or {}
    return data if isinstance(data, dict) else {}


def _parse(key: str, value: Any) -> Any:
    spec = SETTINGS[key]
    if "choices" in spec:
        if value not in spec["choices"]:
            raise ValueError(f"{key} must be one of {spec['choices']}, not {value!r}")
        return value
    if spec.get("type") is bool and isinstance(value, str):
        low = value.strip().lower()
        if low not in ("true", "false", "yes", "no", "1", "0", "on", "off"):
            raise ValueError(f"{key} must be true or false, not {value!r}")
        return low in ("true", "yes", "1", "on")
    out = spec.get("type", str)(value)
    if spec.get("type") is int and out < 0:
        raise ValueError(f"{key} must be 0 or more, not {value!r}")
    return out


def get(key: str) -> Any:
    """A setting's value (the stored one, else the default).

    Raises
    ------
    KeyError
        For an unknown setting.
    """
    if key not in SETTINGS:
        raise KeyError(f"unknown setting {key!r}; known: {sorted(SETTINGS)}")
    data = _load()
    return _parse(key, data[key]) if key in data else SETTINGS[key]["default"]


def set_value(key: str, value: Any) -> Any:
    """Store a setting (checked against its allowed values). Returns the stored value."""
    if key not in SETTINGS:
        raise KeyError(f"unknown setting {key!r}; known: {sorted(SETTINGS)}")
    parsed = _parse(key, value)
    data = _load()
    data[key] = parsed
    p = settings_file()
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(yaml.safe_dump(data, sort_keys=True))
    return parsed


def reset(key: str) -> None:
    """Go back to a setting's default."""
    data = _load()
    if key in data:
        del data[key]
        settings_file().write_text(yaml.safe_dump(data, sort_keys=True))


def all_values() -> dict[str, Any]:
    """Every setting with its current value."""
    return {k: get(k) for k in SETTINGS}
