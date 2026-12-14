"""The benchmark run file: what to train on, what to test on, and where results go."""

from __future__ import annotations

import os
from importlib import resources
from pathlib import Path
from typing import Any

import yaml


def _expand(v: Any) -> Any:
    if isinstance(v, str):
        out = os.path.expandvars(v)
        if "$" in out:
            raise ValueError(f"unset environment variable in {v!r}")
        return out
    if isinstance(v, dict):
        return {k: _expand(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_expand(x) for x in v]
    return v


def default_config_text() -> str:
    """The run file shipped with elynx_data.

    Returns
    -------
    str
    """
    return resources.files(__package__).joinpath("config.yaml").read_text()


def load_config(path: str | Path | None = None, **overrides: Any) -> dict:
    """Read a run file, fill in defaults and expand ``$VARIABLES``.

    Parameters
    ----------
    path : str or Path, optional
        A run file; keys it leaves out come from the shipped default.
    **overrides
        Top-level keys to replace (for example ``name=...`` or ``train=...``).

    Returns
    -------
    dict
        The settings, with ``run_dir`` = ``<out>/<name>`` added.

    Raises
    ------
    ValueError
        If a ``$VARIABLE`` used in a setting is not set.
    """
    cfg = yaml.safe_load(default_config_text())
    if path is not None:
        cfg.update(yaml.safe_load(Path(path).read_text()) or {})
    cfg.update({k: v for k, v in overrides.items() if v is not None})
    cfg = _expand(cfg)
    cfg["run_dir"] = str(Path(cfg["out"]) / cfg["name"])
    return cfg
