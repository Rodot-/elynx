"""Configuration handling: YAML defaults + run files + command-line overrides."""

from __future__ import annotations

import copy
import os
from pathlib import Path

import yaml

from elynx import CONFIG_DIR


def deep_merge(base: dict, update: dict) -> dict:
    """Merge ``update`` into a copy of ``base``, key by key at every level.

    Parameters
    ----------
    base, update : dict

    Returns
    -------
    dict
        A new dict; the inputs are not changed.
    """
    out = copy.deepcopy(base)
    for key, val in (update or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_yaml(path: str | Path) -> dict:
    """Read a YAML file.

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    dict
        Empty for an empty file.
    """
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def set_dotted(cfg: dict, dotted_key: str, value: object) -> None:
    """Set ``cfg['a']['b'] = value`` from ``'a.b'``.

    Parameters
    ----------
    cfg : dict
        Changed in place; missing levels are added.
    dotted_key : str
    value : object
    """
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(run_config: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Build the full run configuration.

    Order of precedence (last wins): ``configs/default.yaml``, then the run configuration, then
    the overrides.

    Parameters
    ----------
    run_config : str or Path, optional
        A run YAML file.
    overrides : dict, optional
        May use dotted keys, e.g. ``{"redshift.max": 0.5}``.

    Returns
    -------
    dict
    """
    cfg = load_yaml(CONFIG_DIR / "default.yaml")
    if run_config is not None:
        cfg = deep_merge(cfg, load_yaml(run_config))
    for key, val in (overrides or {}).items():
        if val is not None:
            set_dotted(cfg, key, val)
    return cfg


def available_classes() -> list[str]:
    """Names of the classes in ``configs/classes``.

    Returns
    -------
    list of str
    """
    return sorted(p.stem for p in (CONFIG_DIR / "classes").glob("*.yaml"))


def load_class_config(name: str) -> dict:
    """Read a class configuration.

    Parameters
    ----------
    name : str
        Class name (a file in ``configs/classes``).

    Returns
    -------
    dict
        With ``name`` set.

    Raises
    ------
    KeyError
        For an unknown class.
    """
    path = CONFIG_DIR / "classes" / f"{name}.yaml"
    if not path.exists():
        raise KeyError(f"Unknown class '{name}'. Available: {available_classes()}")
    cfg = load_yaml(path)
    cfg.setdefault("name", name)
    return cfg


def available_surveys() -> list[str]:
    """Names of the surveys in ``configs/surveys``.

    Returns
    -------
    list of str
    """
    return sorted(p.stem for p in (CONFIG_DIR / "surveys").glob("*.yaml"))


def load_survey_config(name: str) -> dict:
    """Read a survey configuration.

    Parameters
    ----------
    name : str
        Survey name: a file in ``configs/surveys`` (subfolders allowed, e.g.
        ``madeup/set1/MU001``), or the path of a YAML file.

    Returns
    -------
    dict
        With ``name`` set.

    Raises
    ------
    KeyError
        For an unknown survey.
    """
    path = CONFIG_DIR / "surveys" / f"{name}.yaml"
    if not path.exists() and str(name).endswith((".yaml", ".yml")) and Path(name).exists():
        path = Path(name)
    if not path.exists():
        raise KeyError(f"Unknown survey '{name}'. Available: {available_surveys()}")
    cfg = load_yaml(path)
    cfg.setdefault("name", name)
    return cfg


DEFAULT_NICENESS = 10
"""Niceness used when neither the settings nor the command line give one."""


def apply_niceness(value: int | None = None) -> int:
    """Lower the CPU priority of this process and of the worker processes it starts later.

    The niceness of a process goes from 0 (normal) to 19 (lowest priority). Worker processes
    started afterwards inherit it. Niceness only ever goes up here: if the process is already
    nicer than ``value`` it is left alone, because lowering it needs administrator rights.

    Parameters
    ----------
    value : int, optional
        Target niceness, 0 to 19. ``None`` means :data:`DEFAULT_NICENESS` (10).

    Returns
    -------
    int
        The niceness of the process afterwards.

    Raises
    ------
    ValueError
        If ``value`` is outside 0 to 19.
    """
    target = DEFAULT_NICENESS if value is None else int(value)
    if not 0 <= target <= 19:
        raise ValueError(f"niceness must be between 0 and 19, got {value}")
    current = os.nice(0)
    if target > current:
        current = os.nice(target - current)
    return current
