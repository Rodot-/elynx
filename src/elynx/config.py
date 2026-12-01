"""Configuration handling: YAML defaults + run files + command-line overrides."""

from __future__ import annotations

import copy
from pathlib import Path

import yaml

from elynx import CONFIG_DIR


def deep_merge(base: dict, update: dict) -> dict:
    """Recursively merge ``update`` into a copy of ``base``."""
    out = copy.deepcopy(base)
    for key, val in (update or {}).items():
        if isinstance(val, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh) or {}


def set_dotted(cfg: dict, dotted_key: str, value) -> None:
    """Set ``cfg['a']['b'] = value`` from ``'a.b'``."""
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        node = node.setdefault(k, {})
    node[keys[-1]] = value


def load_config(run_config: str | Path | None = None, overrides: dict | None = None) -> dict:
    """Build the full configuration.

    Order of precedence (last wins): ``configs/default.yaml`` -> run config -> overrides.
    ``overrides`` may use dotted keys, e.g. ``{"redshift.max": 0.5}``.
    """
    cfg = load_yaml(CONFIG_DIR / "default.yaml")
    if run_config is not None:
        cfg = deep_merge(cfg, load_yaml(run_config))
    for key, val in (overrides or {}).items():
        if val is not None:
            set_dotted(cfg, key, val)
    return cfg


def available_classes() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "classes").glob("*.yaml"))


def load_class_config(name: str) -> dict:
    path = CONFIG_DIR / "classes" / f"{name}.yaml"
    if not path.exists():
        raise KeyError(f"Unknown class '{name}'. Available: {available_classes()}")
    cfg = load_yaml(path)
    cfg.setdefault("name", name)
    return cfg


def available_surveys() -> list[str]:
    return sorted(p.stem for p in (CONFIG_DIR / "surveys").glob("*.yaml"))


def load_survey_config(name: str) -> dict:
    path = CONFIG_DIR / "surveys" / f"{name}.yaml"
    if not path.exists():
        raise KeyError(f"Unknown survey '{name}'. Available: {available_surveys()}")
    cfg = load_yaml(path)
    cfg.setdefault("name", name)
    return cfg
