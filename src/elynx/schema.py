"""The list of every run-file setting (``configs/schema.yaml``) and checks made from it.

The run builder in the dashboard draws its form from this list, ``elynx.schema.check`` finds
mistakes in a run file before a run starts, and the docs' Configuration page shows it as a table.
``tests/test_schema.py`` keeps it in step with ``configs/default.yaml``, the run files in
``configs/runs/`` and the defaults in the code.
"""

from __future__ import annotations

import copy
import difflib
from functools import lru_cache
from typing import Any

import yaml

from elynx import CONFIG_DIR

TYPES = ("int", "float", "bool", "str", "choice", "list", "dict", "section", "any")


@lru_cache(maxsize=1)
def _load() -> dict:
    return yaml.safe_load((CONFIG_DIR / "schema.yaml").read_text())


def settings() -> list[dict]:
    """Every setting, in the order of ``configs/schema.yaml``.

    Returns
    -------
    list of dict
        Each with ``key``, ``type``, ``default``, ``group``, ``help`` and, when given,
        ``choices``, ``unit`` and ``common``.
    """
    return copy.deepcopy(_load()["settings"])


def groups() -> list[str]:
    """The headings, in order."""
    return list(_load()["groups"])


def by_key() -> dict[str, dict]:
    """The settings by their dotted key."""
    return {s["key"]: s for s in settings()}


def _stops() -> set[str]:
    """Keys whose value is one setting even when it is a mapping (dict and any types)."""
    return {s["key"] for s in settings() if s["type"] in ("dict", "any", "list")}


def flatten(cfg: dict, prefix: str = "") -> dict[str, Any]:
    """A run file's settings as ``{dotted key: value}``.

    Mappings are opened level by level, except for settings that are a mapping themselves
    (``class_sizes.per_class``, ``survey_overrides``, ...). A ``section`` (``spectra``) that is
    on but empty (``spectra: {}``) appears as ``{"spectra": {}}``.

    Parameters
    ----------
    cfg : dict
    prefix : str, optional

    Returns
    -------
    dict
    """
    stops = _stops()
    out: dict[str, Any] = {}
    for k, v in (cfg or {}).items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and key not in stops and v:
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def unflatten(flat: dict[str, Any]) -> dict:
    """Undo :func:`flatten`.

    Parameters
    ----------
    flat : dict
        ``{dotted key: value}``.

    Returns
    -------
    dict
    """
    out: dict = {}
    for key, val in flat.items():
        node = out
        parts = key.split(".")
        for p in parts[:-1]:
            if not isinstance(node.get(p), dict):
                node[p] = {}
            node = node[p]
        if isinstance(val, dict) and isinstance(node.get(parts[-1]), dict):
            node[parts[-1]].update(copy.deepcopy(val))
        else:
            node[parts[-1]] = copy.deepcopy(val)
    return out


def _type_ok(s: dict, v: Any) -> bool:
    t = s["type"]
    if v is None:
        return True  # null means off / not set for every setting
    if t == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if t == "float":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if t == "bool":
        return isinstance(v, bool)
    if t == "str":
        return isinstance(v, str)
    if t == "choice":
        return v in s.get("choices", [])
    if t == "list":
        return isinstance(v, list)
    if t in ("dict", "section"):
        return isinstance(v, dict)
    return True


def check(cfg: dict) -> list[str]:
    """Mistakes in a run file's settings, in plain words (empty if none).

    Finds unknown settings (usually a typo), values of the wrong type and values that aren't one
    of the allowed choices. It doesn't check that class or survey names exist.

    Parameters
    ----------
    cfg : dict
        The run file's contents (not merged with the defaults).

    Returns
    -------
    list of str
    """
    known = by_key()
    problems = []
    for key, val in flatten(cfg).items():
        s = known.get(key)
        if s is None:
            near = difflib.get_close_matches(key, list(known), n=1)
            hint = f" (did you mean {near[0]}?)" if near else ""
            problems.append(f"{key}: not a setting{hint}")
            continue
        if not _type_ok(s, val):
            if s["type"] == "choice":
                problems.append(f"{key}: {val!r} is not one of {s['choices']}")
            else:
                problems.append(f"{key}: should be {s['type']}, got {val!r}")
    return problems


def diff(start: dict, new: dict) -> list[dict]:
    """The settings that differ between two run files.

    Parameters
    ----------
    start, new : dict
        Run files' contents.

    Returns
    -------
    list of dict
        ``{"key", "old", "new"}`` per changed setting; ``old`` or ``new`` is ``"(not set)"``
        when the setting is missing on that side.
    """
    a, b = flatten(start), flatten(new)
    missing = "(not set)"
    return [
        {"key": k, "old": a.get(k, missing), "new": b.get(k, missing)}
        for k in sorted(set(a) | set(b))
        if a.get(k, missing) != b.get(k, missing)
    ]


def to_yaml(cfg: dict) -> str:
    """A run file's text, settings in the schema's order.

    Parameters
    ----------
    cfg : dict

    Returns
    -------
    str
    """
    order = {s["key"].split(".")[0]: i for i, s in enumerate(reversed(settings()))}
    top = sorted(cfg, key=lambda k: -order.get(k, -1))
    return yaml.safe_dump({k: cfg[k] for k in top}, sort_keys=False, default_flow_style=None,
                          width=99)  # fmt: skip


def _fmt(v: Any) -> str:
    if v is None:
        return "off"
    if v == {}:
        return "`{}`"
    text = yaml.safe_dump(v, default_flow_style=True, width=1000).strip()
    return f"`{text.removesuffix('...').strip()}`"


def markdown_table() -> str:
    """The settings as a Markdown table per group (for the docs' Configuration page).

    Returns
    -------
    str
    """
    lines = []
    for g in groups():
        rows = [s for s in settings() if s["group"] == g]
        if not rows:
            continue
        lines += [f"**{g}**", "", "| Setting | Default | Meaning |", "|---|---|---|"]
        for s in rows:
            unit = f" [{s['unit']}]" if s.get("unit") else ""
            choices = (
                " Choices: " + ", ".join(f"`{c}`" for c in s["choices"] if c is not None) + "."
                if s["type"] == "choice"
                else ""
            )
            text = s["help"].rstrip(".").replace("|", "\\|")
            lines.append(f"| `{s['key']}` | {_fmt(s['default'])} | {text}{unit}.{choices} |")
        lines.append("")
    return "\n".join(lines)
