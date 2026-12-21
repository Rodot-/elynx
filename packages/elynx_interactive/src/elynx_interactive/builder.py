"""The run builder: make run files and start runs from the dashboard (step 5 of #144).

- The settings form is made from ``configs/schema.yaml`` (:mod:`elynx.schema`).
- The forms for commands are made from the command line itself (the options ``elynx generate
  --help`` shows), so a new option appears without changes here.
- Estimates come from :mod:`elynx.estimate`; runs start with :func:`elynx.runs.start`, detached,
  so they keep going when the page closes.

Every command the CLI has is either startable here (:data:`LAUNCHABLE`) or listed in
:data:`LEFT_OUT` with the reason; ``tests/test_builder.py`` checks this.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

#: Commands the page can start (``bench`` tests are added from the CLI in :func:`commands`).
LAUNCHABLE = (
    "generate",
    "add-survey",
    "add-host-images",
    "add-host-seds",
    "add-spectra",
    "yields",
)

#: Commands not started from the page, and why.
LEFT_OUT = {
    "export-selection": "the Export data... dialog on the Datasets page and explorer starts this",
    "export-table": "the explorer's Export table... dialog writes or starts this",
    "list-classes": "quick listing; the run builder shows the classes",
    "list-surveys": "quick listing; the run builder shows the surveys",
    "inspect": "quick look at a file; the dataset explorer does this",
    "plot": "makes one plot; the dataset explorer does this",
    "zmax": "quick table; part of generate",
    "paths": "shows folders; the page shows them",
    "add-real-host-images": "downloads from the Legacy Surveys; a button comes in step 7",
    "survey-cards": "writes survey cards; comes with the extras (step 7)",
    "make-surveys": "draws randomized surveys; comes with the extras (step 7)",
    "checksums": "comes with the export buttons (step 7)",
    "subset": "the dataset explorer's selection export (step 2) runs it",
    "export-hats": "comes with the export buttons (step 7)",
    "export-dozynki": "comes with the export buttons (step 7)",
    "alerts": "comes with the alert-broker playground (step 7)",
    "visit-stamps": "comes with the export buttons (step 7)",
    "package-zenodo": "comes with the export buttons (step 7)",
    "rebuild": "remakes a dataset from its recipe; comes with the extras (step 7)",
    "recipe show": "quick look; the Datasets page shows the recipe",
    "recipe reconstruct": "comes with the extras (step 7)",
    "bench show-config": "prints settings; not a run",
    "runs list": "the Runs page",
    "runs show": "the Runs page",
    "runs logs": "the Runs page",
    "runs cancel": "the Cancel buttons on the Runs page",
    "runs resume": "the Resume button on the Runs page",
    "runs start": "what this page uses to start runs",
    "runs prune": "deletes old run records; not from the page",
    "settings show": "the Settings page (step 6)",
    "settings set": "the Settings page (step 6)",
    "settings reset": "the Settings page (step 6)",
    "ui": "starts this dashboard",
    "export-latex": "the Export for a paper buttons do this (quick, not a run)",
}

#: Options never shown in a form: the page sets them, or they make no sense detached.
HIDDEN = {"help", "verbose", "version"}

#: Internal keys a dataset stores with its settings (not run-file settings).
_INTERNAL = {"output_dir", "run_mode", "overwrite", "force_append", "recipe_attempt"}


def _cli() -> Any:
    import typer

    from elynx.cli import app

    return typer.main.get_command(app)


def all_commands() -> list[str]:
    """Every command of the CLI, as typed after ``elynx`` (``bench classify``)."""
    out = []
    for name, cmd in sorted(_cli().commands.items()):
        if hasattr(cmd, "commands"):
            out += [f"{name} {sub}" for sub in sorted(cmd.commands)]
        else:
            out.append(name)
    return out


def _command(name: str) -> Any:
    node = _cli()
    for part in name.split():
        if not hasattr(node, "commands") or part not in node.commands:
            raise KeyError(f"no command 'elynx {name}'")
        node = node.commands[part]
    return node


def launchable() -> list[str]:
    """The commands the page can start."""
    bench = [c for c in all_commands() if c.startswith("bench ") and c not in LEFT_OUT]
    return list(LAUNCHABLE) + bench


def _is_option(p: Any) -> bool:
    return getattr(p, "param_type_name", "") == "option"


def _annotation(p: Any) -> Any:
    """The Python type of an option, without ``None`` and ``list[...]`` around it."""
    import typing

    td = getattr(p, "type_descriptor", None)
    ann = getattr(td, "annotation", None)
    if ann is None:  # older typer: a click type
        t = getattr(p, "type", None)
        return {"INT": int, "FLOAT": float, "BOOL": bool, "PATH": Path}.get(
            str(getattr(t, "name", "")).upper(), str
        )
    for _ in range(3):
        args = [a for a in typing.get_args(ann) if a is not type(None)]
        if args and (
            typing.get_origin(ann) in (list, tuple) or type(None) in typing.get_args(ann)
        ):
            ann = args[0]
    return ann if isinstance(ann, type) else str


def _choices(p: Any) -> list | None:
    import enum

    ann = _annotation(p)
    if isinstance(ann, type) and issubclass(ann, enum.Enum):
        return [m.value for m in ann]
    choices = getattr(getattr(p, "type", None), "choices", None)
    return list(choices) if choices else None


def _type_name(p: Any) -> str:
    if getattr(p, "is_flag", False):
        return "bool"
    if _choices(p):
        return "choice"
    ann = _annotation(p)
    if isinstance(ann, type) and issubclass(ann, Path):
        return "path"
    return {int: "int", float: "float", bool: "bool"}.get(ann, "str")


def command_form(name: str) -> dict:
    """A command's options, for its form.

    Parameters
    ----------
    name : str
        For example ``generate`` or ``bench classify``.

    Returns
    -------
    dict
        ``name``, ``help`` and ``params``: each with ``name``, ``flag`` (the option as typed),
        ``type``, ``default``, ``required``, ``multiple``, ``choices`` and ``help``.
    """
    cmd = _command(name)
    params = []
    for p in cmd.params:
        if p.name in HIDDEN:
            continue
        default = p.default if not callable(p.default) else None
        if isinstance(default, tuple):
            default = list(default)
        if isinstance(default, Path):
            default = str(default)
        params.append({
            "name": p.name,
            "flag": p.opts[0] if _is_option(p) else None,
            "off_flag": (p.secondary_opts or [None])[0] if _is_option(p) else None,
            "argument": not _is_option(p),
            "type": _type_name(p),
            "default": default if default not in (None, "") else None,
            "required": bool(p.required),
            "multiple": bool(getattr(p, "multiple", False) or getattr(p, "nargs", 1) == -1),
            "choices": _choices(p),
            "help": (getattr(p, "help", None) or "").strip(),
        })  # fmt: skip
    return {"name": name, "help": (cmd.help or "").strip().split("\n\n")[0], "params": params}


def build_argv(name: str, values: dict[str, Any]) -> list[str]:
    """The command line for a command and its form's values.

    Parameters
    ----------
    name : str
        A command from :func:`launchable`.
    values : dict
        ``{option name: value}``; empty values are left out. Lists repeat the option.

    Returns
    -------
    list of str
        The arguments after ``elynx``.

    Raises
    ------
    ValueError
        For a command the page can't start, an unknown option or a missing required one.
    """
    if name not in launchable():
        raise ValueError(f"'elynx {name}' can't be started from the page")
    form = command_form(name)
    known = {p["name"]: p for p in form["params"]}
    unknown = set(values) - set(known)
    if unknown:
        raise ValueError(f"unknown options for elynx {name}: {sorted(unknown)}")
    argv = name.split()
    args: list[str] = []
    for p in form["params"]:
        v = values.get(p["name"])
        empty = v is None or v == "" or v == []
        if empty:
            if p["required"]:
                raise ValueError(f"elynx {name}: {p['flag'] or p['name']} is needed")
            continue
        items = v if isinstance(v, list) else [v]
        if p["argument"]:
            args += [str(x) for x in items]
        elif p["type"] == "bool":
            on = v if isinstance(v, bool) else str(v).lower() in ("1", "true", "yes", "on")
            if on and on != p["default"]:
                argv.append(p["flag"])
            elif not on and p["off_flag"] and p["default"]:
                argv.append(p["off_flag"])
        else:
            for x in items:
                argv += [p["flag"], str(x)]
    return argv + args


# ------------------------------------------------------------------------------- run files
def run_files_dir() -> Path:
    """Where run files saved from the page go: ``$ELYNX_OUTPUT_DIR/run_files``."""
    import elynx

    return Path(elynx.OUTPUT_DIR) / "run_files"


def sources(datasets: list[Any]) -> list[dict]:
    """Where a new run file can start from.

    Parameters
    ----------
    datasets : list of elynx_interactive.data.Dataset
        The open datasets (their saved settings can be a start).

    Returns
    -------
    list of dict
        ``{"kind": "shipped" | "saved" | "dataset" | "empty", "label", "path"}``.
    """
    from elynx import CONFIG_DIR

    out = [{"kind": "empty", "label": "Defaults only (configs/default.yaml)", "path": ""}]
    for p in sorted((CONFIG_DIR / "runs").glob("*.yaml")):
        out.append({"kind": "shipped", "label": f"configs/runs/{p.name}", "path": str(p)})
    d = run_files_dir()
    for p in sorted(d.glob("*.yaml")) if d.is_dir() else []:
        out.append({"kind": "saved", "label": f"run_files/{p.name}", "path": str(p)})
    for ds in datasets:
        if (Path(ds.path) / "A_DATASET.json").exists():
            out.append({"kind": "dataset", "label": f"settings of {Path(ds.path).name}",
                        "path": str(ds.path)})  # fmt: skip
    return out


def load_source(kind: str, path: str) -> dict:
    """A run file's settings (only what it sets, not the defaults).

    Parameters
    ----------
    kind : str
        From :func:`sources`.
    path : str

    Returns
    -------
    dict
    """
    from elynx import CONFIG_DIR, schema

    if kind == "empty" or not path:
        return {}
    if kind == "dataset":
        stored = json.loads((Path(path) / "A_DATASET.json").read_text()).get("config") or {}
        default = schema.flatten(yaml.safe_load((CONFIG_DIR / "default.yaml").read_text()))
        flat = {
            k: v for k, v in schema.flatten(stored).items()
            if k.split(".")[0] not in _INTERNAL and not k.startswith("_")
            and default.get(k, object()) != v
        }  # fmt: skip
        return schema.unflatten(flat)
    return yaml.safe_load(Path(path).read_text()) or {}


def to_form(config: dict) -> dict[str, str]:
    """A run file's settings as the form's text fields (``{dotted key: text}``).

    Scalars become plain text (``true``/``false`` for yes/no), lists and mappings YAML in one line.
    """
    from elynx import schema

    out = {}
    for k, v in schema.flatten(config).items():
        if isinstance(v, bool):
            out[k] = "true" if v else "false"
        elif v is None:
            out[k] = "null"
        elif isinstance(v, (list, dict)):
            out[k] = yaml.safe_dump(v, default_flow_style=True, width=10_000).strip()
            out[k] = out[k].removesuffix("...").strip()
        else:
            out[k] = str(v)
    return out


def from_form(form: dict[str, Any]) -> tuple[dict, list[str]]:
    """The form's text fields as a run file's settings.

    Empty fields are left out (the default applies). Each text is read as YAML, so ``[a, b]``
    is a list and ``0.5`` a number; a text that isn't valid YAML is reported.

    Parameters
    ----------
    form : dict
        ``{dotted key: text}``.

    Returns
    -------
    config : dict
    problems : list of str
    """
    from elynx import schema

    known = schema.by_key()
    flat: dict[str, Any] = {}
    problems = []
    for k, text in form.items():
        if text is None or (isinstance(text, str) and not text.strip()):
            continue
        if not isinstance(text, str):
            flat[k] = text
            continue
        s = known.get(k)
        if s is not None and s["type"] == "str":
            flat[k] = None if text.strip() == "null" else text.strip()
            continue
        try:
            flat[k] = yaml.safe_load(text)
        except yaml.YAMLError as e:
            problems.append(f"{k}: can't read {text!r} ({str(e).splitlines()[0]})")
    # a section set to off (spectra: null) drops its own settings; set on with {} (or left
    # empty) its settings go inside it (spectra.visits: all -> spectra: {visits: all})
    for k in list(flat):
        head = k.rsplit(".", 1)[0]
        if head != k and known.get(head, {}).get("type") == "section":
            if head in flat and flat[head] is None:
                flat.pop(k)
            elif flat.get(head) == {}:
                flat.pop(head)
    return schema.unflatten(flat), problems


def check(config: dict, start: dict | None = None, jobs: int | None = None) -> dict:
    """Everything the builder shows about a run file: mistakes, its text, changes, estimates.

    Parameters
    ----------
    config : dict
        The run file being made.
    start : dict, optional
        The run file it started from (for the list of changes).
    jobs : int, optional
        Worker processes for the time estimate.

    Returns
    -------
    dict
        ``problems``, ``yaml``, ``diff``, ``estimate``.
    """
    from elynx import estimate, schema
    from elynx.config import CONFIG_DIR, deep_merge, load_yaml

    problems = schema.check(config)
    full = deep_merge(load_yaml(CONFIG_DIR / "default.yaml"), config)
    try:
        est = estimate.estimate("generate", full, jobs=jobs)
    except Exception as e:  # a bad value the check already reports
        est = {"error": f"{type(e).__name__}: {e}"}
    return {"problems": problems, "yaml": schema.to_yaml(config),
            "diff": schema.diff(start or {}, config), "estimate": est}  # fmt: skip


def save(config: dict, name: str, folder: str | None = None, overwrite: bool = False) -> str:
    """Write a run file.

    Parameters
    ----------
    config : dict
    name : str
        File name (``.yaml`` is added).
    folder : str, optional
        Default: :func:`run_files_dir`.
    overwrite : bool, optional
        Replace an existing file (the page asks first).

    Returns
    -------
    str
        The file's path.

    Raises
    ------
    FileExistsError
        If the file exists and ``overwrite`` is false.
    ValueError
        For a bad name.
    """
    from elynx import schema

    name = name.strip()
    if not name or "/" in name or name.startswith("."):
        raise ValueError("give a plain file name, for example my_run.yaml")
    if not name.endswith((".yaml", ".yml")):
        name += ".yaml"
    d = Path(folder).expanduser() if folder else run_files_dir()
    p = d / name
    if p.exists() and not overwrite:
        raise FileExistsError(f"{p} exists")
    d.mkdir(parents=True, exist_ok=True)
    head = "# Made with the elynx dashboard's run builder (elynx ui).\n"
    p.write_text(head + schema.to_yaml(config))
    return str(p)


def preview(name: str, values: dict, caps: dict) -> dict:
    """What starting a command would do, without starting it.

    Parameters
    ----------
    name : str
    values : dict
        The command form's values.
    caps : dict
        ``memory``, ``cpus``, ``nice``.

    Returns
    -------
    dict
        ``argv``, ``command`` (as typed in a terminal, through ``elynx runs start``),
        ``estimate`` and ``problems`` (resources that look short).
    """
    import shlex

    from elynx import runs

    argv = build_argv(name, values)
    need = runs.estimate_needs(argv)
    problems = runs.check_resources(argv, caps.get("memory") or None,
                                    float(caps["cpus"]) if caps.get("cpus") else None)  # fmt: skip
    opts = []
    if caps.get("memory"):
        opts += ["--memory", str(caps["memory"])]
    if caps.get("cpus"):
        opts += ["--cpus", str(caps["cpus"])]
    opts += ["--nice", str(int(caps.get("nice", 10)))]
    return {"argv": argv, "command": "elynx runs start " + shlex.join([*opts, "--", *argv]),
            "estimate": need.get("estimate"), "problems": problems}  # fmt: skip


def launch(name: str, values: dict, caps: dict) -> dict:
    """Start a command detached (``elynx runs start``).

    Returns
    -------
    dict
        ``run_id`` and ``command``.
    """
    from elynx import runs

    p = preview(name, values, caps)
    r = runs.start(p["argv"], memory=caps.get("memory") or None,
                   cpus=float(caps["cpus"]) if caps.get("cpus") else None,
                   nice=int(caps.get("nice", 10)))  # fmt: skip
    return {"run_id": r.id, "command": p["command"]}
