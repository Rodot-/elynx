"""Rebuild a dataset from its recipe (``A_RECIPE.yaml``; see :mod:`elynx.recipe`).

``elynx rebuild DATASET --output-dir NEW`` replays the recipe's steps in order. Each step runs in
its own process with ``ELYNX_CONFIG_DIR`` pointing at the copy of the ``configs/`` folder stored
with that step, so class and survey settings are exactly as they were, whatever the repository
holds now.

Before anything runs, every step is checked against the current setup:

- **Code:** a different git commit or elynx version, or a step made with uncommitted changes (its
  patch is in ``A_RECIPE_FILES/``), gives a warning; with ``strict`` it stops the rebuild.
- **Data:** input data files whose checksum changed or that are missing stop the rebuild, unless
  ``allow_data_changes``. Files added since are ignored.
- **Packages:** different versions of installed packages give a warning.

Steps before a ``subset`` step made the subset's source dataset: they are rebuilt into a
separate folder (``<NEW>_SOURCE``), or skipped when ``source`` points at an existing copy. The
rebuilt dataset's own recipe records its new steps, plus ``rebuilt_from`` with the original
dataset and every difference found.
"""

from __future__ import annotations

import gzip
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

import yaml

from . import recipe

KINDS = ("generate", "resume", "append", "add_survey", "subset", "host_images", "host_bulges",
         "real_host_images", "host_seds", "spectra", "specz")  # fmt: skip


def _read_manifest(path: Path) -> dict[str, tuple[str, str]]:
    rows = {}
    for line in gzip.decompress(path.read_bytes()).decode().splitlines():
        name, size, sha = line.split("\t")
        rows[name] = (size, sha)
    return rows


def _packages(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "==" in line and not line.startswith("#"):
            name, _, ver = line.partition("==")
            out[name.lower()] = ver
    return out


def check_steps(src: Path, steps: list[dict]) -> dict[str, list[str]]:
    """Compare the setup each step used with the current one.

    Parameters
    ----------
    src : Path
        The dataset folder that holds the recipe and ``A_RECIPE_FILES/``.
    steps : list of dict
        The steps to check.

    Returns
    -------
    dict
        ``code``, ``data`` and ``packages``: lists of differences in plain words.
    """
    files = src / recipe.FILES
    now = recipe.code_state()
    out: dict[str, list[str]] = {"code": [], "data": [], "packages": []}
    current_data: dict[str, tuple[str, str]] | None = None
    current_pkgs = _packages(recipe.package_versions())
    seen_data, seen_pkgs = set(), set()
    for st in steps:
        n, code = st["step"], st.get("code") or {}
        if code.get("git") and now["git"] and not now["git"].startswith(str(code["git"])):
            out["code"].append(f"step {n}: made with git {str(code['git'])[:10]}, "
                               f"running {now['git'][:10]}")  # fmt: skip
        if code.get("elynx") and code["elynx"] != now["elynx"]:
            out["code"].append(
                f"step {n}: made with elynx {code['elynx']}, running {now['elynx']}"
            )
        if code.get("dirty"):
            patch = (st.get("files") or {}).get("diff")
            where = f" (the changes are in {recipe.FILES}/{patch})" if patch else ""
            out["code"].append(f"step {n}: made with uncommitted changes{where}")
        if now["dirty"]:
            out["code"].append("the running code has uncommitted changes")
        dfile = (st.get("files") or {}).get("data")
        if dfile and dfile not in seen_data and (files / dfile).exists():
            seen_data.add(dfile)
            if current_data is None:
                current_data = {
                    line.split("\t")[0]: tuple(line.split("\t")[1:])  # type: ignore[misc]
                    for line in recipe.data_manifest(log=lambda m: None).splitlines()
                    if line
                }
            for name, val in _read_manifest(files / dfile).items():
                cur = current_data.get(name)
                if cur is None:
                    out["data"].append(f"step {n}: {name} is missing")
                elif cur != val:
                    out["data"].append(f"step {n}: {name} has changed")
        pfile = (st.get("files") or {}).get("packages")
        if pfile and pfile not in seen_pkgs and (files / pfile).exists():
            seen_pkgs.add(pfile)
            for name, ver in _packages((files / pfile).read_text()).items():
                have = current_pkgs.get(name)
                if have != ver:
                    out["packages"].append(f"step {n}: {name} {ver} -> {have or 'not installed'}")
    out["code"] = list(dict.fromkeys(out["code"]))
    return out


def plan(steps: list[dict], out: Path, source: Path | None) -> list[tuple[dict, Path | None]]:
    """Which folder each step is rebuilt into (None: skipped, the source already exists).

    Parameters
    ----------
    steps : list of dict
    out : Path
        The new dataset folder.
    source : Path, optional
        An existing copy of the subset's source dataset.

    Returns
    -------
    list of (step, folder or None)
    """
    sub = [i for i, s in enumerate(steps) if s["kind"] == "subset"]
    cut = sub[-1] if sub else -1
    src_dir = source if source is not None else out.parent / f"{out.name}_SOURCE"
    result: list[tuple[dict, Path | None]] = []
    for i, st in enumerate(steps):
        if i < cut:
            result.append((st, None if source is not None else src_dir))
        else:
            result.append((st, out))
    return result


def rebuild(
    dataset: Path | str,
    output_dir: Path | str,
    strict: bool = False,
    allow_data_changes: bool = False,
    source: Path | str | None = None,
    jobs: int | None = None,
    dry_run: bool = False,
    log: Callable[[str], object] = print,
) -> dict:
    """Make a dataset again from its recipe.

    Parameters
    ----------
    dataset : path
        Folder holding ``A_RECIPE.yaml`` and ``A_RECIPE_FILES/`` (the dataset itself, or a copy of
        just those two).
    output_dir : path
        The new dataset folder; must not exist.
    strict : bool, default False
        Stop if the code differs from the recipe's.
    allow_data_changes : bool, default False
        Go on even if input data files changed or are missing.
    source : path, optional
        An existing copy of a subset's source dataset (its steps are then skipped).
    jobs : int, optional
        Worker processes (default: as recorded).
    dry_run : bool, default False
        Only check and print the plan.
    log : callable

    Returns
    -------
    dict
        ``differences`` (code, data, packages) and ``steps`` (kind, folder, status).

    Raises
    ------
    FileNotFoundError
        If there is no recipe.
    FileExistsError
        If ``output_dir`` exists.
    RuntimeError
        If a check fails (code with ``strict``; data without ``allow_data_changes``) or a step
        fails.
    """
    src, out = Path(dataset).resolve(), Path(output_dir).resolve()
    if not (src / recipe.RECIPE).exists():
        raise FileNotFoundError(f"no {recipe.RECIPE} in {src}")
    if out.exists() and not dry_run:
        raise FileExistsError(f"{out} exists; choose a new folder")
    rec = recipe.read_recipe(src)
    steps = [s for s in rec["steps"] if s["kind"] in KINDS]
    if rec.get("reconstructed"):
        log("note: this recipe was reconstructed; steps may lack settings and the rebuild may "
            "differ from the original")  # fmt: skip
    diffs = check_steps(src, steps)
    for key in ("code", "packages", "data"):
        for d in diffs[key][:20]:
            log(f"{key}: {d}")
        if len(diffs[key]) > 20:
            log(f"{key}: ... and {len(diffs[key]) - 20} more")
    todo = plan(steps, out, Path(source).resolve() if source else None)
    for st, folder in todo:
        where = "skipped (source given)" if folder is None else str(folder)
        log(f"step {st['step']}: {st['kind']} -> {where}")
    if strict and diffs["code"]:
        raise RuntimeError(
            "the code differs from the recipe's (see above); drop --strict to go on"
        )
    if diffs["data"] and not allow_data_changes:
        raise RuntimeError(
            "input data files changed or are missing (see above); "
            "use --allow-data-changes to go on anyway"
        )
    result: dict[str, Any] = {"differences": diffs, "steps": []}
    if dry_run:
        return result
    first_config = next(
        (s["options"]["config"] for s in steps if (s.get("options") or {}).get("config")), None
    )
    source_folder = (
        Path(source).resolve() if source else
        next((f for s, f in todo if f is not None and f != out), None)
    )  # fmt: skip
    made_dirs: set[Path] = set()
    with tempfile.TemporaryDirectory(prefix="elynx_rebuild_") as tmp:
        for st, folder in todo:
            if folder is None:
                result["steps"].append(
                    {"step": st["step"], "kind": st["kind"], "status": "skipped"}
                )
                continue
            cfgs = (st.get("files") or {}).get("configs")
            cdir = Path(tmp) / f"step{st['step']}"
            if cfgs:
                with tarfile.open(src / recipe.FILES / cfgs, "r:gz") as tar:
                    tar.extractall(cdir, filter="data")
                config_dir = cdir / "configs"
            else:
                config_dir = None
            task = {
                "step": st,
                "folder": str(folder),
                "first_in_folder": folder not in made_dirs,
                "fallback_config": first_config,
                "source": str(source_folder) if source_folder else None,
                "jobs": jobs,
            }
            made_dirs.add(folder)
            tfile = Path(tmp) / f"task{st['step']}.json"
            tfile.write_text(json.dumps(task, default=str))
            env = dict(os.environ)
            if config_dir is not None:
                env["ELYNX_CONFIG_DIR"] = str(config_dir)
            log(f"step {st['step']}: {st['kind']} ...")
            proc = subprocess.run([sys.executable, "-m", "elynx.rebuild", str(tfile)], env=env)
            if proc.returncode != 0:
                raise RuntimeError(f"step {st['step']} ({st['kind']}) failed")
            result["steps"].append({"step": st["step"], "kind": st["kind"], "folder": str(folder),
                                    "status": "done"})  # fmt: skip
    new = recipe.read_recipe(out)
    new["rebuilt_from"] = {
        "dataset": rec.get("dataset"),
        "steps": [s["step"] for s in steps],
        "reconstructed": bool(rec.get("reconstructed")),
        "differences": diffs,
    }
    recipe._write(out, new)
    log(f"rebuilt {rec.get('dataset')} as {out}")
    return result


def replay(task: dict) -> None:
    """Run one step (in its own process; called by :func:`rebuild`).

    Parameters
    ----------
    task : dict
        ``step``, ``folder``, ``first_in_folder``, ``fallback_config``, ``source``, ``jobs``.
    """
    st, folder = task["step"], Path(task["folder"])
    opts = dict(st.get("options") or {})
    cfg = opts.get("config") or task.get("fallback_config")
    kind = st["kind"]
    jobs = task.get("jobs")
    if kind in ("generate", "resume", "append"):
        from .pipeline import generate

        if cfg is None:
            raise RuntimeError(f"step {st['step']} has no settings to replay")
        cfg = dict(cfg)
        cfg["output_dir"] = str(folder)
        cfg["genversion"] = folder.name
        cfg["run_mode"] = "create" if task["first_in_folder"] else (
            "append" if kind == "append" else "resume")  # fmt: skip
        if opts.get("todo") and not task["first_in_folder"]:
            cfg["classes"] = opts["todo"]
        if jobs:
            cfg["jobs"] = jobs
        generate(cfg)
    elif kind == "add_survey":
        from .augment import add_surveys

        names = opts.get("surveys") or []
        if not names:
            raise RuntimeError(f"step {st['step']} does not record which surveys were added")
        if cfg is None:
            raise RuntimeError(f"step {st['step']} has no settings to replay")
        add_surveys(cfg, folder, list(names), classes=opts.get("classes"),
                    jobs=jobs or int(cfg.get("jobs", 1)), verify=int(opts.get("verify", 3)),
                    force=bool(opts.get("force", False)),
                    overwrite_survey=bool(opts.get("overwrite_survey", False)))  # fmt: skip
    elif kind == "subset":
        from .subset import subset_dataset

        if not task.get("source"):
            raise RuntimeError("a subset step needs its source dataset")
        subset_dataset(task["source"], folder, per_class=int(opts.get("per_class", 1000)),
                       seed=int(opts.get("seed", 0)), classes=opts.get("classes"),
                       genversion=folder.name,
                       host_images=bool(opts.get("host_images", True)),
                       ids=opts.get("ids"))  # fmt: skip
    elif kind == "host_images":
        from .host_images import add_host_images

        add_host_images(folder, classes=opts.get("classes"), jobs=jobs or 1,
                        seed=int(opts.get("seed", 1)), overwrite=True)  # fmt: skip
    elif kind == "host_bulges":
        from .host_images import add_bulge_maps

        add_bulge_maps(folder, jobs=jobs or 1, overwrite=True)
    elif kind == "real_host_images":
        from .real_host_images import add_real_host_images

        images = opts.get("images")
        add_real_host_images(folder, opts["source"], images=Path(images) if images else None,
                             jobs=jobs or 1, overwrite=True)  # fmt: skip
    elif kind == "host_seds":
        from .hostsed import add_host_seds

        add_host_seds(folder, classes=opts.get("classes"), model=opts.get("model") or "eazy")
    elif kind == "spectra":
        from .spectra import add_spectra

        add_spectra(folder, cfg=opts.get("spectra") or {}, classes=opts.get("classes"),
                    jobs=jobs or 1, seed=int(opts.get("seed", 0)),
                    set_redshift=bool(opts.get("set_redshift")))  # fmt: skip
    elif kind == "specz":
        from .specz import add_specz

        add_specz(folder, settings=opts.get("specz") or {}, classes=opts.get("classes"))
    else:
        raise RuntimeError(f"unknown step kind {kind!r}")


if __name__ == "__main__":
    replay(yaml.safe_load(Path(sys.argv[1]).read_text()))
