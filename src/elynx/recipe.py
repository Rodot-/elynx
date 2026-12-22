"""Dataset recipes: a record of every step that made a dataset, complete enough to repeat it.

Every command that changes a dataset (``generate``, ``add-survey``, ``subset``,
``add-host-images``, ``add-real-host-images``, ``add-host-seds``) appends a step to
``A_RECIPE.yaml`` in the dataset folder. A step holds:

- ``kind``, ``date``, ``command`` (the command line) and ``options`` (the fully resolved settings
  or arguments);
- ``code``: git commit, whether the code had uncommitted changes, and the elynx version;
- ``files``: names of files stored next to the recipe in ``A_RECIPE_FILES/``, each named by a
  hash of its content so that steps with the same content share one file:

  - ``configs``: the whole ``configs/`` folder as it was (``configs-<hash>.tar.gz``), so class and
    survey settings are kept even if the repository changes later;
  - ``data``: name, size and SHA-256 of every input data file under ``$ELYNX_DATA_DIR``
    (``data-<hash>.tsv.gz``; outputs and benchmark data are left out);
  - ``packages``: every installed Python package and its version (``packages-<hash>.txt``);
  - ``diff``: the uncommitted changes, if any (``diff-<hash>.patch``);

- ``classes``: objects requested and, once the step has finished, made per class.

Checksums of large data files are computed once and cached in
``$ELYNX_DATA_DIR/cache/elynx_checksums.json`` (keyed by path, size and modification time).

A recipe written for an older dataset from its ``A_DATASET.json`` (``elynx recipe reconstruct``)
is marked ``reconstructed: true``: its configs come from git at each recorded commit, and its data
checksums describe the files as they are now, which may differ from when the dataset was made.
"""

from __future__ import annotations

import datetime
import gzip
import hashlib
import io
import json
import os
import subprocess
import sys
import tarfile
from collections.abc import Callable, Iterable
from importlib import metadata
from pathlib import Path
from typing import Any

import yaml

from . import CONFIG_DIR, DATA_DIR, PROJECT_ROOT, __version__

RECIPE = "A_RECIPE.yaml"
FILES = "A_RECIPE_FILES"
FORMAT = 1

# folders under $ELYNX_DATA_DIR that hold outputs or test data, not simulation inputs
DATA_EXCLUDE = (
    "elasticc_train",
    "elasticc_train_parquet",
    "host_image_sources",
    "exports",
    "benchmarks",
)
CHECKSUM_CACHE = "cache/elynx_checksums.json"


def _now() -> str:
    return datetime.datetime.now().isoformat(timespec="seconds")


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _store(ddir: Path, prefix: str, suffix: str, data: bytes) -> str:
    """Write ``data`` to A_RECIPE_FILES/<prefix>-<hash><suffix> once; return the file name."""
    name = f"{prefix}-{_sha(data)[:16]}{suffix}"
    folder = Path(ddir) / FILES
    folder.mkdir(exist_ok=True)
    if not (folder / name).exists():
        (folder / name).write_bytes(data)
    return name


# ------------------------------------------------------------------------------------ code
def _git(*args: str) -> str | None:
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), *args],
            capture_output=True,
            text=True,
            timeout=60,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def code_state() -> dict[str, Any]:
    """The code that is running: git commit, uncommitted changes and elynx version.

    Returns
    -------
    dict
        ``git`` (commit or None outside a git checkout), ``dirty`` (bool), ``diff`` (text of the
        uncommitted changes, including new code files under ``src``, ``packages`` and ``scripts``;
        empty if none) and ``elynx``.
    """
    commit = _git("rev-parse", "HEAD")
    diff = _git("diff", "HEAD") or ""
    new = _git("ls-files", "--others", "--exclude-standard", "src", "packages", "scripts") or ""
    for rel in new.split():
        # untracked code files count as changes too ("git diff --no-index" exits 1 on differences)
        try:
            out = subprocess.run(
                ["git", "-C", str(PROJECT_ROOT), "diff", "--no-index", "/dev/null", rel],
                capture_output=True,
                text=True,
                timeout=60,
            )
            diff += out.stdout
        except (OSError, subprocess.SubprocessError):
            pass
    return {
        "git": commit.strip() if commit else None,
        "dirty": bool(diff.strip()),
        "diff": diff,
        "elynx": __version__,
    }


def package_versions() -> str:
    """Every installed Python package as ``name==version`` lines, sorted.

    Returns
    -------
    str
    """
    seen = {}
    for dist in metadata.distributions():
        name = dist.metadata["Name"]
        if name:
            seen[name.lower()] = f"{name}=={dist.version}"
    lines = [seen[k] for k in sorted(seen)]
    lines.append(f"# python {sys.version.split()[0]}")
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------------------------- configs
def configs_archive(config_dir: Path | None = None) -> bytes:
    """The configs folder as a reproducible .tar.gz (sorted names, fixed times and owners).

    Parameters
    ----------
    config_dir : Path, optional
        Default ``$ELYNX_CONFIG_DIR``.

    Returns
    -------
    bytes
    """
    config_dir = Path(config_dir if config_dir is not None else CONFIG_DIR)
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as gz:
        with tarfile.open(fileobj=gz, mode="w") as tar:
            for path in sorted(p for p in Path(config_dir).rglob("*") if p.is_file()):
                data = path.read_bytes()
                info = tarfile.TarInfo(str(Path("configs") / path.relative_to(config_dir)))
                info.size, info.mtime, info.mode = len(data), 0, 0o644
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


# ------------------------------------------------------------------------------------- data
def _hash_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def data_manifest(
    data_dir: Path | None = None,
    exclude: Iterable[str] = DATA_EXCLUDE,
    log: Callable[[str], object] = print,
) -> str:
    """Name, size and SHA-256 of every input data file, as tab-separated lines.

    Parameters
    ----------
    data_dir : Path, optional
        The data folder (default ``$ELYNX_DATA_DIR``).
    exclude : list of str
        Top-level folders to leave out (outputs and test data).
    log : callable
        Progress messages (only when many files need hashing).

    Returns
    -------
    str
        ``path<TAB>size<TAB>sha256`` lines, sorted by path (paths relative to ``data_dir``).
    """
    data_dir = Path(data_dir if data_dir is not None else DATA_DIR).resolve()
    cache_path = data_dir / CHECKSUM_CACHE
    try:
        cache = json.loads(cache_path.read_text())
    except (OSError, ValueError):
        cache = {}
    skip = set(exclude)
    rows, new, new_bytes = [], 0, 0
    for root, dirs, files in os.walk(data_dir, followlinks=True):
        rel_root = Path(root).relative_to(data_dir)
        if rel_root == Path("."):
            dirs[:] = [d for d in dirs if d not in skip]
        dirs.sort()
        for name in sorted(files):
            rel = str(rel_root / name) if rel_root != Path(".") else name
            if rel == CHECKSUM_CACHE:
                continue
            path = Path(root) / name
            try:
                st = path.stat()
            except OSError:
                continue
            key = f"{st.st_size}:{st.st_mtime_ns}"
            hit = cache.get(rel)
            if hit and hit[0] == key:
                sha = hit[1]
            else:
                if new == 0:
                    log("recipe: computing checksums of new or changed data files")
                sha = _hash_file(path)
                cache[rel] = [key, sha]
                new += 1
                new_bytes += st.st_size
            rows.append(f"{rel}\t{st.st_size}\t{sha}")
    if new:
        log(f"recipe: {new} data files checksummed ({new_bytes / 1e9:.1f} GB)")
        try:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(cache))
            tmp.replace(cache_path)
        except OSError:
            pass
    return "\n".join(rows) + "\n"


# ---------------------------------------------------------------------------------- recipes
def read_recipe(ddir: Path | str) -> dict:
    """Read a dataset's recipe (an empty one if it has none).

    Parameters
    ----------
    ddir : path
        Dataset folder.

    Returns
    -------
    dict
    """
    path = Path(ddir) / RECIPE
    if not path.exists():
        return {"format": FORMAT, "dataset": Path(ddir).name, "reconstructed": False, "steps": []}
    return yaml.safe_load(path.read_text())


def _write(ddir: Path, recipe: dict) -> None:
    path = Path(ddir) / RECIPE
    header = (
        "# A_RECIPE.yaml: every step that made this dataset, in order (see `elynx recipe show`).\n"
        "# Files named in `files` are in A_RECIPE_FILES/. Written by elynx; do not edit.\n"
    )
    tmp = path.with_suffix(".tmp")
    tmp.write_text(header + yaml.safe_dump(recipe, sort_keys=False, width=100))
    tmp.replace(path)


def _plain(obj: Any) -> Any:
    """Settings as plain YAML types (paths and numpy numbers become strings and numbers)."""
    return json.loads(json.dumps(obj, default=str))


def record_step(
    ddir: Path | str,
    kind: str,
    options: dict,
    classes: dict[str, int] | None = None,
    data: bool = True,
    log: Callable[[str], object] = print,
) -> int:
    """Append a step to a dataset's recipe (call it when the step starts).

    Parameters
    ----------
    ddir : path
        Dataset folder.
    kind : str
        ``generate``, ``resume``, ``append``, ``add_survey``, ``subset``, ``host_images``,
        ``host_bulges``, ``real_host_images``, ``host_seds``, ``spectra`` or ``specz``.
    options : dict
        The resolved settings or arguments of the step.
    classes : dict, optional
        Objects requested per class.
    data : bool, default True
        Record the data manifest (checksums of the input data files).
    log : callable

    Returns
    -------
    int
        The step number (pass it to :func:`finish_step`).
    """
    ddir = Path(ddir)
    recipe = read_recipe(ddir)
    code = code_state()
    files = {
        "configs": _store(ddir, "configs", ".tar.gz", configs_archive()),
        "packages": _store(ddir, "packages", ".txt", package_versions().encode()),
    }
    if data:
        manifest = data_manifest(log=log).encode()
        files["data"] = _store(ddir, "data", ".tsv.gz", gzip.compress(manifest, mtime=0))
    if code["dirty"]:
        files["diff"] = _store(ddir, "diff", ".patch", code["diff"].encode())
    step = {
        "step": len(recipe["steps"]) + 1,
        "kind": kind,
        "date": _now(),
        "command": " ".join(sys.argv),
        "options": _plain(options),
        "code": {"git": code["git"], "dirty": code["dirty"], "elynx": code["elynx"]},
        "files": files,
    }
    if classes is not None:
        step["classes"] = {c: {"requested": int(n)} for c, n in classes.items()}
    recipe["steps"].append(step)
    _write(ddir, recipe)
    return step["step"]


def finish_step(
    ddir: Path | str, step: int, made: dict[str, int] | None = None, note: str | None = None
) -> None:
    """Mark a step as finished, with the objects made per class.

    Parameters
    ----------
    ddir : path
    step : int
        From :func:`record_step`.
    made : dict, optional
        Objects made per class.
    note : str, optional
    """
    recipe = read_recipe(ddir)
    st = recipe["steps"][step - 1]
    st["finished"] = _now()
    for c, n in (made or {}).items():
        st.setdefault("classes", {}).setdefault(c, {})["made"] = int(n)
    if note:
        st["note"] = note
    _write(Path(ddir), recipe)


def record_done(
    ddir: Path | str,
    kind: str,
    options: dict,
    made: dict[str, int] | None = None,
    data: bool = True,
    log: Callable[[str], object] = print,
) -> int:
    """Record a step that has just finished (for steps that are safe to rerun).

    Parameters
    ----------
    ddir : path
    kind : str
    options : dict
    made : dict, optional
        Objects made or changed per class.
    data : bool, default True
    log : callable

    Returns
    -------
    int
        The step number.
    """
    n = record_step(ddir, kind, options, data=data, log=log)
    finish_step(ddir, n, made)
    return n


def copy_recipe(src: Path | str, dst: Path | str) -> None:
    """Copy a dataset's recipe and its files to another dataset folder (for subsets).

    Parameters
    ----------
    src, dst : path
        Dataset folders.
    """
    import shutil

    src, dst = Path(src), Path(dst)
    if (src / RECIPE).exists():
        recipe = read_recipe(src)
        recipe["dataset"] = dst.name
        _write(dst, recipe)
    if (src / FILES).is_dir():
        shutil.copytree(src / FILES, dst / FILES, dirs_exist_ok=True)


def show(ddir: Path | str) -> str:
    """The recipe in plain words.

    Parameters
    ----------
    ddir : path

    Returns
    -------
    str
    """
    r = read_recipe(ddir)
    lines = [f"Dataset {r['dataset']}: {len(r['steps'])} steps"]
    if r.get("reconstructed"):
        lines.append(
            "  (reconstructed from A_DATASET.json and git; data checksums are from later)"
        )
    for s in r["steps"]:
        code = s["code"]
        state = "finished " + s["finished"] if s.get("finished") else "not finished"
        dirty = " + uncommitted changes" if code.get("dirty") else ""
        lines.append(f"{s['step']}. {s['kind']} on {s['date']} ({state})")
        lines.append(f"   code: elynx {code.get('elynx')}, git {str(code.get('git'))[:10]}{dirty}")
        if s.get("classes"):
            made = sum(v.get("made", 0) for v in s["classes"].values())
            req = sum(v.get("requested", 0) for v in s["classes"].values())
            lines.append(f"   classes: {len(s['classes'])}, objects requested {req}, made {made}")
        lines.append(f"   command: {s['command']}")
    return "\n".join(lines)


def _configs_at(commit: str) -> bytes | None:
    """The configs folder at a git commit, as .tar.gz (None if git or the commit is missing)."""
    try:
        out = subprocess.run(
            ["git", "-C", str(PROJECT_ROOT), "archive", "--format=tar.gz", commit, "configs"],
            capture_output=True,
            timeout=120,
            check=True,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout


def reconstruct(
    ddir: Path | str, overwrite: bool = False, log: Callable[[str], object] = print
) -> Path:
    """Write a best-effort recipe for a dataset made before recipes existed.

    The steps come from ``A_DATASET.json`` (runs, added surveys, host images, subset). Each step's
    configs are taken from git at the commit it records; the data checksums describe the files as
    they are now. Package versions are unknown. The recipe is marked ``reconstructed: true``.

    Parameters
    ----------
    ddir : path
        Dataset folder.
    overwrite : bool, default False
        Replace an existing recipe.
    log : callable

    Returns
    -------
    Path
        The recipe file.

    Raises
    ------
    FileExistsError
        If the dataset already has a recipe and ``overwrite`` is False.
    FileNotFoundError
        If the folder has no ``A_DATASET.json``.
    """
    ddir = Path(ddir)
    if (ddir / RECIPE).exists() and not overwrite:
        raise FileExistsError(f"{ddir / RECIPE} exists; use overwrite to replace it")
    meta = json.loads((ddir / "A_DATASET.json").read_text())
    data_file = _store(
        ddir, "data", ".tsv.gz", gzip.compress(data_manifest(log=log).encode(), mtime=0)
    )
    steps: list[dict] = []

    def add(kind: str, date: str, git: str | None, options: dict, classes=None, note=None):
        files = {"data": data_file}
        if git:
            arch = _configs_at(git)
            if arch is not None:
                files["configs"] = _store(ddir, "configs", ".tar.gz", arch)
            else:
                log(f"recipe: configs at {git} not found in git")
        command = options.pop("command", "")
        version = options.pop("elynx_version", None)
        st = {
            "kind": kind,
            "date": str(date),
            "command": command,
            "options": _plain(options),
            "code": {"git": git, "dirty": None, "elynx": version},
            "files": files,
            "finished": str(date),
        }
        if classes:
            st["classes"] = classes
        if note:
            st["note"] = note
        steps.append(st)

    if meta.get("subset_of"):
        s = dict(meta["subset_of"])
        add("subset", s.get("date", ""), s.get("git"),
            {k: v for k, v in s.items() if k not in ("date", "git", "n_source", "n_objects")},
            classes={c: {"made": int(n)} for c, n in (s.get("n_objects") or {}).items()},
            note="the steps before this one were made on the source dataset")  # fmt: skip
    for run in meta.get("runs", []):
        mode = run.get("mode", "create")
        kind = {"create": "generate", "overwrite": "generate"}.get(mode, mode)
        opts = {"run_id": run.get("run_id"), "mode": mode, "command": run.get("command", ""),
                "elynx_version": run.get("elynx_version")}  # fmt: skip
        if run.get("run_id") == 1 and meta.get("config"):
            opts["config"] = meta["config"]
        if kind == "add_survey":
            added = [a for a in meta.get("added_surveys", [])
                     if a.get("run_id") == run.get("run_id")]  # fmt: skip
            opts["labels"] = [a["label"] for a in added]
            opts["surveys"] = [a["survey"] for a in added if a.get("survey")]
        sizes = run.get("class_sizes") or {}
        classes = {c: {"requested": int(n)} for c, n in sizes.items()} or None
        add(kind, run.get("date", ""), run.get("git"), opts, classes)
    for h in meta.get("host_images", []):
        add("host_images", h.get("made", ""), None, {"seed": h.get("seed")},
            note="git commit not recorded")  # fmt: skip
    for h in meta.get("real_host_images", []):
        add("real_host_images", h.get("made", ""), None, {"source": h.get("source")},
            note="git commit not recorded")  # fmt: skip
    steps.sort(key=lambda s: s["date"])
    for i, s in enumerate(steps, 1):
        s["step"] = i
        steps[i - 1] = {"step": i, **{k: v for k, v in s.items() if k != "step"}}
    recipe = {
        "format": FORMAT,
        "dataset": ddir.name,
        "reconstructed": True,
        "reconstructed_on": _now(),
        "steps": steps,
    }
    _write(ddir, recipe)
    log(f"recipe: {len(steps)} steps reconstructed for {ddir.name}")
    return ddir / RECIPE
