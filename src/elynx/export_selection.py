"""Export a dataset, or chosen objects of it, in several formats as one resumable job.

``elynx export-selection DS -o DIR [--ids FILE] --format hats --format alerts`` does, in order:

1. with ``--ids``: a smaller dataset of only those objects, ``DIR/SUBSET`` (``elynx subset``);
2. each chosen format, from that smaller dataset (or from DS itself without ``--ids``):
   ``DIR/HATS``, ``DIR/DOZYNKI``, ``DIR/ALERTS``, ``DIR/SELDON``.

Each step is one step of the recorded run (the Runs page shows which one is running), and
``DIR/export_state.json`` records the steps already done, so ``elynx runs resume`` (or running the
same command again) skips them and redoes a step that was interrupted.
"""

from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

#: The formats, in the order they are made. ``needs``: Python modules the format needs.
FORMATS: dict[str, dict[str, Any]] = {
    "hats": {
        "title": "HATS catalogues (for LSDB)", "folder": "HATS", "needs": ["lsdb", "hats_import"],
        "install": "elynx_data[hats] (lsdb, hats-import)",
        "note": "Objects and sources catalogues, partitioned on the sky.",
    },
    "dozynki": {
        "title": "dozynki vetting database", "folder": "DOZYNKI", "needs": [],
        "install": "", "note": "dozynki.sqlite with every LSST-detected object and LSST cutouts.",
    },
    "alerts": {
        "title": "ELAsTiCC-style alerts and DIA tables", "folder": "ALERTS", "needs": ["fastavro"],
        "install": "fastavro (conda-forge)", "note": "One Avro alert per LSST detection.",
    },
    "seldon": {
        "title": "SELDON training file (LSST)", "folder": "SELDON", "needs": ["pyarrow"],
        "install": "pyarrow", "note": "seldon.parquet, from scripts/to_seldon_parquet.py.",
    },
}  # fmt: skip
#: Rough size of each step's output as a share of the chosen objects' part of the dataset,
#: measured on TRAIN_03_dev (24 objects of six classes; alerts of the whole dataset: 0.18) and
#: rounded up. A class with long light curves can be twice this.
SIZE_FACTOR = {"subset": 1.0, "hats": 0.6, "dozynki": 0.4, "alerts": 0.2, "seldon": 0.05}
SUBSET_FOLDER = "SUBSET"
STATE_FILE = "export_state.json"


def available(fmt: str) -> bool:
    """Whether the packages a format needs are installed."""
    return all(importlib.util.find_spec(m) is not None for m in FORMATS[fmt]["needs"])


def steps(formats: list[str], with_ids: bool) -> list[str]:
    """The steps in the order they run (``subset`` first when there are ids)."""
    bad = [f for f in formats if f not in FORMATS]
    if bad:
        raise ValueError(f"unknown format(s): {', '.join(bad)}; choose from {', '.join(FORMATS)}")
    return (["subset"] if with_ids else []) + [f for f in FORMATS if f in formats]


def folder_of(step: str) -> str:
    """The folder a step writes inside the export folder."""
    return SUBSET_FOLDER if step == "subset" else FORMATS[step]["folder"]


def existing(out: Path, plan: list[str]) -> list[str]:
    """Folders of the plan that exist but weren't made by an earlier run of this export.

    Steps it finished, and the step it was in when it stopped, are its own and don't count.
    """
    st = _state(out)
    if st.get("plan") != plan:
        st = {}
    own = set(st.get("done", [])) | {st.get("started")}
    return [folder_of(s) for s in plan if s not in own and (out / folder_of(s)).exists()]


def _state(out: Path) -> dict:
    p = out / STATE_FILE
    try:
        return json.loads(p.read_text()) if p.is_file() else {}
    except (OSError, ValueError):
        return {}


def _save(out: Path, st: dict) -> None:
    tmp = out / (STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(out / STATE_FILE)


def export_selection(
    dataset: Path | str,
    out: Path | str,
    formats: list[str],
    ids: list[str] | None = None,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Make the subset (with ``ids``) and then each format; see the module docstring.

    Parameters
    ----------
    dataset : path
        Dataset folder (only read).
    out : path
        Export folder; one folder per step goes inside it.
    formats : list of str
        Keys of :data:`FORMATS`.
    ids : list of str, optional
        Object ids (SNIDs) to export; all objects when None.
    overwrite : bool, optional
        Replace step folders that exist from something else (default: stop with an error).
    log : callable, optional
        Progress messages.

    Returns
    -------
    dict
        ``folders`` (step -> folder) and ``skipped`` (steps already done).

    Raises
    ------
    FileExistsError
        If a step's folder exists, wasn't made by an earlier run of this export, and
        ``overwrite`` is False.
    """
    from elynx import runs

    dataset, out = Path(dataset), Path(out)
    plan = steps(formats, bool(ids))
    if not plan:
        raise ValueError("choose at least one format")
    missing = [f for f in plan if f != "subset" and not available(f)]
    if missing:
        raise ValueError("not installed: " + "; ".join(
            f"{f} needs {FORMATS[f]['install']}" for f in missing))  # fmt: skip
    clash = existing(out, plan)
    if clash and not overwrite:
        raise FileExistsError(
            f"{out} already has {', '.join(clash)} (use --overwrite to replace them)"
        )
    out.mkdir(parents=True, exist_ok=True)
    st = _state(out)
    if st.get("plan") not in (None, plan) or st.get("dataset") not in (None, str(dataset)):
        st = {}  # a different export into the same folder: start over
    st.update(plan=plan, dataset=str(dataset), objects=len(ids) if ids else None)
    st.setdefault("done", [])
    _save(out, st)
    if ids:
        (out / "selection_ids.txt").write_text("\n".join(ids) + "\n")
    src = out / SUBSET_FOLDER if ids else dataset
    folders, skipped = {}, []
    for i, step in enumerate(plan, 1):
        target = out / folder_of(step)
        folders[step] = str(target)
        if step in st["done"]:
            log(f"[{i}/{len(plan)}] {step}: already done ({target})")
            skipped.append(step)
            continue
        runs.step(step, i, len(plan))
        log(f"[{i}/{len(plan)}] {step} -> {target}")
        st["started"] = step
        _save(out, st)
        if target.exists():  # interrupted earlier, or replaced with --overwrite
            shutil.rmtree(target) if target.is_dir() else target.unlink()
        _run_step(step, dataset, src, target, ids, log)
        st["done"].append(step)
        st["started"] = None
        _save(out, st)
        runs.checkpoint(step)
    log(f"done: {out}")
    return {"folders": folders, "skipped": skipped}


def _run_step(step: str, dataset: Path, src: Path, target: Path, ids: list[str] | None,
              log: Callable[[str], None]) -> None:  # fmt: skip
    if step == "subset":
        from elynx.subset import subset_dataset

        subset_dataset(dataset, target, ids=ids, log=log)
    elif step == "hats":
        from elynx.hats_export import export_hats

        try:
            export_hats(src, target, log=log)
        except ValueError as e:
            # hats-import can't draw its sky pictures for very small catalogues ("Invalid vmin
            # or vmax"); the catalogues themselves are fine, so make them without the pictures
            if "vmin" not in str(e):
                raise
            log("  note: HATS sky pictures failed for this small catalogue; made without them")
            shutil.rmtree(target, ignore_errors=True)
            export_hats(src, target, pictures=False, log=log)
    elif step == "dozynki":
        from elynx.dozynki import export_dozynki

        export_dozynki(src, target, n_per_class=10**9, log=log)
    elif step == "alerts":
        from elynx_data.alerts import write_alerts

        write_alerts(src, target, progress=log)
    elif step == "seldon":
        from elynx import CONFIG_DIR

        script = Path(CONFIG_DIR).parent / "scripts" / "to_seldon_parquet.py"
        if not script.is_file():
            raise FileNotFoundError(f"{script} not found (needs the elynx source folder)")
        target.mkdir(parents=True)
        subprocess.run([sys.executable, str(script), str(src), "-o",
                        str(target / "seldon.parquet")], check=True)  # fmt: skip


def estimate_bytes(
    dataset_bytes: float, objects: int, chosen: int | None, plan: list[str]
) -> float:
    """A rough disk estimate: the chosen objects' share of the dataset, times a factor per step."""
    share = dataset_bytes * (chosen / objects if chosen is not None and objects else 1.0)
    return float(sum(share * SIZE_FACTOR.get(s, 1.0) for s in plan))
