"""Rough estimates of what a run needs before it starts: objects, disk, time and memory.

Used by the dashboard's run builder and by ``elynx runs start``'s resource check. The numbers come
from ``configs/estimates.yaml`` (measured on TRAIN_03 and TRAIN_03_dev) and from earlier runs in
the run registry, which record how long each class took and how much memory they used. Every
estimate is a range, because other surveys and settings change the cost.
"""

from __future__ import annotations

import json
import math
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from elynx import CONFIG_DIR

#: Commands with an estimate.
ESTIMATED = ("generate", "add-survey", "add-host-images", "add-host-seds", "add-spectra")


@lru_cache(maxsize=1)
def table() -> dict:
    """The measured numbers in ``configs/estimates.yaml``."""
    return yaml.safe_load((CONFIG_DIR / "estimates.yaml").read_text())


def measured_class_seconds() -> dict[str, dict]:
    """Worker-seconds per object of each class, from the most recent runs in the registry.

    Returns
    -------
    dict
        ``{class: {"worker_seconds": float, "run": run id}}``; only classes that finished in a run
        that recorded its time (``class_done`` events with ``seconds`` and ``jobs``).
    """
    from elynx import runs

    out: dict[str, dict] = {}
    try:
        all_runs = runs.all_runs()
    except OSError:
        return out
    for r in all_runs:  # oldest first, so later runs win
        for e in r.events():
            if e.get("kind") != "class_done" or not e.get("seconds") or not e.get("written"):
                continue
            ws = float(e["seconds"]) * int(e.get("jobs") or 1) / int(e["written"])
            out[str(e.get("cls"))] = {"worker_seconds": ws, "run": r.id}
    return out


def measured_memory(command: str) -> dict | None:
    """Peak memory of the most recent finished run of a command.

    Parameters
    ----------
    command : str
        For example ``generate``.

    Returns
    -------
    dict or None
        ``{"main_mb", "worker_mb", "jobs", "run"}`` or None if no run recorded it.
    """
    from elynx import runs

    best = None
    try:
        all_runs = runs.all_runs()
    except OSError:
        return None
    for r in all_runs:
        st, argv = r.status, r.info.get("argv") or []
        if argv[:1] == [command] and st.get("state") == "finished" and st.get("peak_rss_mb"):
            best = {"main_mb": st["peak_rss_mb"], "worker_mb": st.get("peak_worker_rss_mb", 0.0),
                    "run": r.id}  # fmt: skip
    return best


def _pilot_sizes(cfg: dict, classes: list[str]) -> tuple[dict | None, list[str]]:
    """Class sizes from cached pilot runs, or the classes that have no pilot yet."""
    from elynx import DATA_DIR
    from elynx.config import load_class_config
    from elynx.pipeline import _pilot_key, class_sizes

    cs = cfg.get("class_sizes") or {}
    rfac = {c: float((cs.get("rate_factors") or {}).get(c, 1.0)) for c in classes}
    cache_file = Path(DATA_DIR) / "derived" / "pilot_cache.json"
    cache = json.loads(cache_file.read_text()) if cache_file.exists() else {}
    found, missing = {}, []
    for c in classes:
        try:
            ccfg = load_class_config(c)
        except KeyError:
            missing.append(c)
            continue
        if not ccfg.get("rate"):
            found[c] = {"n_obs_per_yr": 0.0}
            continue
        key = _pilot_key(c, ccfg, cfg) + (f"|x{rfac[c]:g}" if rfac[c] != 1.0 else "")
        if key in cache:
            found[c] = cache[key]
        else:
            missing.append(c)
    if missing:
        return None, missing
    return class_sizes(cfg, classes, lambda need: {c: found[c] for c in need}), []


def class_counts(cfg: dict) -> dict[str, Any]:
    """Objects per class for a run's settings (``generate``).

    Parameters
    ----------
    cfg : dict
        The full configuration (``elynx.config.load_config``).

    Returns
    -------
    dict
        ``sizes`` ({class: n}, exact or an even split), ``total``, ``exact`` (bool), ``missing``
        (classes without a pilot measurement) and ``note``.
    """
    from elynx.pipeline import resolve_classes

    classes = resolve_classes(cfg.get("classes"))
    cs = cfg.get("class_sizes") or {}
    mode = cs.get("mode", "fixed")
    per = {k: int(v) for k, v in (cs.get("per_class") or {}).items() if k in classes}
    if mode == "fixed":
        sizes = {c: per.get(c, int(cfg.get("n_per_class", 100))) for c in classes}
        return {"sizes": sizes, "total": sum(sizes.values()), "exact": True, "missing": [],
                "note": "fixed sizes"}  # fmt: skip
    try:
        found, missing = _pilot_sizes(cfg, classes)
    except Exception as e:  # a class file or data file that can't be read: estimate anyway
        found, missing = None, [f"(pilot cache unreadable: {e})"]
    if found is not None:
        return {"sizes": found, "total": sum(found.values()), "exact": True, "missing": [],
                "note": f"{mode} sizes from cached pilot runs"}  # fmt: skip
    n_total = int(cs.get("n_total", 200000))
    lo = int(cs.get("min_per_class", 100))
    even = max(lo, n_total // max(len(classes), 1))
    sizes = {c: per.get(c, even) for c in classes}
    return {
        "sizes": sizes, "total": max(n_total, sum(sizes.values())), "exact": False,
        "missing": missing,
        "note": f"{mode} sizes need a pilot run for {len(missing)} classes (Measure now, or "
        "elynx yields); shown here as an even split",
    }  # fmt: skip


def _range(x: float) -> list[float]:
    lo, hi = table()["range_factor"]
    return [x * lo, x * hi]


def _disk_per_object(cfg: dict) -> tuple[float, list[str]]:
    d = table()["disk"]
    both = cfg.get("format", "both") == "both"
    fmt = 1.0 if both else d["parquet_only_factor"]
    surveys = [str(s) for s in cfg.get("surveys") or []]
    madeup = [s for s in surveys if s.startswith("madeup/")]
    per = d["real_surveys"] * fmt
    parts = [f"real surveys {d['real_surveys'] * fmt / 1e3:.0f} kB"]
    if madeup:
        per += len(madeup) * d["per_madeup_survey"] * fmt
        kb = len(madeup) * d["per_madeup_survey"] * fmt / 1e3
        parts.append(f"{len(madeup)} made-up surveys {kb:.0f} kB")
    if cfg.get("spectra") is not None:
        per += d["spectra"]
        parts.append(f"spectra {d['spectra'] / 1e3:.1f} kB")
    if (cfg.get("hosts") or {}).get("sed"):
        per += d["host_seds"]
        parts.append(f"host spectra {d['host_seds'] / 1e3:.1f} kB")
    return per, parts


def _dataset_objects(folder: str | None) -> int | None:
    """Objects in an existing dataset (rows of its HEAD Parquet files), None if unknown."""
    if not folder or not Path(folder).is_dir():
        return None
    import pyarrow.parquet as pq

    total = 0
    for f in Path(folder).glob("*/parquet/*_HEAD.parquet"):
        try:
            total += pq.read_metadata(f).num_rows
        except (OSError, ValueError):
            continue
    return total or None


def estimate(command: str, cfg: dict | None = None, *, dataset: str | None = None,
             surveys: int = 1, jobs: int | None = None) -> dict[str, Any]:  # fmt: skip
    """What a run will need, as ranges.

    Parameters
    ----------
    command : str
        ``generate`` or one of the ``add-*`` commands.
    cfg : dict, optional
        The full configuration (``generate``).
    dataset : str, optional
        The dataset an ``add-*`` command works on.
    surveys : int, optional
        Surveys added (``add-survey``).
    jobs : int, optional
        Worker processes (default: the configuration's ``jobs``).

    Returns
    -------
    dict
        ``objects``, ``classes`` (per-class sizes and times), ``disk_bytes``, ``seconds`` and
        ``memory_bytes`` (each ``[low, high]`` or None when unknown), ``jobs`` and ``notes``
        (how each number was made).
    """
    cfg = cfg or {}
    jobs = int(jobs or cfg.get("jobs") or 1)
    jobs = max(1, min(jobs, 16))
    notes: list[str] = []
    out: dict[str, Any] = {
        "command": command, "objects": None, "classes": [], "disk_bytes": None, "seconds": None,
        "memory_bytes": None, "jobs": jobs, "exact_sizes": None, "notes": notes,
    }  # fmt: skip
    t = table()
    mem = measured_memory(command)
    if mem:
        need = (mem["main_mb"] + jobs * mem["worker_mb"]) * 1e6
        out["memory_bytes"] = [need * 0.75, need * 1.5]
        notes.append(f"memory: from run {mem['run']} ({mem['main_mb']:.0f} MB main + "
                     f"{mem['worker_mb']:.0f} MB per worker, x {jobs} workers)")  # fmt: skip
    elif command in t["memory_gb_per_worker"]:
        need = t["memory_gb_per_worker"][command] * jobs * 1e9
        out["memory_bytes"] = [need * 0.75, need * 1.5]
        notes.append(f"memory: {t['memory_gb_per_worker'][command]} GB per worker (measured on "
                     "TRAIN_03)")  # fmt: skip
    else:
        notes.append("memory: not measured yet (it is recorded when a run of this command ends)")
    if command == "generate":
        cc = class_counts(cfg)
        out["objects"], out["exact_sizes"] = cc["total"], cc["exact"]
        notes.append(f"objects: {cc['note']}")
        per, parts = _disk_per_object(cfg)
        out["disk_bytes"] = _range(cc["total"] * per)
        notes.append(f"disk: {per / 1e3:.0f} kB per object ({', '.join(parts)})")
        meas = measured_class_seconds()
        ws_table = t["generate_worker_seconds"]
        total = 0.0
        sources = {"run": 0, "table": 0, "unknown": 0}
        for c, n in cc["sizes"].items():
            if c in meas:
                ws, src = meas[c]["worker_seconds"], "run"
            elif c in ws_table:
                ws, src = float(ws_table[c]), "table"
            else:
                ws, src = float(t["generate_worker_seconds_unknown"]), "unknown"
            sources[src] += 1
            sec = ws * n / jobs
            total += sec
            out["classes"].append({"cls": c, "n": n, "seconds": sec, "source": src})
        out["seconds"] = _range(total)
        notes.append(
            f"time: worker-seconds per object from earlier runs ({sources['run']} classes), the "
            f"TRAIN_03 table ({sources['table']}) or a guess ({sources['unknown']}), / {jobs} "
            "workers; more surveys than TRAIN_03's 7 take longer"
        )
        return out
    n_obj = _dataset_objects(dataset)
    out["objects"] = n_obj
    if n_obj is None:
        notes.append("objects: unknown (open a dataset)")
        return out
    d = t["disk"]
    if command == "add-survey":
        out["disk_bytes"] = _range(n_obj * surveys * d["per_madeup_survey"])
        out["seconds"] = _range(n_obj * surveys * t["add_survey_worker_seconds"] / jobs)
        notes.append(f"disk and time: {surveys} survey(s) x {n_obj:,} objects, measured on "
                     "made-up surveys (real surveys can be larger)")  # fmt: skip
    elif command == "add-host-images":
        out["disk_bytes"] = _range(n_obj * d["host_images"])
        notes.append("disk: host images measured on TRAIN_03_dev; time not measured yet")
    elif command == "add-host-seds":
        out["disk_bytes"] = _range(n_obj * d["host_seds"])
        notes.append("disk: host spectra measured on TRAIN_03_dev; time not measured yet")
    elif command == "add-spectra":
        out["disk_bytes"] = _range(n_obj * d["spectra"])
        notes.append("disk: spectra measured on TRAIN_03_dev; time not measured yet")
    return out


def half_machine() -> dict[str, Any]:
    """Half of this machine's memory and cores: the default caps for runs started from the page.

    Returns
    -------
    dict
        ``memory`` (for example ``"31G"``), ``cpus`` and ``nice`` (10).
    """
    total = None
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                total = int(line.split()[1]) * 1024
    except OSError:
        pass
    ncpu = os.cpu_count() or 2
    mem = f"{max(1, math.floor(total / 2 / 2**30))}G" if total else None
    return {"memory": mem, "cpus": max(1, ncpu // 2), "nice": 10}
