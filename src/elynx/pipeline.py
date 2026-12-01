"""High-level generation pipeline: config -> surveys -> per-class simulation -> files."""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from pathlib import Path

import numpy as np
from astropy.cosmology import FlatLambdaCDM

from elynx import PROJECT_ROOT
from elynx.config import available_classes, load_class_config
from elynx.hosts import HostLibrary, MWDust
from elynx.io import ModelWriter, write_top_level
from elynx.models.factory import build_model
from elynx.simulate import SimContext, run_class
from elynx.surveys import build_survey
from elynx.zmax import estimate_zmax

logger = logging.getLogger(__name__)

MAX_JOBS = 16  # half of the 32 hardware threads (project resource rule)


def resolve_classes(spec) -> list[str]:
    if spec in (None, "transients", "transient"):
        return [c for c in available_classes() if load_class_config(c).get("category", "transient") == "transient"]
    if spec == "all":
        return available_classes()
    if isinstance(spec, str):
        return [s.strip() for s in spec.split(",")]
    return list(spec)


def output_root(cfg) -> Path:
    root = Path(cfg.get("output_root", "output"))
    return root if root.is_absolute() else PROJECT_ROOT / root


def trigger_surveys(cfg, surveys) -> list:
    """Surveys allowed to trigger (and therefore to set the detectability z_max)."""
    sel = cfg.get("trigger", {}).get("surveys", "any")
    if sel in (None, "any"):
        return surveys
    sel = [sel] if isinstance(sel, str) else list(sel)
    out = [s for s in surveys if s.name in sel]
    if not out:
        raise ValueError(f"trigger.surveys {sel} matches none of {[s.name for s in surveys]}")
    return out


def zmax_cache_key(cfg) -> str:
    return hashlib.md5(
        json.dumps([cfg["surveys"], cfg.get("survey_overrides"), cfg["redshift"], cfg.get("min_band_coverage"),
                    cfg.get("trigger", {}).get("surveys", "any")], sort_keys=True, default=str).encode()
    ).hexdigest()[:10]


def build_surveys(cfg) -> list:
    overrides = cfg.get("survey_overrides", {}) or {}
    return [build_survey(name, overrides.get(name)) for name in cfg["surveys"]]


def generate(cfg: dict, log=print) -> list[dict]:
    jobs = min(int(cfg.get("jobs", 1)), MAX_JOBS)
    cosmo = FlatLambdaCDM(H0=cfg["cosmology"]["H0"], Om0=cfg["cosmology"]["Om0"])
    classes = resolve_classes(cfg.get("classes"))
    genversion = cfg["genversion"]
    root = output_root(cfg)
    log(f"elynx: GENVERSION={genversion} -> {root / genversion}")
    log(f"  classes: {classes}")
    t = time.time()
    surveys = build_surveys(cfg)
    log(f"  surveys: {[s.name for s in surveys]} (built in {time.time() - t:.0f}s)")
    dust = MWDust(cfg.get("mw_dust", {}))
    hosts = HostLibrary(cfg["hosts"], cosmo) if cfg.get("hosts", {}).get("enabled", True) else None

    survey_key = zmax_cache_key(cfg)
    trig_surveys = trigger_surveys(cfg, surveys)
    log(f"  trigger surveys: {[s.name for s in trig_surveys]}")

    summary = []
    seed_rng = np.random.default_rng(cfg.get("seed", 0))
    id_start = int(cfg.get("snid_start", 1))
    for cname in classes:
        tc = time.time()
        ccfg = load_class_config(cname)
        prefix = f"{genversion}_{cname}"
        if cfg.get("resume", False) and (root / genversion / prefix / f"{prefix}.README").exists():
            # Finished in an earlier, interrupted run: consume the same random draws and SNID
            # range so the remaining classes match an uninterrupted run exactly.
            if cfg["redshift"].get("zmax_cut", True):
                seed_rng.integers(1 << 31)
            seed_rng.integers(1 << 62)
            id_start += 10_000_000
            log(f"[{cname}] already complete, skipped (--resume)")
            continue
        if cfg.get("resume", False) and (root / genversion / prefix).exists():
            shutil.rmtree(root / genversion / prefix)  # partial folder from the interrupted class
            log(f"[{cname}] removed incomplete output from the interrupted run")
        spec = build_model(ccfg)
        zmin = max(ccfg.get("redshift", {}).get("min", cfg["redshift"]["min"]), 0.0)
        zmax = min(ccfg.get("redshift", {}).get("max", cfg["redshift"]["max"]), cfg["redshift"]["max"])
        if cfg["redshift"].get("zmax_cut", True):
            zdet = estimate_zmax(spec, trig_surveys, cfg, cosmo, seed=int(seed_rng.integers(1 << 31)),
                                 cache_key=f"{cname}|{survey_key}")
            zmax = min(zmax, zdet)
        zmin = min(zmin, zmax * 0.5)
        log(f"[{cname}] z range [{zmin:.3f}, {zmax:.3f}]  (z_max cut {'on' if cfg['redshift'].get('zmax_cut', True) else 'off'})")
        ctx = SimContext(ccfg, spec, surveys, cfg, cosmo, (zmin, zmax), hosts, dust)

        def progress(n_acc, n_sim, _c=cname):
            if n_sim % (cfg.get("batch_size", 50) * 20) == 0:
                log(f"  [{_c}] accepted {n_acc}/{cfg['n_per_class']} after {n_sim} simulated")

        writer = ModelWriter(root / genversion / prefix, prefix, cfg.get("format", "both"),
                             int(cfg.get("objects_per_file", 1000)))
        res = run_class(
            ctx,
            n_target=int(cfg["n_per_class"]),
            seed=int(seed_rng.integers(1 << 62)),
            jobs=jobs,
            batch_size=int(cfg.get("batch_size", 50)),
            max_factor=float(cfg.get("max_attempt_factor", 300)),
            id_start=id_start,
            progress=progress,
            sink=writer.add,
        )
        id_start += 10_000_000  # disjoint SNID ranges per class
        n_written = res["n_accepted"]
        readme = {
            "model": cname,
            "gentype": ccfg.get("gentype"),
            "classid": ccfg.get("classid"),
            "class_config": ccfg,
            "model_meta": {k: v for k, v in spec.meta.items() if k not in ("template_params", "peak_phase_b")},
            "redshift_range": [zmin, zmax],
            "surveys": {s.name: s.meta.get("source") for s in surveys},
            "n_generated": res["n_sim"],
            "n_written": n_written,
            "run_config": cfg,
        }
        writer.close(readme)
        summary.append({"model": cname, "gentype": ccfg.get("gentype", -9), "classid": ccfg.get("classid", -9),
                        "n_gen": res["n_sim"], "n_write": n_written, "zmin": zmin, "zmax": zmax,
                        "seconds": time.time() - tc})
        log(f"[{cname}] wrote {n_written} objects (simulated {res['n_sim']}, eff {n_written / max(res['n_sim'], 1):.3f}) "
            f"in {(time.time() - tc) / 60:.1f} min")
        if n_written < cfg["n_per_class"]:
            log(f"  WARNING: only {n_written} of {cfg['n_per_class']} objects passed the trigger before the attempt cap")
        write_top_level(root, genversion, summary, cfg)
    return summary
