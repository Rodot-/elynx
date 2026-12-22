"""Add surveys to an existing dataset: new observations of the *same* objects.

Every quantity that defines an object's model state is stored in its HEAD row (``RA``,
``DEC``, ``SIM_REDSHIFT_CMB``, ``SIM_T0``, ``SIM_MWEBV`` and the class parameters
``SIM_<param>``), so the noiseless light curve can be rebuilt exactly and observed by a
survey that was not part of the original run.  ``elynx add-survey``:

1. checks that the run configuration is compatible with the dataset and *verifies* the
   rebuild: for ``verify`` objects per class the noiseless TRUEGRID fluxes of an existing
   survey are recomputed and compared with the stored values (refuses on mismatch unless
   ``force``);
2. for every chunk, simulates the new survey(s) exactly as ``simulate_batch`` would
   (time shift / field group, observation window, band coverage, noise, detections,
   triggered follow-up, TRUEGRID rows on the object's existing grid) with random numbers from
   ``SeedSequence([seed, crc32(class), crc32("addsurvey:" + LABEL), SNID])``;
3. rewrites HEAD (new ``NOBS_/NDET_/TRIGGER_/SIM_TSHIFT_/SIM_FIELDGROUP_/FOLLOWUP_<LABEL>``
   columns, updated ``NOBS``), PHOT (rows merged in time order, pointers rebuilt) and
   TRUEGRID, keeping every existing value unchanged;
4. records provenance: FITS ``ADDSURV``/``ADDSDATE`` keys and Parquet metadata
   (``ADDED_SURVEYS = LABEL@run_id``), the model README, ``A_HISTORY.TXT`` and
   ``A_DATASET.json`` (``added_surveys``; the survey joins the dataset fingerprint).

Added surveys never take part in the trigger: the object selection is unchanged.  Chunk
processing is idempotent (rows of the added labels are dropped and recomputed), so an
interrupted run is continued by running the same command again.
"""

from __future__ import annotations

import json
import os
import shutil
import sys
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from astropy.cosmology import FlatLambdaCDM

from elynx import __version__, recipe
from elynx.bogus import settings as bogus_settings
from elynx.config import load_class_config
from elynx.host_noise import host_info
from elynx.io import (
    FORMAT_TEXT,
    OPTIONAL_PHOT_COLS,
    annotate_readme,
    chunk_format,
    chunk_stems,
    read_chunk,
    write_dump,
    write_frames,
)
from elynx.models.factory import LABEL, ModelSpec, build_model
from elynx.models.sed_extension import apply_sed_extension
from elynx.pipeline import (
    COMPAT_KEYS,
    MAX_JOBS,
    _class_hash,
    _history,
    _load_meta,
    _now,
    _save_meta,
    build_surveys,
    compat_value,
    git_commit,
    negative_flux,
    survey_overrides,
    write_madeup_files,
)
from elynx.simulate import (
    C_KMS,
    PHOTFLAG_DETECT,
    PHOTFLAG_SATURATED,
    counted_detections,
    find_trigger,
    followup_observations,
    observe,
    observed_redshift_distance,
    passband_rest_ok,
    truth_grid_rows,
)
from elynx.surveys import build_survey

_CTX: dict | None = None


# ----------------------------------------------------------------------------- model state from
# HEAD
# SIM_* HEAD columns written before the class parameters (a parameter with one of these names
# overwrote the column in datasets made before simulate.param_column existed)
_RESERVED = {
    "TYPE_INDEX",
    "CLASSID",
    "TYPE_NAME",
    "REDSHIFT_CMB",
    "DLMU",
    "MWEBV",
    "T0",
    "PEAKMJD",
    "RATE_WEIGHT",
}


def object_params(spec: ModelSpec, head: pd.DataFrame) -> dict:
    """Per-object class parameters (as ``simulate_batch``'s ``class_par``) from SIM_* columns.

    Parameters
    ----------
    spec : ModelSpec
        The class's model.
    head : pandas.DataFrame
        HEAD rows of the objects.

    Returns
    -------
    dict
        {parameter name: array with one value per object}.
    """
    names = set(spec.param_names) | set(spec.model.setters) | {"lens_dt_max"}
    skip = {"redshift", "t0", "ra", "dec", "distance", "mwebv"}
    out: dict[str, np.ndarray] = {}
    for k in sorted(names - skip):
        col = f"SIM_PAR_{k}" if f"SIM_PAR_{k}" in head.columns else f"SIM_{k}"
        if col in head.columns:
            out[k] = head[col].to_numpy()
    return out


def explosion_time(spec: ModelSpec, head: pd.DataFrame, par: dict) -> np.ndarray:
    """Model t0 of each object.

    Datasets made before ``simulate.param_column`` stored a library parameter named ``T0``
    (POSSIS kilonova temperature, class KN_B19) in ``SIM_T0``; t0 is then recovered exactly from
    ``SIM_PEAKMJD = t0 + peak_phase_B[template] * (1 + z)``.

    Parameters
    ----------
    spec : ModelSpec
        The class's model.
    head : pandas.DataFrame
        HEAD rows of the objects.
    par : dict
        Per-object parameters, from `object_params`.

    Returns
    -------
    numpy.ndarray
        t0 (MJD) of each object.
    """
    legacy = [k for k in spec.param_names if k in _RESERVED and f"SIM_PAR_{k}" not in head.columns]
    if not legacy:
        return head["SIM_T0"].to_numpy(float)
    if legacy != ["T0"] or "peak_phase_b" not in spec.meta:
        raise ValueError(
            f"class parameters {legacy} overwrote HEAD columns; the objects cannot be rebuilt"
        )
    ppb = np.asarray(spec.meta["peak_phase_b"], float)[
        np.asarray(par.get("selected_template", 0), int)
    ]
    return head["SIM_PEAKMJD"].to_numpy(float) - ppb * (1 + light_redshift(head))


def host_library_for_noise(cfg: dict, cosmo: FlatLambdaCDM) -> Any:
    """The host library when the dataset was made with ``host_noise``.

    Parameters
    ----------
    cfg : dict
        The dataset's stored run settings.
    cosmo : astropy.cosmology.FlatLambdaCDM

    Returns
    -------
    elynx.hosts.HostLibrary or None
        None when host noise is off or the dataset has no hosts.
    """
    if not cfg.get("host_noise") or not cfg.get("hosts", {}).get("enabled", True):
        return None
    from elynx.hosts import HostLibrary

    return HostLibrary(cfg["hosts"], cosmo)


def light_redshift(head: pd.DataFrame) -> np.ndarray:
    """The redshift the light was simulated at: cosmological, plus ``SIM_VPEC`` if stored (#31).

    Parameters
    ----------
    head : pandas.DataFrame

    Returns
    -------
    numpy.ndarray
    """
    z = head["SIM_REDSHIFT_CMB"].to_numpy(float)
    if "SIM_VPEC" not in head:
        return z
    return (1.0 + z) * (1.0 + head["SIM_VPEC"].to_numpy(float) / C_KMS) - 1.0


def rebuild_states(
    spec: ModelSpec, head: pd.DataFrame, cosmo: FlatLambdaCDM
) -> tuple[list, list[dict]]:
    """Model states and per-object parameter dicts for the objects in ``head``.

    Parameters
    ----------
    spec : ModelSpec
        The class's model.
    head : pandas.DataFrame
        HEAD rows of the objects.
    cosmo : astropy.cosmology.FlatLambdaCDM
        The dataset's cosmology.

    Returns
    -------
    states : list
        One LightCurveLynx model state per object.
    params : list of dict
        One parameter dict per object.
    """
    n = len(head)
    vpec = head["SIM_VPEC"].to_numpy(float) if "SIM_VPEC" in head else None
    z, dist = observed_redshift_distance(cosmo, head["SIM_REDSHIFT_CMB"].to_numpy(float), vpec)
    if (
        "SIM_LENSDMU" in head
    ):  # weak lensing (issue #31); NaN in objects of strongly lensed classes
        dist = dist * 10 ** (0.2 * np.nan_to_num(head["SIM_LENSDMU"].to_numpy(float)))
    par = object_params(spec, head)
    given = {
        "ra": head["RA"].to_numpy(float),
        "dec": head["DEC"].to_numpy(float),
        "redshift": z,
        "t0": explosion_time(spec, head, par),
        "distance": dist,
        "mwebv": head["SIM_MWEBV"].to_numpy(),
    }
    for k, v in par.items():
        if k in spec.model.setters:
            given[k] = np.asarray(v)
    if n == 1:  # single-sample graphs want scalars
        given = {k: np.asarray(v).reshape(-1)[0].item() for k, v in given.items()}
    states = spec.model.sample_parameters(
        given_args={LABEL: given}, num_samples=n, rng_info=np.random.default_rng(0)
    )
    states = [states] if n == 1 else list(states)
    params = [{k: (v[i] if np.ndim(v) else v) for k, v in par.items()} for i in range(n)]
    return states, params


def _object_grid(grid: pd.DataFrame | None, snid: str) -> tuple[np.ndarray, float] | None:
    """Existing TRUEGRID time axis of one object (None if it has no grid)."""
    if grid is None:
        return None
    g = grid[grid["SNID"] == snid]
    if len(g) == 0:
        return None
    r = g.iloc[0]
    return float(r["MJD_START"]) + float(r["MJD_STEP"]) * np.arange(int(r["NGRID"])), float(
        r["MJD_STEP"]
    )


# ----------------------------------------------------------------------------- verification
def verify_class(
    spec: ModelSpec,
    chunk: dict,
    surveys_by_name: dict,
    cosmo: FlatLambdaCDM,
    cfg: dict,
    n: int = 3,
    rtol: float = 1e-3,
) -> dict:
    """Recompute stored TRUEGRID fluxes of an existing survey for ``n`` objects.

    Parameters
    ----------
    spec : ModelSpec
        The class's model.
    chunk : dict
        A chunk as read by ``read_chunk`` (``head`` and ``grid`` are used).
    surveys_by_name : dict
        {survey label: SurveySetup} of the surveys already in the dataset.
    cosmo : astropy.cosmology.FlatLambdaCDM
        The dataset's cosmology.
    cfg : dict
        Run configuration.
    n : int
        Number of objects to check.
    rtol : float
        Largest relative error that counts as a match.

    Returns
    -------
    dict
        ``checked`` (number of objects), ``max_rel_err`` and ``ok``.
    """
    head, grid = chunk["head"], chunk["grid"]
    if grid is None or n <= 0:
        return {"checked": 0, "max_rel_err": float("nan")}
    snids = [s for s in head["SNID"] if (grid["SNID"] == s).any()][:n]
    sub = head[head["SNID"].isin(snids)].reset_index(drop=True)
    states, params = rebuild_states(spec, sub, cosmo)
    worst = 0.0
    for i, snid in enumerate(sub["SNID"]):
        g = grid[(grid["SNID"] == snid) & grid["SURVEY"].isin(list(surveys_by_name))]
        for _, r in g.head(3).iterrows():
            s = surveys_by_name[r["SURVEY"]]
            t = float(r["MJD_START"]) + float(r["MJD_STEP"]) * np.arange(int(r["NGRID"]))
            ref = np.asarray(r["SIM_FLUXCAL_TRUE"], float)
            new = truth_grid_rows(
                s, spec, states[i], params[i], t, float(r["MJD_STEP"]), {r["BAND"]: True}
            )
            val = np.asarray(new[0]["SIM_FLUXCAL_TRUE"], float)
            scale = max(np.max(np.abs(ref)), 1e-30)
            worst = max(worst, float(np.max(np.abs(val - ref)) / scale))
    return {"checked": len(sub), "max_rel_err": worst, "ok": worst <= rtol}


# ----------------------------------------------------------------------------- one chunk
def _seed(seed: int, cname: str, label: str, snid: str) -> np.random.Generator:
    ss = np.random.SeedSequence(
        [
            int(seed),
            zlib.crc32(cname.encode()),
            zlib.crc32(f"addsurvey:{label}".encode()),
            int(snid),
        ]
    )
    return np.random.default_rng(ss)


def augment_chunk(ctx: dict, model_dir: Path, stem: str) -> dict:
    """Add the new surveys to one chunk (idempotent).  Returns counts and the new HEAD table."""
    spec, cfg, cosmo, cname = ctx["spec"], ctx["cfg"], ctx["cosmo"], ctx["class"]
    new_surveys, ref, run_id = ctx["new_surveys"], ctx["ref"], ctx["run_id"]
    labels = [s.name for s in new_surveys]
    ch = read_chunk(model_dir, stem)
    head, phot, grid = ch["head"].copy(), ch["phot"], ch["grid"]
    # idempotency: drop anything an earlier (partial) run of these labels wrote
    phot = phot[~phot["SURVEY"].isin(labels)]
    if grid is not None:
        grid = grid[~grid["SURVEY"].isin(labels)]
    drop = [
        c
        for c in head.columns
        if any(
            c.endswith(f"_{lab}")
            and c.split("_")[0] in ("NOBS", "NDET", "TRIGGER", "FOLLOWUP", "SIM")
            for lab in labels
        )
    ]
    head = head.drop(columns=drop)

    trig = cfg.get("trigger", {})
    bogus_cfg = bogus_settings(cfg)
    win = cfg.get("window", {})
    pre, post = win.get("pre_detection_days"), win.get("post_detection_days")
    min_cov = cfg.get("min_band_coverage", 0.95)
    wb, wa = spec.window_rest
    states, params = rebuild_states(spec, head, cosmo)
    t0s = explosion_time(spec, head, object_params(spec, head))
    new_phot, new_grid = [], []
    cols: dict[str, Any] = {}
    n_obs = 0
    zl = light_redshift(head)
    for i, h in enumerate(head.to_dict("records")):
        snid, z, t0 = str(h["SNID"]), float(zl[i]), float(t0s[i])
        state, p_i = states[i], params[i]
        wr = spec.wave_range(p_i)
        w_lo = t0 + wb * (1 + z) - (pre or 0.0)
        w_hi = t0 + wa * (1 + z) + (post or 0.0) + float(p_i.get("lens_dt_max", 0.0))
        if "SIM_WINDOW_LO" in h:  # same span for every class (window.baseline_days)
            w_lo, w_hi = float(h["SIM_WINDOW_LO"]), float(h["SIM_WINDOW_HI"])
        tg = _object_grid(grid, snid)
        host_i = (
            host_info(h, ctx["hosts"], use_spectrum=bool(cfg.get("hosts", {}).get("sed")))
            if ctx.get("hosts") is not None
            else None
        )
        det_key = (int(cfg.get("seed", 0)), cname, "addsurvey", int(snid))
        for s in new_surveys:
            rng = _seed(cfg.get("seed", 0), cname, s.name, snid)
            valid = {f: passband_rest_ok(s.passbands[f], z, wr, min_cov) for f in s.filter_names}
            ph = None
            if s.kind == "survey":
                if cfg.get("time_shift", "random") == "fixed":
                    tshift = s.time_range[0] - ref.time_range[0]
                else:
                    a, b = s.time_range
                    tshift = rng.uniform(a, b) - t0
                cols.setdefault(f"SIM_TSHIFT_{s.name}", []).append(tshift)
                if s.location_free:
                    groups = list(s.field_weights)
                    w = np.array([s.field_weights[g] for g in groups], float)
                    fg = groups[rng.choice(len(groups), p=w / w.sum())]
                    cols.setdefault(f"SIM_FIELDGROUP_{s.name}", []).append(fg)
                    idx = np.nonzero(
                        (s.field_groups() == fg)
                        & (s.times >= w_lo + tshift)
                        & (s.times <= w_hi + tshift)
                    )[0]
                else:
                    idx = np.asarray(
                        s.obstable.range_search(
                            np.array([h["RA"]]),
                            np.array([h["DEC"]]),
                            t_min=np.array([w_lo + tshift]),
                            t_max=np.array([w_hi + tshift]),
                        )[0],
                        dtype=int,
                    )
                if len(idx):
                    filt = s.filters[idx]
                    keep = np.array([valid.get(f, False) for f in filt])
                    idx, filt = idx[keep], filt[keep]
                if len(idx):
                    order = np.argsort(s.times[idx])
                    idx, filt = idx[order], filt[order]
                    t_native = s.times[idx]
                    ph = observe(
                        s,
                        spec,
                        state,
                        p_i,
                        t_native - tshift,
                        t_native,
                        filt,
                        idx,
                        rng,
                        det_key,
                        host_i,
                        dec=float(h["DEC"]),
                    )
            elif s.kind == "followup":
                trig_label = s.meta["followup"].get("trigger_survey", "LSST")
                t_tr = (
                    float(h["MJD_TRIGGER"])
                    if int(h.get(f"TRIGGER_{trig_label}", 0) or 0) == 1
                    else None
                )
                ph = followup_observations(
                    s,
                    spec,
                    state,
                    p_i,
                    t_tr,
                    z,
                    valid,
                    rng,
                    window=(w_lo, w_hi),
                    trigger_survey=ctx["old_by_label"].get(trig_label),
                    det_key=det_key,
                    host=host_i,
                )
                cols.setdefault(f"FOLLOWUP_{s.name}", []).append(int(ph is not None))
            if s.kind != "truth":
                if (
                    ph is not None
                    and (pre is not None or post is not None)
                    and np.isfinite(float(h["MJD_DETECT_FIRST"]))
                ):
                    lo = float(h["MJD_DETECT_FIRST"]) - (pre if pre is not None else np.inf)
                    hi = float(h["MJD_DETECT_LAST"]) + (post if post is not None else np.inf)
                    ph = ph[(ph["MJD"] >= lo) & (ph["MJD"] <= hi)]
                nob = 0 if ph is None else len(ph)
                ndet = 0 if ph is None else int(ph["DETECT"].sum())
                cols.setdefault(f"NOBS_{s.name}", []).append(nob)
                cols.setdefault(f"NDET_{s.name}", []).append(ndet)
                if getattr(s, "bogus", None) is not None:
                    nbog = (
                        0
                        if ph is None or "SIM_BOGUS" not in ph
                        else int((ph["SIM_BOGUS"] > 0).sum())
                    )
                    cols.setdefault(f"SIM_NBOGUS_{s.name}", []).append(nbog)
                if s.kind == "survey":
                    tt = (
                        None
                        if ph is None or not len(ph)
                        else find_trigger(
                            ph["MJD"].to_numpy(),
                            counted_detections(ph, bogus_cfg),
                            trig.get("min_detections", 2),
                            trig.get("min_sep_days", 0.02),
                        )
                    )
                    cols.setdefault(f"TRIGGER_{s.name}", []).append(int(tt is not None))
                if ph is not None and len(ph):
                    flag = np.where(ph["DETECT"], PHOTFLAG_DETECT, 0) + np.where(
                        ph["SATURATED"], PHOTFLAG_SATURATED, 0
                    )
                    new_phot.append(
                        ph.assign(PHOTFLAG=flag.astype(np.int32), SNID=snid).drop(
                            columns=["DETECT", "SATURATED", "OBS_INDEX"]
                        )
                    )
                    n_obs += len(ph)
            if tg is not None:
                new_grid += [
                    dict(r, SNID=snid)
                    for r in truth_grid_rows(s, spec, state, p_i, tg[0], tg[1], valid)
                ]

    # merge (existing values untouched; rows in time order per object). Optional columns follow the
    # chunk:
    # a chunk written without EXPTIME (elynx < 0.3.0) does not get one.
    if new_phot:
        extra = [c for c in OPTIONAL_PHOT_COLS if c not in phot.columns]
        new_phot = [p.drop(columns=extra, errors="ignore") for p in new_phot]
    phot = pd.concat([phot] + new_phot, ignore_index=True) if new_phot else phot
    if "SIM_BOGUS" in phot:  # surveys without false detections have none
        phot["SIM_BOGUS"] = phot["SIM_BOGUS"].fillna(0).astype(np.int8)
    phot = phot.sort_values(["MJD", "SURVEY"], kind="stable").reset_index(drop=True)
    snid_order = {s: k for k, s in enumerate(head["SNID"])}
    if grid is not None:
        if new_grid:
            grid = pd.concat([grid, pd.DataFrame(new_grid)], ignore_index=True)
        grid = grid.iloc[
            np.argsort(grid["SNID"].map(snid_order).to_numpy(), kind="stable")
        ].reset_index(drop=True)
    for k, v in cols.items():
        head[k] = v
    head["NOBS"] = (
        phot.groupby("SNID")
        .size()
        .reindex(head["SNID"])
        .fillna(0)
        .astype(head["NOBS"].dtype)
        .to_numpy()
    )

    prov = dict(ch["provenance"])
    prev = [
        x
        for x in str(prov.get("ADDED_SURVEYS", "")).split(",")
        if x and x.split("@")[0] not in labels
    ]
    prov["ADDED_SURVEYS"] = ",".join(prev + [f"{lab}@{run_id}" for lab in labels])
    prov["ADDED_SURVEYS_DATE"] = ctx["run_date"]

    tmp = Path(model_dir) / ".addsurvey_tmp"
    write_frames(head, phot, grid, tmp, stem, ch["format"], prov)
    # move into place; HEAD last (it marks the chunk as done)
    names = [f"{stem}_{k}" for k in ("PHOT", "TRUEGRID", "HEAD")]
    for name in names:
        for sub, ext in (("", ".FITS.gz"), ("parquet", ".parquet")):
            src = tmp / sub / f"{name}{ext}"
            if src.exists():
                os.replace(src, Path(model_dir) / sub / f"{name}{ext}")
    return {"stem": stem, "n_obj": len(head), "n_obs": n_obs}


def _chunk_done(model_dir: Path, stem: str, labels: list[str], run_id: int) -> bool:
    from elynx.io import read_provenance

    fmt = chunk_format(model_dir, stem)
    path = (
        (Path(model_dir) / "parquet" / f"{stem}_HEAD.parquet")
        if fmt != "fits"
        else (Path(model_dir) / f"{stem}_HEAD.FITS.gz")
    )
    have = str(read_provenance(path).get("ADDED_SURVEYS", "")).split(",")
    return all(f"{lab}@{run_id}" in have for lab in labels)


def _record_classes(run: dict, classes: list[str], present: list[str], summary: dict) -> list[str]:
    """Add this call's classes to an add-survey run record; return the classes still missing.

    ``present`` is every class of the dataset. The run counts as complete once
    ``run["classes_done"]`` covers all of them.
    """
    run["classes_done"] = sorted(set(run.get("classes_done", [])) | set(classes))
    run["summary"] = {**run.get("summary", {}), **summary}
    return [c for c in present if c not in run["classes_done"]]


def _worker(args: tuple[str | Path, str]) -> dict:
    model_dir, stem = args
    assert _CTX is not None  # set by add_surveys before the workers start
    out = augment_chunk(_CTX, Path(model_dir), stem)
    return out


# ----------------------------------------------------------------------------- driver
def add_surveys(
    cfg: dict,
    dataset: Path,
    survey_names: list[str],
    classes: list[str] | None = None,
    jobs: int = 1,
    verify: int = 3,
    force: bool = False,
    overwrite_survey: bool = False,
    log: Callable[[str], object] = print,
) -> dict:
    """Add ``survey_names`` (survey config names, e.g. ``decam``) to an existing dataset.

    Parameters
    ----------
    cfg : dict
        Run configuration; it must match the one the dataset was made with.
    dataset : Path
        Dataset folder.
    survey_names : list of str
        Survey config names to add.
    classes : list of str, optional
        Only these classes (default: all).
    jobs : int
        Parallel worker processes.
    verify : int
        Objects per class whose stored true fluxes are recomputed first.
    force : bool
        Continue when the configuration differs or the check fails.
    overwrite_survey : bool
        Redo a survey added earlier with add-survey.
    log : callable
        Progress messages.

    Returns
    -------
    dict
        ``run_id``, ``labels``, ``classes`` (summary per class of this call) and ``missing``
        (classes that do not have the surveys yet; empty once every class has them).
    """
    global _CTX
    ddir = Path(dataset)
    meta = _load_meta(ddir) if ddir.exists() else None
    if meta is None:
        raise FileNotFoundError(f"{ddir} is not an elynx dataset (no A_DATASET.json)")
    genversion = meta["genversion"]
    fp = meta["fingerprint"]

    # ---- compatibility of the run configuration with the dataset
    diff = [
        k
        for k in COMPAT_KEYS
        if k not in ("surveys", "survey_overrides")
        and json.dumps(compat_value(fp, k), sort_keys=True, default=str)
        != json.dumps(compat_value(cfg, k), sort_keys=True, default=str)
    ]
    if not set(cfg["surveys"]) <= set(fp["surveys"]):
        diff.append("surveys")
    if diff and not force:
        raise ValueError(
            f"add-survey: configuration differs from the dataset in {diff}; pass the "
            f"config used to make "
            "the dataset (or --force)."
        )
    cosmo = FlatLambdaCDM(H0=cfg["cosmology"]["H0"], Om0=cfg["cosmology"]["Om0"])
    old_cfg = dict(
        cfg, surveys=list(fp["surveys"]), survey_overrides=fp.get("survey_overrides") or {}
    )
    old_surveys = build_surveys(old_cfg)
    old_labels = {s.name for s in old_surveys}
    added_before = {a["label"] for a in meta.get("added_surveys", [])}
    overrides = cfg.get("survey_overrides", {}) or {}
    new_surveys = [build_survey(n, survey_overrides(cfg, n)) for n in survey_names]
    labels = [s.name for s in new_surveys]
    for s in new_surveys:
        if s.name in old_labels and not (overwrite_survey and s.name in added_before):
            raise ValueError(
                f"survey {s.name} is already in the dataset"
                + (
                    " (added by add-survey; use --overwrite-survey to redo it)"
                    if s.name in added_before
                    else " (part of the original run; it cannot be replaced)"
                )
            )
    old_surveys = [s for s in old_surveys if s.name not in labels]
    ref = old_surveys[0]
    write_madeup_files(ddir, new_surveys, log)

    # ---- run record (an unfinished add-survey run of the same labels is continued)
    run_records = meta.setdefault("runs", [])
    prev = [
        r
        for r in run_records
        if r.get("mode") == "add_survey"
        and r.get("labels") == labels
        and r.get("status") != "done"
    ]
    if prev:
        run = prev[-1]
        git_now = git_commit()
        log(f"  continuing unfinished add-survey run {run['run_id']} for {labels}")
        resume = {
            "date": _now(),
            "git": git_now,
            "elynx_version": __version__,
            "command": " ".join(sys.argv),
        }
        run.setdefault("resumes", []).append(resume)
        _save_meta(ddir, meta)
        _history(
            ddir,
            f"RUN {run['run_id']:03d} RESUME {resume['date']} git={git_now} elynx={__version__}",
        )
    else:
        run = {
            "run_id": len(run_records) + 1,
            "date": _now(),
            "mode": "add_survey",
            "git": git_commit(),
            "elynx_version": __version__,
            "command": " ".join(sys.argv),
            "surveys": list(survey_names),
            "labels": labels,
            "status": "running",
            "overwrite_survey": bool(overwrite_survey),
            "force": bool(force),
        }
        git_now = run["git"]
        run_records.append(run)
        _save_meta(ddir, meta)
        _history(
            ddir,
            f"RUN {run['run_id']:03d} START {run['date']} mode=add_survey "
            f"git={run['git']} elynx={__version__} "
            f"surveys={','.join(labels)}",
        )
        _history(ddir, f"RUN {run['run_id']:03d} CMD   {run['command']}")
        if diff:
            _history(
                ddir, f"RUN {run['run_id']:03d} NOTE  --force: configuration differs in {diff}"
            )
    run_id = run["run_id"]

    all_classes = sorted(meta.get("snid_blocks", {}))
    present = [c for c in all_classes if (ddir / f"{genversion}_{c}").is_dir()]
    classes = [c for c in (classes or all_classes) if (ddir / f"{genversion}_{c}").is_dir()]
    jobs = max(1, min(int(jobs), MAX_JOBS))
    from elynx import runs  # progress events (the dashboard's live runs, #144)

    summary = {}
    for i_class, cname in enumerate(classes, 1):
        runs.step(cname, i_class, len(classes))
        prefix = f"{genversion}_{cname}"
        mdir = ddir / prefix
        stems = chunk_stems(mdir)
        if not stems:
            continue
        ccfg = load_class_config(cname)
        h_old = (meta.get("class_hashes") or {}).get(cname)
        if h_old and h_old != _class_hash(ccfg) and not force:
            raise ValueError(
                f"[{cname}] class config changed since the dataset was made (hash {h_old} != "
                f"{_class_hash(ccfg)}); use --force to add surveys anyway."
            )
        spec = build_model(ccfg)
        # as the dataset was made, also with --force
        spec.clip_negative = negative_flux(fp) == "zero"
        apply_sed_extension(spec, fp)
        if verify > 0:
            v = verify_class(
                spec,
                read_chunk(mdir, stems[0]),
                {s.name: s for s in old_surveys},
                cosmo,
                cfg,
                verify,
            )
            log(
                f"  [{cname}] verify: rebuilt TRUEGRID of {v['checked']} objects, max "
                f"rel. error {v['max_rel_err']:.2e}"
            )
            if v["checked"] and not v.get("ok", False) and not force:
                raise ValueError(
                    f"[{cname}] the model state rebuilt from HEAD does not reproduce the "
                    f"stored true fluxes "
                    f"(max rel. error {v['max_rel_err']:.2e}); class config or code "
                    f"changed? (--force)"
                )
        todo = [s for s in stems if not _chunk_done(mdir, s, labels, run_id)]
        _CTX = {
            "spec": spec,
            "cfg": cfg,
            "cosmo": cosmo,
            "class": cname,
            "new_surveys": new_surveys,
            "old_by_label": {s.name: s for s in old_surveys},
            "ref": ref,
            "run_id": run_id,
            "run_date": run["date"],
            "hosts": host_library_for_noise(cfg, cosmo),
        }
        results = []
        if jobs <= 1 or len(todo) <= 1:
            results = [augment_chunk(_CTX, mdir, s) for s in todo]
        else:
            import multiprocessing as mp
            from concurrent.futures import ProcessPoolExecutor

            with ProcessPoolExecutor(
                max_workers=min(jobs, len(todo)), mp_context=mp.get_context("fork")
            ) as ex:
                results = list(ex.map(_worker, [(str(mdir), s) for s in todo]))
        tmp = mdir / ".addsurvey_tmp"
        if tmp.exists():
            shutil.rmtree(tmp)
        # DUMP from all chunks; README entry
        heads = [read_chunk(mdir, s)["head"] for s in stems]
        hdf = pd.concat(heads, ignore_index=True)
        write_dump(hdf, mdir, prefix)
        n_obs = int(sum(hdf.get(f"NOBS_{lab}", pd.Series(dtype=int)).sum() for lab in labels))
        # objects with data from at least one of the new surveys (each object counted once)
        nob_cols = [f"NOBS_{lab}" for lab in labels if f"NOBS_{lab}" in hdf]
        n_with = int((hdf[nob_cols] > 0).any(axis=1).sum()) if nob_cols else 0
        annotate_readme(
            mdir,
            prefix,
            {
                "label": ",".join(labels),
                "surveys": list(survey_names),
                "date": run["date"],
                "run_id": run_id,
                "git": git_now,
                "n_objects": n_with,
                "n_obs": n_obs,
            },
            data_changed=bool(todo),
        )
        summary[cname] = {
            "chunks": len(stems),
            "chunks_done_now": len(results),
            "objects": len(hdf),
            "objects_with_obs": n_with,
            "n_obs": n_obs,
        }
        log(
            f"  [{cname}] {len(results)}/{len(stems)} chunks updated: {n_with}/{len(hdf)} "
            f"objects with "
            f"{','.join(labels)} data, {n_obs} observations"
        )
        _history(
            ddir,
            f"RUN {run_id:03d} MODEL {_now()} {prefix} surveys={','.join(labels)} "
            f"objects_with_obs={n_with} "
            f"nobs={n_obs}",
        )

    # ---- dataset bookkeeping
    meta = _load_meta(ddir)
    if meta is None:
        raise FileNotFoundError(f"{ddir}: A_DATASET.json disappeared during add-survey")
    run = next(r for r in meta["runs"] if r["run_id"] == run_id)
    # a run with --class covers only some classes: the surveys count as added (and the run as
    # done) once every class of the dataset has them; until then the run is "partial" and the
    # next add-survey call with the same surveys continues it
    missing = _record_classes(run, classes, present, summary)
    done = run["classes_done"]
    if missing:
        run.update(status="partial", last_call=_now())
        _save_meta(ddir, meta)
        _history(
            ddir,
            f"RUN {run_id:03d} PART  {_now()} add_survey {','.join(labels)} "
            f"classes={len(done)}/{len(present)}",
        )
        log(
            f"  {len(done)} of {len(present)} classes have {','.join(labels)}; run add-survey "
            "again with the same surveys for the rest"
        )
        return {"run_id": run_id, "labels": labels, "classes": summary, "missing": missing}
    run.update(status="done", finished=_now(), classes=done)
    for name, s in zip(survey_names, new_surveys, strict=True):
        if name not in meta["fingerprint"]["surveys"]:
            meta["fingerprint"]["surveys"].append(name)
        if overrides.get(name):
            meta["fingerprint"].setdefault("survey_overrides", {})
            meta["fingerprint"]["survey_overrides"] = {
                **(meta["fingerprint"]["survey_overrides"] or {}),
                name: overrides[name],
            }
        meta.setdefault("added_surveys", [])
        meta["added_surveys"] = [a for a in meta["added_surveys"] if a["label"] != s.name]
        meta["added_surveys"].append(
            {
                "label": s.name,
                "survey": name,
                "run_id": run_id,
                "date": run["date"],
                "git": run["git"],
                "overrides": overrides.get(name) or {},
            }
        )
    _save_meta(ddir, meta)
    msum = ddir / "A_MODEL_SUMMARY.TXT"
    if msum.exists():
        lines = msum.read_text().splitlines()
        lines = [ln for ln in lines if not ln.startswith("# added surveys:")]
        lines.insert(
            2,
            "# added surveys: "
            + ", ".join(
                f"{a['label']} (run {a['run_id']}, {a['date']})" for a in meta["added_surveys"]
            ),
        )
        msum.write_text("\n".join(lines) + "\n")
    (ddir / "A_FORMAT.TXT").write_text(FORMAT_TEXT)
    _history(
        ddir,
        f"RUN {run_id:03d} END   {_now()} add_survey {','.join(labels)} classes={len(classes)}",
    )
    recipe.record_done(
        ddir,
        "add_survey",
        {
            "config": cfg,
            "surveys": survey_names,
            "labels": labels,
            "classes": classes,
            "verify": verify,
            "force": force,
            "overwrite_survey": overwrite_survey,
            "run_id": run_id,
        },
        made={c: v["objects"] for c, v in summary.items()},
        log=log,
    )
    return {"run_id": run_id, "labels": labels, "classes": summary, "missing": []}
