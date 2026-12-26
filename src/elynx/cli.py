r"""Command-line interface: ``elynx --help``.

Examples
--------
::

    elynx generate --output-dir output/MY_SNIA --class SNIa-SALT3 --n 400 --surveys rubin \
        --zmin 0.1 --zmax 0.5
    elynx generate -c configs/runs/test_100.yaml --output-dir output/ELYNX_TEST_100 --overwrite
    elynx generate --output-dir output/KN --class KN_K17 --n 100 \
        --pre-detection-days 30 --post-detection-days 60
    # rate-based class sizes:
    elynx generate -c configs/runs/train_02.yaml --output-dir $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_02
    # add a class:
    elynx generate --output-dir $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_02 --append \
        --class SNIa-Lensed --n 500
    elynx paths          # the folders in use, and how to change them
    elynx yields -c configs/runs/train_02.yaml
    elynx list-classes
    elynx survey-cards   # survey facts for elynx_data (filter curves, depth, PSF, ...)
    elynx inspect output/ELYNX_TEST
    elynx plot output/ELYNX_TEST/ELYNX_TEST_SNIa-SALT3 --snid 1
"""

from __future__ import annotations

import logging
import sys
import warnings
from pathlib import Path
from typing import Any

import typer

import elynx  # noqa: F401  (sets cache environment variables first)


class _App(typer.Typer):
    """The ``elynx`` command; long commands are recorded in the run registry (``elynx runs``)."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        from elynx import runs

        with runs.track(sys.argv[1:]):
            return super().__call__(*args, **kwargs)


app = _App(
    add_completion=False,
    help="ELAsTiCC-like multi-survey light-curve simulations (LightCurveLynx).",
)


def _show_version(value: bool) -> None:
    if value:
        typer.echo(f"elynx {elynx.__version__}")
        raise typer.Exit()


@app.callback()
def main(
    version: bool = typer.Option(
        False,
        "--version",
        callback=_show_version,
        is_eager=True,
        help="Show the version and exit.",
    ),
) -> None:
    """ELAsTiCC-like multi-survey light-curve simulations (LightCurveLynx)."""


@app.command()
def generate(
    output_dir: Path = typer.Option(
        ...,
        "--output-dir",
        "-o",
        help="Dataset directory (required). Must not exist "
        "unless --overwrite, --append or --resume is given.",
    ),
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run YAML (overrides configs/default.yaml)."
    ),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Class name(s); repeatable. Default: from config."
    ),
    n: int | None = typer.Option(
        None, "--n", help="Same number of objects for every class (sets class_sizes.mode=fixed)."
    ),
    n_class: list[str] | None = typer.Option(
        None,
        "--n-class",
        help="Per-class size NAME=N; repeatable (other classes follow class_sizes.mode).",
    ),
    n_total: int | None = typer.Option(
        None, "--n-total", help="Total objects for rate-based class sizes (mode=rate)."
    ),
    zdist: str | None = typer.Option(
        None, "--zdist", help="Redshift distribution: rate | uniform | rate_weighted_uniform."
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Allow an existing output directory (warning); model "
        "folders written by this run are replaced.",
    ),
    append: bool = typer.Option(
        False, "--append", help="Add classes to an existing dataset (marked as appended)."
    ),
    force_append: bool = typer.Option(
        False, "--force-append", help="Append even if surveys/trigger/cosmology differ."
    ),
    surveys: str | None = typer.Option(
        None, help="Comma list, first = reference time axis, e.g. 'rubin,ztf'."
    ),
    zmin: float | None = typer.Option(None, help="Minimum redshift."),
    zmax: float | None = typer.Option(
        None, help="Maximum redshift (before the detectability cut)."
    ),
    no_zmax_cut: bool = typer.Option(
        False, "--no-zmax-cut", help="Disable the a-priori detectability z_max cut."
    ),
    pre_detection_days: float | None = typer.Option(
        None, help="Keep obs from first detection minus this many days."
    ),
    post_detection_days: float | None = typer.Option(
        None, help="Keep obs until last detection plus this many days."
    ),
    trigger_surveys: str | None = typer.Option(
        None, help="'any' or comma list of survey labels (e.g. LSST)."
    ),
    min_detections: int | None = typer.Option(None, help="Detections needed for the trigger."),
    no_truegrid: bool = typer.Option(
        False, "--no-truegrid", help="Skip the half-day true-flux grid."
    ),
    grid_step: float | None = typer.Option(
        None, help="True-flux grid step in days (default 0.5)."
    ),
    genversion: str | None = typer.Option(
        None, help="Model-folder prefix (default: output directory name)."
    ),
    fmt: str | None = typer.Option(None, "--format", help="fits | parquet | both"),
    jobs: int | None = typer.Option(None, help="Worker processes (max 16)."),
    batch_size: int | None = typer.Option(None, help="Objects per worker batch."),
    niceness: int | None = typer.Option(
        None, help="Process niceness 0-19 (default: the `niceness` setting, 10)."
    ),
    seed: int | None = typer.Option(None, help="Random seed."),
    time_shift: str | None = typer.Option(None, help="random | fixed"),
    ps1_mode: str | None = typer.Option(None, help="PS1 cadence: 3pi | mds"),
    resume: bool = typer.Option(
        False,
        "--resume",
        help="Continue an interrupted run: skip complete classes (same seeds/SNIDs).",
    ),
    set_: list[str] | None = typer.Option(
        None, "--set", help="Generic override KEY=VALUE (YAML value), repeatable."
    ),
    verbose: bool = typer.Option(False, "-v", help="Verbose logging."),
) -> None:
    """Generate light curves."""
    import yaml

    from elynx.config import apply_niceness, load_config
    from elynx.pipeline import generate as run

    logging.basicConfig(
        level=logging.INFO if verbose else logging.WARNING,
        format="%(asctime)s %(name)s %(message)s",
    )
    if not verbose:
        warnings.filterwarnings("ignore")
    if sum([append, resume]) > 1:
        raise typer.BadParameter("--append and --resume are mutually exclusive")
    mode = "append" if append else "resume" if resume else ("overwrite" if overwrite else "create")
    per_class = {}
    for item in n_class or []:
        k, _, v = item.partition("=")
        per_class[k.strip()] = int(v)
    ov = {
        "output_dir": str(output_dir),
        "run_mode": mode,
        "overwrite": overwrite or None,
        "force_append": force_append or None,
        "classes": list(classes) if classes else None,
        "n_per_class": n,
        "class_sizes.mode": "fixed"
        if n is not None
        else ("rate" if n_total is not None else None),
        "class_sizes.n_total": n_total,
        "redshift.distribution": zdist,
        "surveys": surveys.split(",") if surveys else None,
        "redshift.min": zmin,
        "redshift.max": zmax,
        "redshift.zmax_cut": False if no_zmax_cut else None,
        "window.pre_detection_days": pre_detection_days,
        "window.post_detection_days": post_detection_days,
        "trigger.surveys": (
            trigger_surveys if trigger_surveys == "any" else trigger_surveys.split(",")
        )
        if trigger_surveys
        else None,
        "trigger.min_detections": min_detections,
        "truth.grid": False if no_truegrid else None,
        "truth.grid_step_days": grid_step,
        "genversion": genversion,
        "format": fmt,
        "jobs": jobs,
        "batch_size": batch_size,
        "niceness": niceness,
        "seed": seed,
        "time_shift": time_shift,
        "survey_overrides.ps1.mode": ps1_mode,
    }
    for item in set_ or []:
        k, _, v = item.partition("=")
        ov[k] = yaml.safe_load(v)
    cfg = load_config(config, ov)
    if per_class:
        cfg.setdefault("class_sizes", {}).setdefault("per_class", {}).update(per_class)
    try:
        apply_niceness(cfg.get("niceness"))
        run(cfg, log=typer.echo)
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        typer.echo(f"ERROR: {e}", err=True)
        raise typer.Exit(2) from e


@app.command("list-classes")
def list_classes() -> None:
    """List available classes (configs/classes)."""
    from elynx.config import available_classes, load_class_config

    for c in available_classes():
        cc = load_class_config(c)
        typer.echo(
            f"{c:<24} GENTYPE {cc.get('gentype', '-'):>4}  classId {cc.get('classid', '-'):>5}  "
            f"{cc.get('category', 'transient'):<10} model: {cc['model']['kind']}"
        )


@app.command("list-surveys")
def list_surveys() -> None:
    """List available surveys (configs/surveys)."""
    from elynx.config import available_surveys, load_survey_config

    for s in available_surveys():
        typer.echo(f"{s:<8} label {load_survey_config(s).get('label')}")


@app.command()
def inspect(
    path: Path = typer.Argument(..., help="GENVERSION directory or a model directory."),
) -> None:
    """Summarise a generated dataset (objects, observations, detections per survey)."""
    import pandas as pd

    heads = sorted(path.rglob("parquet/*_HEAD.parquet"))
    if not heads:
        typer.echo("No parquet HEAD files found.")
        raise typer.Exit(1)
    df = pd.concat(
        [pd.read_parquet(h).assign(_dir=h.parent.parent.name) for h in heads], ignore_index=True
    )
    surveys = [c[5:] for c in df.columns if c.startswith("NOBS_")]
    typer.echo(
        f"{'model':<34}{'N':>7}{'<z>':>7}{'zmax':>7}"
        + "".join(f"{'trig_' + s:>12}" for s in surveys)
    )
    for d, g in df.groupby("_dir"):
        trig = "".join(f"{g['TRIGGER_' + s].mean():>12.2f}" for s in surveys)
        typer.echo(
            f"{d:<34}{len(g):>7}{g['SIM_REDSHIFT_CMB'].mean():>7.2f}{g['SIM_REDSHIFT_CMB'].max():>7.2f}{trig}"
        )
    summ = path / "A_MODEL_SUMMARY.TXT"
    if summ.exists():
        typer.echo("\n" + summ.read_text())


@app.command()
def plot(
    model_dir: Path = typer.Argument(..., help="Model directory, e.g. output/V/V_SNIa-SALT3"),
    snid: str | None = typer.Option(None, help="Object id (default: first)."),
    out: Path | None = typer.Option(
        None, help="Output PNG (default: <model_dir>/plots/<SNID>.png)."
    ),
) -> None:
    """Plot one object's light curves (data, true flux and the half-day true-flux grid)."""
    from elynx.plotting import plot_object

    path = plot_object(model_dir, snid, out)
    typer.echo(f"wrote {path}")


@app.command()
def zmax(
    classes: list[str] | None = typer.Option(None, "--class"),
    config: Path | None = typer.Option(None, "--config", "-c"),
) -> None:
    """Compute (and cache) the a-priori detectability z_max for classes."""
    from astropy.cosmology import FlatLambdaCDM

    from elynx.config import load_class_config, load_config
    from elynx.models.factory import build_model
    from elynx.models.sed_extension import apply_sed_extension
    from elynx.pipeline import build_surveys, resolve_classes, trigger_surveys, zmax_cache_key
    from elynx.zmax import estimate_zmax

    warnings.filterwarnings("ignore")
    cfg = load_config(config, {"classes": list(classes) if classes else None})
    cosmo = FlatLambdaCDM(H0=cfg["cosmology"]["H0"], Om0=cfg["cosmology"]["Om0"])
    surveys = build_surveys(cfg)
    key = zmax_cache_key(cfg)
    surveys = trigger_surveys(cfg, surveys)
    for c in resolve_classes(cfg.get("classes")):
        spec = build_model(load_class_config(c))
        apply_sed_extension(spec, cfg)
        z_max = estimate_zmax(spec, surveys, cfg, cosmo, cache_key=f"{c}|{key}")
        typer.echo(f"{c:<24} z_max = {z_max:.3f}")


@app.command()
def yields(
    config: Path | None = typer.Option(None, "--config", "-c"),
    classes: list[str] | None = typer.Option(None, "--class"),
    n_total: int | None = typer.Option(None, "--n-total"),
    jobs: int | None = typer.Option(None, help="Worker processes (max 16)."),
    niceness: int | None = typer.Option(
        None, help="Process niceness 0-19 (default: the `niceness` setting, 10)."
    ),
) -> None:
    """Expected observed yields per class (pilot runs, cached) and the rate-based class sizes."""
    from astropy.cosmology import FlatLambdaCDM

    from elynx.config import apply_niceness, load_config
    from elynx.hosts import HostLibrary, MWDust
    from elynx.pipeline import (
        MAX_JOBS,
        build_surveys,
        class_sizes,
        estimate_yields,
        resolve_classes,
        trigger_surveys,
    )

    warnings.filterwarnings("ignore")
    cfg = load_config(
        config,
        {
            "classes": list(classes) if classes else None,
            "class_sizes.n_total": n_total,
            "jobs": jobs,
        },
    )
    apply_niceness(niceness if niceness is not None else cfg.get("niceness"))
    cosmo = FlatLambdaCDM(H0=cfg["cosmology"]["H0"], Om0=cfg["cosmology"]["Om0"])
    surveys = build_surveys(cfg)
    trig = trigger_surveys(cfg, surveys)
    hosts = HostLibrary(cfg["hosts"], cosmo) if cfg.get("hosts", {}).get("enabled", True) else None
    cl = resolve_classes(cfg.get("classes"))
    y = estimate_yields(
        cfg,
        cl,
        surveys,
        trig,
        cosmo,
        hosts,
        MWDust(cfg.get("mw_dust", {})),
        min(int(cfg.get("jobs", 8)), MAX_JOBS),
        log=typer.echo,
    )
    cs = cfg.get("class_sizes", {})
    sizes = class_sizes(
        {
            **cfg,
            "class_sizes": {
                **cs,
                "mode": cs.get("mode", "rate") if cs.get("mode") != "fixed" else "rate",
            },
        },
        cl,
        lambda need: {c: y[c] for c in need},
    )
    typer.echo(f"{'class':<22}{'zmax':>6}{'N/yr sky':>12}{'eff':>7}{'Nobs/yr':>11}{'size':>8}")
    for c in cl:
        r = y[c]
        typer.echo(
            f"{c:<22}{r.get('zmax', float('nan')):>6.2f}"
            f"{r.get('n_per_yr_sky', 0):>12.3g}{r['eff']:>7.3f}"
            f"{r['n_obs_per_yr']:>11.3g}{sizes[c]:>8}"
        )
    typer.echo(
        "N/yr sky: intrinsic events per observer year in the simulated sky band (z < zmax); "
        "Nobs/yr: times the trigger efficiency."
    )


@app.command("add-survey")
def add_survey(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Existing dataset directory."),
    surveys: list[str] = typer.Option(
        ..., "--survey", "-s", help="Survey config name(s) to add (e.g. decam); repeatable."
    ),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Run YAML used to make the dataset (default: the "
        "config stored in A_DATASET.json, if any).",
    ),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Only these classes (default: all)."
    ),
    jobs: int | None = typer.Option(None, help="Worker processes (max 16)."),
    verify: int = typer.Option(
        3, help="Objects per class whose stored true fluxes are recomputed first (0 = skip)."
    ),
    force: bool = typer.Option(
        False, "--force", help="Proceed despite config / class-hash / verification mismatches."
    ),
    overwrite_survey: bool = typer.Option(
        False, "--overwrite-survey", help="Redo a survey added earlier by add-survey."
    ),
    niceness: int | None = typer.Option(
        None, help="Process niceness 0-19 (default: the `niceness` setting, 10)."
    ),
) -> None:
    """Add surveys to an existing dataset: new observations of the same objects, same selection."""
    import json

    from elynx.augment import add_surveys
    from elynx.config import apply_niceness, load_config

    warnings.filterwarnings("ignore")
    meta_file = dataset / "A_DATASET.json"
    if config is None and meta_file.exists() and "config" in json.loads(meta_file.read_text()):
        cfg = json.loads(meta_file.read_text())["config"]
        typer.echo("  using the configuration stored in A_DATASET.json")
    elif config is None:
        typer.echo(
            "error: this dataset stores no configuration; pass the run config with -c", err=True
        )
        raise typer.Exit(2)
    else:
        cfg = load_config(config, {})
    try:
        apply_niceness(niceness if niceness is not None else cfg.get("niceness"))
        out = add_surveys(
            cfg,
            dataset,
            list(surveys),
            classes=list(classes) if classes else None,
            jobs=jobs if jobs is not None else cfg.get("jobs", 8),
            verify=verify,
            force=force,
            overwrite_survey=overwrite_survey,
            log=typer.echo,
        )
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    tot = sum(c["n_obs"] for c in out["classes"].values())
    nobj = sum(c["objects_with_obs"] for c in out["classes"].values())
    typer.echo(
        f"added {','.join(out['labels'])} (run {out['run_id']}): {nobj} objects with "
        f"data, {tot} observations"
    )


@app.command()
def paths() -> None:
    """Show the folders elynx uses, and the environment variable that changes each one."""
    import os

    from elynx import CACHE_DIR, CACHE_VARIABLES, PATH_SETTINGS

    for var, folder in PATH_SETTINGS.items():
        how = "set" if var in os.environ else "default"
        typer.echo(
            f"{var:<17} {folder}  ({how}{', missing' if not Path(folder).exists() else ''})"
        )
    typer.echo("Change one with, for example:  export ELYNX_OUTPUT_DIR=/path/to/big/disk")
    typer.echo(f"Library caches (inside {CACHE_DIR} unless set otherwise):")
    outside = []
    for var in CACHE_VARIABLES:
        value = Path(os.environ[var])
        inside = value.resolve().is_relative_to(Path(CACHE_DIR).resolve())
        if not inside:
            outside.append(var)
        typer.echo(f"  {var:<23} {value}{'' if inside else '  (outside the data folder)'}")
    if outside:
        typer.echo(
            "Warning: these point outside ELYNX_DATA_DIR/cache, for example after moving the data "
            f"folder: {', '.join(outside)}. Unset them (elynx then puts them in the data folder) "
            "or set them to the new place."
        )


@app.command("add-host-images")
def add_host_images_cmd(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Existing dataset directory."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Only these classes (default: all)."
    ),
    jobs: int = typer.Option(1, help="Worker processes for drawing the pictures (max 16)."),
    seed: int = typer.Option(1, help="Seed for the rotation tie-breaks and plain-disk shapes."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing HOSTIMG."),
    bulge_only: bool = typer.Option(
        False,
        "--bulge-only",
        help="Only add the colour-gradient files (bulge maps and spectra) to an existing HOSTIMG.",
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Add host-galaxy pictures (HST and smooth models) to a dataset; no stored value changes.

    Also adds colour gradients (bulge maps; bulge spectra when the dataset has host spectra).
    """
    from elynx import recipe
    from elynx.config import apply_niceness
    from elynx.host_images import BULGE_VERSION, add_bulge_maps, add_host_images

    warnings.filterwarnings("ignore")
    if bulge_only:
        try:
            apply_niceness(niceness)
            b = add_bulge_maps(
                dataset, jobs=min(max(jobs, 1), 16), overwrite=overwrite, log=typer.echo
            )
        except (FileNotFoundError, FileExistsError, ValueError) as e:
            typer.echo(f"error: {e}", err=True)
            raise typer.Exit(2) from e
        recipe.record_done(
            dataset,
            "host_bulges",
            {"overwrite": overwrite, "version": BULGE_VERSION},
            log=typer.echo,
        )
        typer.echo(
            f"added bulge maps: {b['n_hosts_with_bulge']} of {b['n_hosts']} hosts, "
            f"bulge spectra for {b['n_objects_with_bulge_sed']} objects"
        )
        return
    try:
        apply_niceness(niceness)
        out = add_host_images(
            dataset,
            classes=list(classes) if classes else None,
            jobs=min(max(jobs, 1), 16),
            seed=seed,
            overwrite=overwrite,
            log=typer.echo,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(
        f"added HOSTIMG: {out['n_hosts']} host galaxies ({out['n_exact']} in the HST sample), "
        f"{out['n_objects_with_host']} objects with a host"
    )


@app.command("add-host-seds")
def add_host_seds_cmd(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Existing dataset directory."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Only these classes (default: all)."
    ),
    fit: Path | None = typer.Option(
        None,
        "--fit",
        help="Fitted weights (default: $ELYNX_DATA_DIR/hosts/cosmos2020_seds.parquet).",
    ),
    model: str = typer.Option(
        "eazy",
        "--model",
        help="eazy, or lephare: COSMOS2020's LePhare BC03 best fits where a host has one.",
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Add each object's host-galaxy spectrum (13 template weights and a spectrum file)."""
    from elynx.config import apply_niceness
    from elynx.hostsed import add_host_seds

    warnings.filterwarnings("ignore")
    try:
        apply_niceness(niceness)
        out = add_host_seds(
            dataset,
            classes=list(classes) if classes else None,
            fit_path=fit,
            log=typer.echo,
            model=model,
        )
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(
        f"added host spectra: {out['n_with_host']} of {out['n_objects']} objects have a host "
        f"({out['seconds']:.0f} s)"
    )


@app.command("add-specz")
def add_specz_cmd(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Existing dataset directory."),
    model: str = typer.Option("elasticc", help="Spec-z model; only elasticc for now."),
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file whose hosts.specz section to use."
    ),
    ddf_by: str | None = typer.Option(None, help="position (default) or visits."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Only these classes (default: all)."
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Redraw spectroscopic redshifts of an existing dataset as ELAsTiCC did (issue #135)."""
    from elynx.config import apply_niceness, load_config
    from elynx.specz import add_specz

    warnings.filterwarnings("ignore")
    if model != "elasticc":
        typer.echo(f"Error: --model {model}: only elasticc can be added to a dataset", err=True)
        raise typer.Exit(1)
    try:
        apply_niceness(niceness)
        sz = dict(((load_config(config).get("hosts") or {}).get("specz") or {}) if config else {})
        if ddf_by:
            sz["ddf_by"] = ddf_by
        out = add_specz(
            dataset, settings=sz, classes=list(classes) if classes else None, log=typer.echo
        )
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"Error: {e}", err=True)
        raise typer.Exit(1) from e
    typer.echo(
        f"{out['n']} objects: {out['confirmed']} classified from a spectrum, "
        f"{out['host_specz']} host spec-z, {out['ddf']} in LSST deep fields ({out['seconds']} s)"
    )


@app.command("add-spectra")
def add_spectra_cmd(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Existing dataset directory."),
    config: Path | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Run file whose spectra: section to use (default: the default settings).",
    ),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Only these classes (default: all)."
    ),
    visits: str | None = typer.Option(None, help="random (default) or all."),
    jobs: int = typer.Option(1, help="Worker processes, one chunk each (max 16)."),
    seed: int = typer.Option(0, help="Seed of the spectra's random numbers."),
    set_redshift: bool = typer.Option(
        False,
        "--set-redshift",
        help="Let a classifiable spectrum replace the redshift when the host has no spec-z.",
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Add 4MOST live spectra (TiDES selection) to an existing dataset (issue #37)."""
    from elynx.config import apply_niceness, load_config
    from elynx.spectra import add_spectra

    warnings.filterwarnings("ignore")
    try:
        apply_niceness(niceness)
        sp = dict((load_config(config).get("spectra") or {}) if config else {})
        if visits:
            sp["visits"] = visits
        out = add_spectra(
            dataset,
            cfg=sp,
            classes=list(classes) if classes else None,
            jobs=max(1, min(jobs, 16)),
            seed=seed,
            set_redshift=set_redshift,
            log=typer.echo,
        )
    except (FileNotFoundError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(
        f"added spectra: {out['spectra']} spectra ({out['classifiable']} classifiable) of "
        f"{out['n']} objects; {out['queued']} queued ({out['seconds']:.0f} s)"
    )


@app.command("add-real-host-images")
def add_real_host_images_cmd(
    dataset: Path = typer.Option(..., "--dataset", "-d", help="Dataset with HOSTIMG/."),
    source: str = typer.Option(
        ..., "--source", "-s", help="legacysurveys, panstarrs1, sdss, ztf or jwst."
    ),
    images: Path | None = typer.Option(
        None,
        "--images",
        help="Folder with the downloaded tiles (default: $ELYNX_HOST_IMAGE_SOURCES).",
    ),
    jobs: int = typer.Option(1, help="Worker processes, one tile each (max 16)."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace this source's stamps."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Cut real survey stamps of every host galaxy (needs add-host-images first)."""
    from elynx.config import apply_niceness
    from elynx.real_host_images import add_real_host_images

    warnings.filterwarnings("ignore")
    try:
        apply_niceness(niceness)
        out = add_real_host_images(
            dataset,
            source,
            images=images,
            jobs=min(max(jobs, 1), 16),
            overwrite=overwrite,
            log=typer.echo,
        )
    except (FileNotFoundError, FileExistsError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(f"added HOSTIMG/real_{source}: hosts with an image {out['hosts_with_image']}")


@app.command("survey-cards")
def survey_cards(
    surveys: list[str] | None = typer.Option(
        None, "--survey", "-s", help="Survey config names (default: all built-in surveys)."
    ),
    out: Path | None = typer.Option(
        None,
        "--out",
        "-o",
        help="Folder for the cards (default: the elynx_data package's cards folder).",
    ),
) -> None:
    """Write survey cards: filter curves, depth, PSF width, pixel size and other public facts."""
    from elynx.cards import write_cards

    warnings.filterwarnings("ignore")
    files = write_cards(list(surveys) if surveys else None, out, log=typer.echo)
    typer.echo(f"wrote {len(files)} files")


@app.command("make-surveys")
def make_surveys_cmd(
    recipe: str = typer.Option(
        "default", "--recipe", "-r", help="Recipe name in configs/madeup, or a YAML path."
    ),
    n: int = typer.Option(..., "--n", help="Number of made-up surveys."),
    seed: int = typer.Option(..., "--seed", help="Seed of the set (same seed, same surveys)."),
    out: Path | None = typer.Option(
        None, "--out", "-o", help="Folder (default: configs/surveys/madeup/<set>)."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace existing survey files."),
    cards: bool = typer.Option(True, "--cards/--no-cards", help="Also write their survey cards."),
    n_objects: int = typer.Option(
        200000, "--n-objects", help="Objects in the dataset, for the size estimate."
    ),
    window_days: float = typer.Option(
        600.0, "--window-days", help="Observation window [days], for the size estimate."
    ),
) -> None:
    """Draw random made-up surveys from a recipe and write one YAML file per survey.

    Also writes their survey cards and prints the expected size they add to a dataset.
    """
    from elynx import CONFIG_DIR
    from elynx.cards import build_card, write_card
    from elynx.madeup import BYTES_PER_ROW, expected_rows, make_surveys
    from elynx.surveys import build_survey

    warnings.filterwarnings("ignore")
    files = make_surveys(recipe, n, seed, out, overwrite=overwrite, log=typer.echo)
    root = (CONFIG_DIR / "surveys").resolve()
    rows = 0.0
    for f in files:
        f = f.resolve()
        # a name in configs/surveys (e.g. madeup/A/MUA001), or the file's path
        name = str(f.relative_to(root).with_suffix("")) if f.is_relative_to(root) else str(f)
        rows += expected_rows(build_survey(name), window_days)
        if cards:
            card, curves = build_card(name)
            write_card(card, curves, f.parent / "cards")
    if cards:
        typer.echo(f"  cards in {files[0].parent / 'cards'}")
    gb = rows * n_objects * BYTES_PER_ROW / 1e9
    typer.echo(
        f"  size: about {rows:.0f} rows per object from these surveys; {gb:.1f} GB for "
        f"{n_objects} objects (FITS + Parquet, no TRUEGRID; rough: a pilot run measures it)"
    )


@app.command()
def checksums(
    dataset: Path = typer.Argument(
        ..., help="Dataset folder (e.g. $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev)."
    ),
    verify: bool = typer.Option(
        False, "--verify", help="Check the folder against its A_FILES.json instead of writing it."
    ),
    jobs: int = typer.Option(2, "--jobs", "-j", help="Files checked at the same time."),
) -> None:
    """Write SHA256SUMS and A_FILES.json for a dataset, or check a copy against them."""
    from elynx.sharing import verify_checksums, write_checksums

    if verify:
        problems = verify_checksums(dataset, jobs=jobs, log=typer.echo)
        if problems:
            typer.echo(f"{len(problems)} problems found")
            raise typer.Exit(1)
        typer.echo("all files match")
    else:
        write_checksums(dataset, jobs=jobs, log=typer.echo)


@app.command()
def subset(
    dataset: Path = typer.Argument(
        ..., help="Source dataset folder (e.g. $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_02)."
    ),
    out: Path = typer.Argument(
        ..., help="New dataset folder (must not exist), e.g. .../ELYNX_TRAIN_02_dev."
    ),
    per_class: int = typer.Option(1000, "--per-class", "-n", help="Most objects kept per class."),
    seed: int = typer.Option(0, "--seed", help="Seed of the random choice of objects."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Class to keep (repeat; default: all)."
    ),
    genversion: str | None = typer.Option(
        None, "--genversion", help="Name of the new dataset (default: the folder name)."
    ),
    host_images: bool = typer.Option(
        True, "--host-images/--no-host-images", help="Also copy the kept objects' host images."
    ),
    ids: Path | None = typer.Option(
        None,
        "--ids",
        help="Keep exactly the objects listed in this file (one SNID per line; "
        "e.g. a selection saved from the dashboard). --per-class and --seed are then unused.",
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Make a smaller dataset of the same objects: up to N per class (or a list), Parquet."""
    from elynx.config import apply_niceness
    from elynx.subset import subset_dataset

    try:
        apply_niceness(niceness)
        subset_dataset(
            dataset,
            out,
            per_class=per_class,
            seed=seed,
            classes=list(classes) if classes else None,
            genversion=genversion,
            host_images=host_images,
            ids=ids.read_text().split() if ids else None,
            log=typer.echo,
        )
    except (FileNotFoundError, FileExistsError, ValueError, RuntimeError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e


@app.command("export-hats")
def export_hats_cmd(
    dataset: Path = typer.Argument(
        ..., help="Dataset folder (e.g. $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev)."
    ),
    out: Path = typer.Argument(..., help="Output folder for the objects and sources catalogs."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Class to include (repeat; default: all)."
    ),
    surveys: list[str] | None = typer.Option(
        None, "--survey", "-s", help="Survey whose observations to include (repeat; default: all)."
    ),
    jobs: int = typer.Option(2, "--jobs", "-j", help="Worker processes."),
    memory_per_job: str = typer.Option("3GB", "--memory-per-job", help="Memory limit per worker."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace existing catalogs."),
    pictures: bool = typer.Option(
        True, "--pictures/--no-pictures", help="Write sky-coverage pictures and summary pages."
    ),
) -> None:
    """Export a dataset as HATS catalogs (objects and sources) for LSDB.

    Needs the optional packages lsdb and hats-import.
    """
    from elynx.hats_export import export_hats

    export_hats(
        dataset,
        out,
        classes=list(classes) if classes else None,
        surveys=list(surveys) if surveys else None,
        jobs=jobs,
        memory_per_job=memory_per_job,
        overwrite=overwrite,
        pictures=pictures,
        log=typer.echo,
    )


@app.command("export-dozynki")
def export_dozynki_cmd(
    dataset: Path = typer.Argument(
        ..., help="Dataset folder (e.g. $ELYNX_OUTPUT_DIR/ELYNX_TRAIN_03_dev)."
    ),
    out: Path = typer.Argument(
        ..., help="Folder for dozynki.sqlite (dozynki's DOZYNKI_DATA_DIR)."
    ),
    n: int = typer.Option(5, "--n", "-n", help="Objects per class (LSST-detected ones)."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Class to include (repeat; default: all)."
    ),
    seed: int = typer.Option(0, "--seed", help="Seed for choosing the objects."),
    min_lsst: int = typer.Option(
        1, "--min-lsst-detections", help="Leave out objects with fewer LSST detections."
    ),
    cutouts: bool = typer.Option(
        True, "--cutouts/--no-cutouts", help="Cutouts from the simulated LSST host images."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace an existing file."),
    niceness: int | None = typer.Option(
        None, "--niceness", help="CPU priority, 0 (normal) to 19 (lowest); default 10."
    ),
) -> None:
    """Write simulated objects to a database the dozynki vetting tool can open.

    LSST and ZTF points, the true class as classifier scores, the true host as the host
    candidate and LSST cutouts; dozynki then shows them without asking any broker.
    """
    from elynx.config import apply_niceness
    from elynx.dozynki import export_dozynki

    apply_niceness(niceness)
    try:
        export_dozynki(
            dataset,
            out,
            n_per_class=n,
            classes=list(classes) if classes else None,
            seed=seed,
            min_lsst_detections=min_lsst,
            cutouts=cutouts,
            overwrite=overwrite,
            log=typer.echo,
        )
    except (FileExistsError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e


@app.command("export-selection")
def export_selection_cmd(
    dataset: Path = typer.Argument(..., help="Dataset folder (only read)."),
    out: Path = typer.Option(..., "--out", "-o", help="Export folder (one folder per format)."),
    formats: list[str] = typer.Option(
        ..., "--format", "-f", help="hats, dozynki, alerts or seldon (repeat for several)."
    ),
    ids: Path | None = typer.Option(
        None, "--ids", help="Export only the objects in this file (one SNID per line)."
    ),
    overwrite: bool = typer.Option(
        False, "--overwrite", help="Replace folders in OUT not made by an earlier run of this."
    ),
    resume: bool = typer.Option(
        False, "--resume", help="Continue an earlier run (the same as running it again)."
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Export a dataset, or chosen objects of it, in several formats as one resumable job.

    With --ids, first makes a smaller dataset of those objects (OUT/SUBSET, kept); then each
    format in turn (OUT/HATS, OUT/DOZYNKI, OUT/ALERTS, OUT/SELDON). Running it again, or
    ``elynx runs resume``, skips the formats already made.
    """
    from elynx.config import apply_niceness
    from elynx.export_selection import export_selection

    apply_niceness(niceness)
    try:
        export_selection(dataset, out, [f.lower() for f in formats],
                         ids=ids.read_text().split() if ids else None,
                         overwrite=overwrite, log=typer.echo)  # fmt: skip
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e


@app.command("export-table")
def export_table_cmd(
    view: Path = typer.Argument(..., help="A view.json written by the dashboard's Export table."),
    out: Path = typer.Option(..., "--out", "-o", help="Folder for the table files."),
    formats: list[str] = typer.Option(
        [], "--format", "-f", help="csv, parquet, fits or ecsv (repeat; default: those in VIEW)."
    ),
    dataset: Path | None = typer.Option(
        None, "--dataset", "-d", help="Use this dataset instead of the one in VIEW."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace table files in OUT."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Write the explorer table described by VIEW (chosen columns of the filtered objects).

    The same filters and new columns apply to another dataset with --dataset (for example
    ELYNX_FULL_01). Writes one file per format plus view.json and README.md; never changes the
    dataset.
    """
    import json

    from elynx_interactive.data import Dataset
    from elynx_interactive.tables import write

    from elynx import runs
    from elynx.config import apply_niceness

    apply_niceness(niceness)
    spec = json.loads(view.read_text())
    if dataset is not None:
        spec["dataset"] = str(dataset)
    fmts = [f.lower() for f in formats] or list(spec.get("formats") or [])
    done: list[str] = []

    def progress(step: str, frac: float) -> None:
        if step not in done:
            done.append(step)
            runs.step(step, len(done))
            typer.echo(f"{step} ({frac:.0%})")

    try:
        files = write(Dataset(Path(spec["dataset"])), spec, out, fmts, overwrite=overwrite,
                      progress=progress)  # fmt: skip
    except (FileExistsError, FileNotFoundError, ValueError, KeyError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    for f in files:
        typer.echo(str(f))


@app.command("alerts")
def alerts_cmd(
    dataset: Path = typer.Argument(..., help="Dataset folder (only read)."),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder for alerts and tables."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Class to include (repeat; default: all)."
    ),
    flux_unit: str = typer.Option(
        "fluxcal", "--flux-unit", help="psFlux unit: fluxcal (zero point 27.5) or nJy."
    ),
    history_days: float = typer.Option(
        365.0, "--history-days", help="Days of earlier points in each alert."
    ),
    tables_only: bool = typer.Option(
        False, "--tables-only", help="Write only the DIA tables, no Avro alerts."
    ),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace earlier alert output."),
    niceness: int | None = typer.Option(
        None, "--niceness", help="CPU priority, 0 (normal) to 19 (lowest); default 10."
    ),
) -> None:
    """Write LSST alerts (ELAsTiCC's Avro schema) and DIA tables for testing alert brokers.

    One alert per LSST detection, one Avro file per night, with the earlier detections and
    forced photometry of the last --history-days; plus DiaObject, DiaSource, DiaForcedSource
    and Truth tables (Parquet). Needs fastavro.
    """
    from elynx.config import apply_niceness

    try:
        from elynx_data.alerts import write_alerts
    except ImportError as e:  # pragma: no cover - depends on the environment
        typer.echo(f"error: needs elynx_data and fastavro ({e})", err=True)
        raise typer.Exit(2) from e
    apply_niceness(niceness)
    try:
        m = write_alerts(
            dataset,
            out,
            classes=list(classes) if classes else None,
            flux_unit=flux_unit,
            history_days=history_days,
            alerts=not tables_only,
            overwrite=overwrite,
            progress=typer.echo,
        )
    except (FileExistsError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    c = m["counts"]
    typer.echo(
        f"{c.get('objects', 0)} objects, {c.get('sources', 0)} detections, "
        f"{c.get('alerts', 0)} alerts in {m['nights']} nights -> {out}"
    )


@app.command("visit-stamps")
def visit_stamps_cmd(
    dataset: Path = typer.Argument(..., help="Dataset folder with HOSTIMG (only read)."),
    out: Path = typer.Option(..., "--out", "-o", help="Output folder for the FITS files."),
    survey: str = typer.Option("LSST", "--survey", help="Survey of the visits."),
    snids: list[str] | None = typer.Option(None, "--snid", help="Object ID (repeat)."),
    classes: list[str] | None = typer.Option(
        None, "--class", help="Class to include (repeat; default: all)."
    ),
    max_objects: int | None = typer.Option(
        None, "--max-objects", help="At most this many objects."
    ),
    visits: int | None = typer.Option(
        None, "--visits", help="At most this many visits per object (default: all)."
    ),
    pixels: int = typer.Option(64, "--pixels", help="Image size [pixels]."),
    source: str = typer.Option("hst", "--source", help="Host picture: hst or sersic."),
    gradients: bool = typer.Option(False, "--gradients", help="Colour gradients."),
    seed: int = typer.Option(0, "--seed", help="Seed for the noise and the visits picked."),
    device: str | None = typer.Option(None, "--device", help="PyTorch device, e.g. cuda."),
    overwrite: bool = typer.Option(False, "--overwrite", help="Replace existing files."),
    niceness: int | None = typer.Option(
        None, "--niceness", help="CPU priority, 0 (normal) to 19 (lowest); default 10."
    ),
) -> None:
    """Write per-visit images (science, reference, difference) of chosen objects to FITS.

    One file per object, <SNID>_<SURVEY>.fits: image cubes with one plane per visit and a
    VISITS table. Needs `elynx add-host-images` first.
    """
    from elynx.config import apply_niceness

    try:
        from elynx_data.host_images import write_visit_stamps
    except ImportError as e:  # pragma: no cover - depends on the environment
        typer.echo(f"error: needs elynx_data and torch ({e})", err=True)
        raise typer.Exit(2) from e
    apply_niceness(niceness)
    try:
        r = write_visit_stamps(
            dataset,
            survey,
            out,
            snids=list(snids) if snids else None,
            classes=list(classes) if classes else None,
            max_objects=max_objects,
            visits=visits,
            pixels=pixels,
            source=source,
            gradients=gradients,
            seed=seed,
            device=device,
            overwrite=overwrite,
            progress=typer.echo,
        )
    except (FileExistsError, FileNotFoundError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(2) from e
    typer.echo(f"{r['objects']} objects, {r['visits']} visits -> {r['out']}")


@app.command("package-zenodo")
def package_zenodo_cmd(
    dataset: Path = typer.Argument(..., help="Dataset folder (only read)."),
    out: Path = typer.Argument(..., help="Empty output folder for the record's files."),
    fits: bool = typer.Option(False, "--fits", help="Also pack the FITS copies (about 2x size)."),
    version: str | None = typer.Option(None, "--version", help="Version for .zenodo.json."),
    jobs: int = typer.Option(2, "--jobs", "-j", help="Archives written at the same time."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only report what would be packed."),
) -> None:
    """Build the files for uploading a dataset to Zenodo by hand (nothing is uploaded).

    Writes one archive per class and extra folder, README.md, .zenodo.json (fill in the
    authors), A_FILES.json and SHA256SUMS.
    """
    from elynx.zenodo import package_zenodo

    package_zenodo(
        dataset,
        out,
        include_fits=fits,
        version=version,
        jobs=jobs,
        dry_run=dry_run,
        log=typer.echo,
    )


recipe_app = typer.Typer(
    add_completion=False,
    help="Dataset recipes: the record of every step that made a dataset (A_RECIPE.yaml).",
)
app.add_typer(recipe_app, name="recipe")


@recipe_app.command("show")
def recipe_show(
    dataset: Path = typer.Argument(..., help="Dataset folder."),
) -> None:
    """Print the steps that made a dataset, in plain words."""
    from elynx import recipe

    typer.echo(recipe.show(dataset))


@recipe_app.command("reconstruct")
def recipe_reconstruct(
    dataset: Path = typer.Argument(..., help="Dataset folder."),
    overwrite: bool = typer.Option(False, help="Replace an existing recipe."),
) -> None:
    """Write a best-effort recipe for a dataset made before recipes existed.

    The steps come from A_DATASET.json, each step's configs from git at the commit it records,
    and the data checksums from the data files as they are now. Marked reconstructed: true.
    """
    from elynx import recipe

    try:
        path = recipe.reconstruct(dataset, overwrite=overwrite, log=typer.echo)
    except FileExistsError as err:
        raise typer.BadParameter(str(err)) from err
    typer.echo(f"wrote {path}")


@app.command("rebuild")
def rebuild_cmd(
    dataset: Path = typer.Argument(..., help="Dataset (or folder) holding A_RECIPE.yaml."),
    output_dir: Path = typer.Option(..., "--output-dir", "-o", help="New dataset folder."),
    strict: bool = typer.Option(False, help="Stop if the code differs from the recipe's."),
    allow_data_changes: bool = typer.Option(
        False, help="Go on even if input data files changed or are missing."
    ),
    source: Path | None = typer.Option(
        None, help="Existing copy of a subset's source dataset (its steps are then skipped)."
    ),
    jobs: int | None = typer.Option(None, help="Worker processes (default: as recorded)."),
    dry_run: bool = typer.Option(False, "--dry-run", help="Only check and print the plan."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Make a dataset again from its recipe (A_RECIPE.yaml), step by step.

    Each step uses the configs stored with it. Code differences give warnings (--strict stops);
    changed input data stops the rebuild unless --allow-data-changes.
    """
    from elynx.config import apply_niceness
    from elynx.rebuild import rebuild

    apply_niceness(niceness)
    try:
        rebuild(
            dataset,
            output_dir,
            strict=strict,
            allow_data_changes=allow_data_changes,
            source=source,
            jobs=jobs,
            dry_run=dry_run,
            log=typer.echo,
        )
    except (FileNotFoundError, FileExistsError, RuntimeError) as err:
        typer.echo(f"ERROR: {err}", err=True)
        raise typer.Exit(2) from err


bench_app = typer.Typer(
    add_completion=False,
    help="Benchmarks: do models trained on elynx data work on other data? (needs elynx_data)",
)
app.add_typer(bench_app, name="bench")


@bench_app.command("convert-elasticc")
def bench_convert_elasticc(
    tar: Path = typer.Argument(..., help="ELAsTiCC's training tarball (FULL_ELASTICC_TRAIN.tar)."),
    out: Path = typer.Argument(
        ..., help="Output folder, e.g. $ELYNX_DATA_DIR/elasticc_train_parquet."
    ),
    classes: list[str] | None = typer.Option(
        None, "--class", help="ELAsTiCC class to convert (repeat; default: all)."
    ),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Turn ELAsTiCC's training set into elynx's Parquet layout (resumable; no FITS kept)."""
    import logging

    from elynx_data.benchmarks.elasticc import convert

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    done = convert(tar, out, classes=classes)
    for cls, d in sorted(done.items()):
        typer.echo(f"{cls}: {d['objects']} objects, {d['points']} points, {d['chunks']} chunks")


@bench_app.command("features")
def bench_features(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    force: bool = typer.Option(False, "--force", help="Recompute cached features."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """Compute and cache light-curve features of the training set and of ELAsTiCC."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    for side, path in run_features(cfg, force=force).items():
        typer.echo(f"{side}: {path}")


@bench_app.command("compare")
def bench_compare(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T1: compare elynx and ELAsTiCC distributions per class; report in <out>/<name>/T1."""
    import logging

    from elynx_data.benchmarks.compare import run_compare
    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_compare(cfg, run_features(cfg)))


@bench_app.command("surveys")
def bench_surveys(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T8: train on some surveys, test on a real survey never seen; report in .../T8."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.survey_transfer import run_surveys

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    typer.echo(run_surveys(load_config(config, name=name)))


@bench_app.command("regress")
def bench_regress(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T5: estimate redshift, peak time and peak magnitude; train on elynx, test on ELAsTiCC."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.regress import run_regress
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_regress(cfg, run_features(cfg)))


@bench_app.command("regress-nn")
def bench_regress_nn(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T5 with networks: redshift, peak time and brightness, with widths; report in .../T5nn."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.neural import run_regress_nn
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_regress_nn(cfg, run_features(cfg)))


@bench_app.command("surveys-nn")
def bench_surveys_nn(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T8 with networks: survey transfer within elynx; report in .../T8nn."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.neural import run_surveys_nn

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    typer.echo(run_surveys_nn(load_config(config, name=name)))


@bench_app.command("domain")
def bench_domain(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T2: can a classifier tell elynx from ELAsTiCC objects of one class? Report in .../T2."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.domain import run_domain
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_domain(cfg, run_features(cfg)))


@bench_app.command("classify")
def bench_classify(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T3: classify from features, trained on elynx and tested on ELAsTiCC; report in .../T3."""
    import logging

    from elynx_data.benchmarks.classify import run_classify
    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_classify(cfg, run_features(cfg)))


@bench_app.command("sequence")
def bench_sequence(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T4: classify from the light-curve points with small neural networks; report in .../T4."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.run_features import run_features
    from elynx_data.benchmarks.sequence import run_sequence

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_sequence(cfg, run_features(cfg)))


@bench_app.command("openset")
def bench_openset(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T9: flag ELAsTiCC's non-transients as unknown with elynx-trained models; report in .../T9.

    Needs the models saved by `elynx bench classify` (and `elynx bench sequence` for networks).
    """
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.openset import run_openset
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_openset(cfg, run_features(cfg)))


@bench_app.command("host-images")
def bench_host_images(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T12: whether a host picture helps classify (T12b: simulated against real pictures).

    Inside elynx (ELAsTiCC has no host pictures); needs `elynx add-host-images` (and
    `elynx add-real-host-images` for T12b). Report in .../T12.
    """
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.host_pictures import run_host_pictures
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_host_pictures(cfg, run_features(cfg)))


@bench_app.command("spectra")
def bench_spectra(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T13: how much one 4MOST spectrum helps classify (inside elynx); report in .../T13.

    Needs spectra in the training set (`spectra:` in its run file, or `elynx add-spectra`).
    """
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.run_features import run_features
    from elynx_data.benchmarks.spectra import run_spectra

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_spectra(cfg, run_features(cfg)))


@bench_app.command("interpolate")
def bench_interpolate(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T6: fill in hidden light-curve points (GP, neural process, linear); report in .../T6."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.interpolate import run_interpolate
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_interpolate(cfg, run_features(cfg)))


@bench_app.command("forecast")
def bench_forecast(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T7: forecasting and early classification from cut light curves; report in .../T7."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.forecast import run_forecast
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_forecast(cfg, run_features(cfg)))


@bench_app.command("model-transfer-nn")
def bench_model_transfer_nn(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T10 with T4's networks (family-out folds); report in .../T10nn."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.model_transfer_nn import run_model_transfer_nn
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_model_transfer_nn(cfg, run_features(cfg)))


@bench_app.command("survey-model-transfer")
def bench_survey_model_transfer(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T11: unseen survey and unseen models together (T8 + T10); report in .../T11."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.survey_model_transfer import run_survey_model_transfer

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_survey_model_transfer(cfg))


@bench_app.command("survey-model-transfer-nn")
def bench_survey_model_transfer_nn(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T11 with T8's network (unseen survey and unseen models); report in .../T11nn."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.survey_model_transfer import run_survey_model_transfer_nn

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_survey_model_transfer_nn(cfg))


@bench_app.command("real-ztf")
def bench_real_ztf(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T14: trained on elynx, tested on real ZTF transients (BTS); report in .../T14."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.real_ztf import run_real_ztf

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_real_ztf(cfg))


@bench_app.command("model-transfer")
def bench_model_transfer(
    config: Path | None = typer.Option(
        None, "--config", "-c", help="Run file (default: the one shipped with elynx_data)."
    ),
    name: str | None = typer.Option(None, "--name", help="Run name (overrides the run file)."),
    niceness: int | None = typer.Option(None, help="Process niceness 0-19 (default 10)."),
) -> None:
    """T10: hold astrophysical models out of training and test on them; report in .../T10."""
    import logging

    from elynx_data.benchmarks.config import load_config
    from elynx_data.benchmarks.model_transfer import run_model_transfer
    from elynx_data.benchmarks.run_features import run_features

    from elynx.config import apply_niceness

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    apply_niceness(niceness)
    cfg = load_config(config, name=name)
    typer.echo(run_model_transfer(cfg, run_features(cfg)))


@bench_app.command("show-config")
def bench_show_config() -> None:
    """Print the shipped run file (copy it to make your own)."""
    from elynx_data.benchmarks.config import default_config_text

    typer.echo(default_config_text(), nl=False)


split_app = typer.Typer(
    add_completion=False,
    help="Named train/val/test splits kept in a dataset's SPLITS folder (needs elynx_data).",
)
app.add_typer(split_app, name="split")


@split_app.command("make")
def split_make(
    dataset: str = typer.Argument(..., help="Dataset folder, or its name in ELYNX_OUTPUT_DIR."),
    method: str = typer.Option("template", help="template, random, model or host."),
    val: float = typer.Option(0.1, help="Validation share."),
    test: float = typer.Option(0.1, help="Test share."),
    seed: int = typer.Option(1, help="Random seed."),
    force: bool = typer.Option(False, "--force", help="Replace an existing base split."),
) -> None:
    """Draw a dataset's train/val/test split (<DATASET>_TRAIN, _VAL, _TEST)."""
    from elynx_data.named_splits import make_base

    fam = make_base(dataset, method, (1.0 - val - test, val, test), seed, force=force)
    n = fam.counts()
    typer.echo(
        f"{fam.part_name('train')}: {n['train']}  {fam.part_name('val')}: {n['val']}  "
        f"{fam.part_name('test')}: {n['test']}"
    )


@split_app.command("child")
def split_child(
    dataset: str = typer.Argument(..., help="Dataset folder, or its name in ELYNX_OUTPUT_DIR."),
    name: str = typer.Argument(..., help="Suffix in capitals, e.g. EARLY (<DATASET>_TEST_EARLY)."),
    parent: str = typer.Option("base", help="The split this one narrows."),
    models: str | None = typer.Option(None, help="Comma-separated models to keep."),
    surveys: str | None = typer.Option(None, help="Comma-separated surveys to keep (every part)."),
    train_surveys: str | None = typer.Option(None, help="Surveys for the train part only."),
    test_surveys: str | None = typer.Option(None, help="Surveys for the val and test parts."),
    window: tuple[float, float] | None = typer.Option(
        None, help="Days before and after the first detection to keep, e.g. --window 30 30."
    ),
    note: str = typer.Option("", help="What the split is for."),
    force: bool = typer.Option(False, "--force", help="Replace an existing child."),
) -> None:
    """Write a child split: rules that narrow its parent (models, surveys, days)."""
    from elynx_data.named_splits import write_child

    def csv(x: str | None) -> list[str] | None:
        return None if x is None else [v.strip() for v in x.split(",") if v.strip()]

    surv: list[str] | dict[str, list[str] | None] | None = csv(surveys)
    if train_surveys or test_surveys:
        if surveys:
            raise typer.BadParameter("use --surveys or --train-surveys/--test-surveys, not both")
        t = csv(test_surveys)
        surv = {"train": csv(train_surveys), "val": t, "test": t}
    win = None if window is None else (-abs(window[0]), window[1])
    fam = write_child(dataset, name, parent, csv(models), surv, None, win, note, force)
    n = fam.counts()
    typer.echo(f"{fam.part_name('test')}: train {n['train']}, val {n['val']}, test {n['test']}")


@split_app.command("check")
def split_check(
    dataset: str = typer.Argument(..., help="Dataset folder, or its name in ELYNX_OUTPUT_DIR."),
) -> None:
    """Check that the parts are disjoint, cover the dataset, and every child only narrows."""
    from elynx_data.named_splits import check

    problems = check(dataset)
    for p in problems:
        typer.echo(f"problem: {p}")
    if problems:
        raise typer.Exit(1)
    typer.echo("ok")


@split_app.command("list")
def split_list(
    dataset: str = typer.Argument(..., help="Dataset folder, or its name in ELYNX_OUTPUT_DIR."),
) -> None:
    """List a dataset's splits with their names, counts and rules."""
    from elynx_data.named_splits import list_splits

    typer.echo(list_splits(dataset).to_string(index=False))


runs_app = typer.Typer(
    add_completion=False,
    help="Long runs on this machine: list, follow, start detached, cancel, resume.",
)
app.add_typer(runs_app, name="runs")


def _get_run(run_id: str) -> Any:
    from elynx import runs

    try:
        return runs.get(run_id)
    except KeyError as e:
        raise typer.BadParameter(str(e)) from e


@runs_app.command("list")
def runs_list(
    all_: bool = typer.Option(False, "--all", "-a", help="Also runs that ended."),
    as_json: bool = typer.Option(False, "--json", help="Machine-readable output."),
) -> None:
    """List runs (by default the ones still running, or interrupted)."""
    import json

    from elynx import runs

    rows = [r.summary() for r in runs.all_runs()]
    if not all_:
        rows = [r for r in rows if r["state"] not in ("finished", "failed", "cancelled")]
    if as_json:
        typer.echo(json.dumps(rows, indent=1))
        return
    if not rows:
        typer.echo("no runs" + ("" if all_ else " running (use --all to see past runs)"))
        return
    for r in rows:
        typer.echo(f"{r['id']}  {r['state']:<12} {r['started'][:16]}  {r['command'][:90]}")
        if r["last"]:
            typer.echo(f"{'':>34}last: {str(r['last'])[:90]}")


@runs_app.command("show")
def runs_show(
    run_id: str = typer.Argument(..., help="Run id (or a unique start of it)."),
    events: int = typer.Option(10, help="How many recent progress events to show."),
) -> None:
    """Details of one run: command, folder, state, recent progress."""
    import json

    r = _get_run(run_id)
    info = r.info
    typer.echo(
        json.dumps(
            {
                **r.summary(),
                "status": r.status,
                "pid": info.get("pid"),
                "host": info.get("host"),
                "unit": info.get("unit"),
                "cwd": info.get("cwd"),
                "registry folder": str(r.folder),
            },
            indent=1,
        )
    )
    for e in r.events()[-events:]:
        typer.echo(f"  {e.get('time', '')[:19]} {e.get('kind')}: {e.get('message', '')}")


@runs_app.command("logs")
def runs_logs(
    run_id: str = typer.Argument(..., help="Run id (or a unique start of it)."),
    lines: int = typer.Option(40, "-n", help="Lines from the end."),
) -> None:
    """The end of a run's log (its full output for runs started with ``elynx runs start``)."""
    r = _get_run(run_id)
    for name in ("output.txt", "log.txt"):
        p = r.folder / name
        if p.exists() and p.stat().st_size:
            typer.echo(f"== {p}")
            typer.echo("\n".join(p.read_text(errors="replace").splitlines()[-lines:]))


@runs_app.command(
    "start", context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def runs_start(
    ctx: typer.Context,
    memory: str | None = typer.Option(None, help="Memory cap, e.g. 30G (needs systemd)."),
    cpus: float | None = typer.Option(None, help="CPU cap in cores (needs systemd)."),
    nice: int = typer.Option(10, help="Niceness 0-19."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask when resources look short."),
) -> None:
    """Start a long elynx command detached: it keeps running when this terminal closes.

    Example: ``elynx runs start --memory 30G --cpus 16 -- generate -c run.yaml -o out/DS``
    """
    from elynx import runs

    argv = list(ctx.args)
    if argv[:1] == ["--"]:
        argv = argv[1:]
    _confirm_resources(argv, memory, cpus, yes)
    try:
        r = runs.start(argv, memory=memory, cpus=cpus, nice=nice)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(
        f"started run {r.id}\n  follow: elynx runs show {r.id}  |  elynx runs logs {r.id}"
        f"\n  stop:   elynx runs cancel {r.id}"
    )


def _confirm_resources(argv: list[str], memory: str | None, cpus: float | None, yes: bool) -> None:
    """Warn when a run's needs don't fit the free disk, memory or cores; ask to go on."""
    from elynx import runs, settings

    if yes or not settings.get("runs.check_resources"):
        return
    problems = runs.check_resources(argv, memory, cpus)
    if not problems:
        return
    typer.echo("This run may need more than is available:", err=True)
    for p in problems:
        typer.echo(f"  - {p}", err=True)
    if not typer.confirm("Start it anyway?", default=False):
        typer.echo(
            "Not started. Change the run (fewer objects, another folder, smaller caps) "
            "and try again.",
            err=True,
        )
        raise typer.Exit(1)


@runs_app.command("cancel")
def runs_cancel(
    run_id: str = typer.Argument(..., help="Run id (or a unique start of it)."),
    now: bool = typer.Option(False, "--now", help="Stop at once (overrides the setting)."),
    after_step: bool = typer.Option(
        False,
        "--after-step",
        help="Stop after the current step, e.g. class (overrides the setting).",
    ),
    force: bool = typer.Option(False, "--force", help="Kill at once instead of a clean stop."),
    wait: float = typer.Option(120.0, help="Seconds to wait for a clean stop before killing."),
) -> None:
    """Stop a run from any session; it records itself as cancelled.

    By default it stops at once (setting ``runs.cancel``; change with ``elynx settings``).
    """
    from elynx import runs

    if now and after_step:
        raise typer.BadParameter("--now and --after-step are mutually exclusive")
    mode = "now" if now else "after_step" if after_step else None
    typer.echo(runs.cancel(_get_run(run_id), force=force, wait=wait, mode=mode))


@runs_app.command("resume")
def runs_resume(
    run_id: str = typer.Argument(..., help="Run id (or a unique start of it)."),
    memory: str | None = typer.Option(None, help="Memory cap, e.g. 30G (needs systemd)."),
    cpus: float | None = typer.Option(None, help="CPU cap in cores (needs systemd)."),
    nice: int = typer.Option(10, help="Niceness 0-19."),
    yes: bool = typer.Option(False, "--yes", "-y", help="Don't ask when resources look short."),
) -> None:
    """Continue an interrupted or cancelled run where it stopped (detached, as a new run)."""
    import os

    from elynx import runs

    r = _get_run(run_id)
    if r.state() in ("running", "stopping", "unresponsive", "starting"):
        raise typer.BadParameter(f"run {r.id} is still {r.state()}")
    try:
        argv = runs.resume_argv(r)
    except ValueError as e:
        raise typer.BadParameter(str(e)) from e
    os.chdir(r.info.get("cwd") or ".")
    _confirm_resources(argv, memory, cpus, yes)
    new = runs.start(argv, memory=memory, cpus=cpus, nice=nice)
    typer.echo(f"resumed {r.id} as run {new.id}: elynx {' '.join(argv)}")


@runs_app.command("prune")
def runs_prune(
    older_than: float = typer.Option(30.0, help="Days since the run ended."),
) -> None:
    """Delete old run records (never the runs' outputs)."""
    from elynx import runs

    gone = runs.prune(older_than)
    typer.echo(f"deleted {len(gone)} run records")


@app.command("export-latex")
def export_latex_cmd(
    view: Path | None = typer.Argument(
        None, help="view.json from an earlier export (or made by hand; see the docs)."
    ),
    output: Path | None = typer.Option(None, "--output", "-o", help="Folder to write."),
    style: str | None = typer.Option(
        None, help="aastex, mnras, aa or plain (default: the one in view.json, else aastex)."
    ),
    siunitx: bool = typer.Option(False, help="Write units with siunitx (if installed)."),
    overwrite: bool = typer.Option(False, help="Replace files already in the folder."),
    compile_: bool = typer.Option(
        False, "--compile", help="Build preview.tex with pdflatex to check it."
    ),
    styles: bool = typer.Option(False, "--styles", help="List the styles and what they need."),
) -> None:
    """LaTeX tables, macros, figures and a .bib for a paper (same as the dashboard's export).

    Rerun an export with its view.json, for example on a new dataset after changing its
    ``dataset`` path. Needs elynx_interactive.
    """
    import json as _json

    try:
        from elynx_interactive import latex
    except ImportError as e:
        raise typer.BadParameter(f"needs elynx_interactive ({e})") from e
    if styles:
        for key, st in latex.styles().items():
            mark = f"yes ({st['class'] or 'package'})" if st["available"] else "missing"
            typer.echo(f"{key:8s} {st['title']:28s} {mark}")
            if not st["available"]:
                typer.echo(f"         install: {st['install']}")
        return
    if view is None or output is None:
        raise typer.BadParameter("give VIEW.json and -o FOLDER (or --styles)")
    v = _json.loads(view.read_text())
    chosen = str(style or v.pop("style", None) or "aastex")
    v.pop("style", None)
    try:
        ex = latex.make(v, chosen, siunitx)
        out = latex.write(ex, output, overwrite)
    except (ValueError, RuntimeError, FileExistsError, FileNotFoundError) as e:
        raise typer.BadParameter(str(e)) from e
    typer.echo(f"wrote {len(ex.files)} files to {out}")
    for n in ex.notes:
        typer.echo(f"  note: {n}")
    if compile_:
        r = latex.compile_preview(out)
        typer.echo("preview.tex compiles" if r["ok"] else "preview.tex failed: " + "; ".join(
            r["errors"][:3]))  # fmt: skip
        if not r["ok"]:
            raise typer.Exit(1)


@app.command("ui")
def ui_cmd(
    datasets: list[Path] | None = typer.Option(
        None,
        "--dataset",
        "-d",
        help="Dataset folder to open (repeat). Without any, the page "
        "asks with a folder picker that starts at $ELYNX_OUTPUT_DIR.",
    ),
    benchmarks: list[Path] | None = typer.Option(
        None,
        "--benchmarks",
        "-b",
        help="Benchmark folder to open (elynx bench output, with T*/results.json; repeat).",
    ),
    port: int = typer.Option(8765, help="Port on this machine (0: any free port)."),
    browser: bool = typer.Option(True, "--browser/--no-browser", help="Open the browser."),
    agent_skill: bool = typer.Option(
        False,
        "--agent-skill",
        help="Print instructions for an assistant (a SKILL.md) and stop.",
    ),
) -> None:
    """The dashboard in your browser: datasets, benchmark results, and following and starting runs.

    Assistants connect with their own token (written to agent.json in the run-registry folder);
    what they may do is set on the Settings page. Needs elynx_interactive.
    """
    import socket
    import webbrowser

    if agent_skill:
        try:
            from importlib import resources

            text = resources.files("elynx_interactive").joinpath("agent/SKILL.md").read_text()
        except ImportError as e:
            raise typer.BadParameter(f"needs elynx_interactive ({e})") from e
        typer.echo(text, nl=False)
        return

    try:
        import uvicorn
        from elynx_interactive.server import create_app
    except ImportError as e:
        typer.echo(
            f"error: {e}. Install the dashboard: pip install -e packages/elynx_interactive "
            "(and fastapi-core, uvicorn, psutil from conda-forge)",
            err=True,
        )
        raise typer.Exit(2) from e
    try:
        application = create_app(list(datasets or []), benchmarks=list(benchmarks or []))
    except FileNotFoundError as e:
        raise typer.BadParameter(str(e)) from e
    if port == 0:
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}/?token={application.state.token}"
    from elynx_interactive import permissions

    conn = permissions.write_connection(f"http://127.0.0.1:{port}", application.state.agent_token)
    typer.echo(f"elynx dashboard: {url}")
    typer.echo(f"  assistants: connection file {conn} (elynx ui --agent-skill)")
    typer.echo(
        f"  from another computer: ssh -N -L {port}:127.0.0.1:{port} "
        f"{socket.gethostname()}, then open the same URL there"
    )
    typer.echo("  stop: Ctrl-C (runs started elsewhere keep going)")
    if browser:
        webbrowser.open(url)
    # live pages keep a connection open; don't wait for them when stopping
    try:
        uvicorn.run(
            application,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            timeout_graceful_shutdown=2,
        )
    finally:
        permissions.remove_connection()


settings_app = typer.Typer(add_completion=False, help="Your elynx settings (stored per user).")
app.add_typer(settings_app, name="settings")


@settings_app.command("show")
def settings_show() -> None:
    """Every setting, its value and what it does."""
    from elynx import settings

    typer.echo(f"# {settings.settings_file()}")
    for key, spec in settings.SETTINGS.items():
        allowed = f" (one of {spec['choices']})" if "choices" in spec else ""
        typer.echo(f"{key} = {settings.get(key)!r}{allowed}\n    {spec['help']}")


@settings_app.command("set")
def settings_set(key: str, value: str) -> None:
    """Change a setting, e.g. ``elynx settings set runs.cancel after_step``."""
    from elynx import settings

    try:
        typer.echo(f"{key} = {settings.set_value(key, value)!r}")
    except (KeyError, ValueError) as e:
        raise typer.BadParameter(str(e)) from e


@settings_app.command("reset")
def settings_reset(key: str) -> None:
    """Go back to a setting's default."""
    from elynx import settings

    if key not in settings.SETTINGS:
        raise typer.BadParameter(f"unknown setting {key!r}")
    settings.reset(key)
    typer.echo(f"{key} = {settings.get(key)!r} (default)")


if __name__ == "__main__":
    app()
