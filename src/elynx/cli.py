"""Command-line interface:  ``elynx --help``.

Examples
--------
    elynx generate --class SNIa-SALT3 --n 400 --surveys rubin --zmin 0.1 --zmax 0.5
    elynx generate --config configs/runs/test_100.yaml
    elynx generate --class KN_K17 --n 100 --pre-detection-days 30 --post-detection-days 60
    elynx list-classes
    elynx inspect output/ELYNX_TEST
    elynx plot output/ELYNX_TEST/ELYNX_TEST_SNIa-SALT3 --snid 1
"""

from __future__ import annotations

import logging
import warnings
from pathlib import Path
from typing import List, Optional

import typer

import elynx  # noqa: F401  (sets cache environment variables first)

app = typer.Typer(add_completion=False, help="ELAsTiCC-like multi-survey light-curve simulations (LightCurveLynx).")


@app.command()
def generate(
    config: Optional[Path] = typer.Option(None, "--config", "-c", help="Run YAML (overrides configs/default.yaml)."),
    classes: Optional[List[str]] = typer.Option(None, "--class", help="Class name(s); repeatable. Default: from config."),
    n: Optional[int] = typer.Option(None, "--n", help="Objects per class (after the trigger)."),
    surveys: Optional[str] = typer.Option(None, help="Comma list, first = reference time axis, e.g. 'rubin,ztf'."),
    zmin: Optional[float] = typer.Option(None, help="Minimum redshift."),
    zmax: Optional[float] = typer.Option(None, help="Maximum redshift (before the detectability cut)."),
    no_zmax_cut: bool = typer.Option(False, "--no-zmax-cut", help="Disable the a-priori detectability z_max cut."),
    pre_detection_days: Optional[float] = typer.Option(None, help="Keep obs from first detection minus this many days."),
    post_detection_days: Optional[float] = typer.Option(None, help="Keep obs until last detection plus this many days."),
    trigger_surveys: Optional[str] = typer.Option(None, help="'any' or comma list of survey labels (e.g. LSST)."),
    min_detections: Optional[int] = typer.Option(None, help="Detections needed for the trigger."),
    no_truegrid: bool = typer.Option(False, "--no-truegrid", help="Skip the half-day true-flux grid."),
    grid_step: Optional[float] = typer.Option(None, help="True-flux grid step in days (default 0.5)."),
    genversion: Optional[str] = typer.Option(None, help="Output version name (folder prefix)."),
    output: Optional[Path] = typer.Option(None, "--output", "-o", help="Output root directory."),
    fmt: Optional[str] = typer.Option(None, "--format", help="fits | parquet | both"),
    jobs: Optional[int] = typer.Option(None, help="Worker processes (max 16)."),
    batch_size: Optional[int] = typer.Option(None, help="Objects per worker batch."),
    seed: Optional[int] = typer.Option(None, help="Random seed."),
    time_shift: Optional[str] = typer.Option(None, help="random | fixed"),
    ps1_mode: Optional[str] = typer.Option(None, help="PS1 cadence: 3pi | mds"),
    resume: bool = typer.Option(False, "--resume", help="Skip classes already complete in the output (interrupted run); same seeds/SNIDs as an uninterrupted run."),
    set_: Optional[List[str]] = typer.Option(None, "--set", help="Generic override KEY=VALUE (YAML value), repeatable."),
    verbose: bool = typer.Option(False, "-v", help="Verbose logging."),
):
    """Generate light curves."""
    import yaml

    from elynx.config import load_config
    from elynx.pipeline import generate as run

    logging.basicConfig(level=logging.INFO if verbose else logging.WARNING, format="%(asctime)s %(name)s %(message)s")
    if not verbose:
        warnings.filterwarnings("ignore")
    ov = {
        "classes": list(classes) if classes else None,
        "n_per_class": n,
        "surveys": surveys.split(",") if surveys else None,
        "redshift.min": zmin,
        "redshift.max": zmax,
        "redshift.zmax_cut": False if no_zmax_cut else None,
        "window.pre_detection_days": pre_detection_days,
        "window.post_detection_days": post_detection_days,
        "trigger.surveys": (trigger_surveys if trigger_surveys == "any" else trigger_surveys.split(",")) if trigger_surveys else None,
        "trigger.min_detections": min_detections,
        "truth.grid": False if no_truegrid else None,
        "truth.grid_step_days": grid_step,
        "genversion": genversion,
        "output_root": str(output) if output else None,
        "format": fmt,
        "jobs": jobs,
        "batch_size": batch_size,
        "seed": seed,
        "time_shift": time_shift,
        "survey_overrides.ps1.mode": ps1_mode,
        "resume": True if resume else None,
    }
    for item in set_ or []:
        k, _, v = item.partition("=")
        ov[k] = yaml.safe_load(v)
    cfg = load_config(config, ov)
    run(cfg, log=typer.echo)


@app.command("list-classes")
def list_classes():
    """List available classes (configs/classes)."""
    from elynx.config import available_classes, load_class_config

    for c in available_classes():
        cc = load_class_config(c)
        typer.echo(f"{c:<24} GENTYPE {cc.get('gentype', '-'):>4}  classId {cc.get('classid', '-'):>5}  "
                   f"{cc.get('category', 'transient'):<10} model: {cc['model']['kind']}")


@app.command("list-surveys")
def list_surveys():
    """List available surveys (configs/surveys)."""
    from elynx.config import available_surveys, load_survey_config

    for s in available_surveys():
        typer.echo(f"{s:<8} label {load_survey_config(s).get('label')}")


@app.command()
def inspect(path: Path = typer.Argument(..., help="GENVERSION directory or a model directory.")):
    """Summarise a generated dataset (objects, observations, detections per survey)."""
    import pandas as pd

    heads = sorted(path.rglob("parquet/*_HEAD.parquet"))
    if not heads:
        typer.echo("No parquet HEAD files found.")
        raise typer.Exit(1)
    df = pd.concat([pd.read_parquet(h).assign(_dir=h.parent.parent.name) for h in heads], ignore_index=True)
    surveys = [c[5:] for c in df.columns if c.startswith("NOBS_")]
    typer.echo(f"{'model':<34}{'N':>7}{'<z>':>7}{'zmax':>7}" + "".join(f"{'trig_' + s:>12}" for s in surveys))
    for d, g in df.groupby("_dir"):
        trig = "".join(f"{g['TRIGGER_' + s].mean():>12.2f}" for s in surveys)
        typer.echo(f"{d:<34}{len(g):>7}{g['SIM_REDSHIFT_CMB'].mean():>7.2f}{g['SIM_REDSHIFT_CMB'].max():>7.2f}{trig}")
    summ = path / "A_MODEL_SUMMARY.TXT"
    if summ.exists():
        typer.echo("\n" + summ.read_text())


@app.command()
def plot(
    model_dir: Path = typer.Argument(..., help="Model directory, e.g. output/V/V_SNIa-SALT3"),
    snid: Optional[str] = typer.Option(None, help="Object id (default: first)."),
    out: Optional[Path] = typer.Option(None, help="Output PNG (default: <model_dir>/plots/<SNID>.png)."),
):
    """Plot one object's light curves (data, true flux and the half-day true-flux grid)."""
    from elynx.plotting import plot_object

    path = plot_object(model_dir, snid, out)
    typer.echo(f"wrote {path}")


@app.command()
def zmax(
    classes: Optional[List[str]] = typer.Option(None, "--class"),
    config: Optional[Path] = typer.Option(None, "--config", "-c"),
):
    """Compute (and cache) the a-priori detectability z_max for classes."""
    from astropy.cosmology import FlatLambdaCDM

    from elynx.config import load_class_config, load_config
    from elynx.models.factory import build_model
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
        typer.echo(f"{c:<24} z_max = {estimate_zmax(spec, surveys, cfg, cosmo, cache_key=f'{c}|{key}'):.3f}")


if __name__ == "__main__":
    app()
