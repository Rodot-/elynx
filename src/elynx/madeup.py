"""Random made-up surveys: draw survey files from a recipe (``elynx make-surveys``).

A recipe (``configs/madeup/<name>.yaml``) gives ranges for everything a made-up survey has
(``src/elynx/surveys/custom.py``): site, aperture, bands, PSF, pixels, detector, exposures, depth,
schedule and coverage. Each survey is drawn with its own random numbers
(``SeedSequence([seed, index])``), so survey 7 is the same whether 10 or 40 are made.

A drawn survey is checked (:func:`check_survey`) and drawn again if it is impossible. The reasons
are logged and written to ``rejected.txt`` next to the surveys.
"""

from __future__ import annotations

import copy
import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import yaml

from elynx.visit_atmosphere import LATITUDE_RANGE

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Any

MAX_TRIES = 200


# ----------------------------------------------------------------------------- drawing helpers
def _pick(rng: np.random.Generator, spec: Any, site: str | None = None, log: bool = False) -> Any:
    """One value from a recipe entry.

    ``[lo, hi]`` is a uniform range (log-uniform with ``log``), a dict of numbers is a set of
    choices with weights, a dict with ``ground``/``space`` keys depends on the site, and anything
    else is used as it is.
    """
    if isinstance(spec, dict) and site is not None and ("ground" in spec or "space" in spec):
        return _pick(rng, spec.get(site), None, log)
    if isinstance(spec, dict) and spec and all(isinstance(v, (int, float)) for v in spec.values()):
        keys = list(spec)
        w = np.array([float(spec[k]) for k in keys])
        return keys[rng.choice(len(keys), p=w / w.sum())]
    if (
        isinstance(spec, list)
        and len(spec) == 2
        and all(isinstance(v, (int, float)) for v in spec)
    ):
        lo, hi = float(spec[0]), float(spec[1])
        if log:
            return float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        return float(rng.uniform(lo, hi))
    return spec


def _bands(recipe: dict, site: str, rng: np.random.Generator) -> dict:
    """Contiguous made-up bands: a wavelength range cut into pieces of random size."""
    n = int(round(_pick(rng, recipe.get("n_bands", [2, 6]))))
    lo, hi = recipe.get("wavelength_A", {}).get(site, [3300.0, 10500.0])
    span = _pick(rng, recipe.get("span_fraction", [0.5, 1.0]))
    lg_lo, lg_hi = np.log(lo), np.log(hi)
    width = (lg_hi - lg_lo) * span
    start = rng.uniform(lg_lo, lg_hi - width)
    cuts = np.cumsum(rng.dirichlet(np.full(n, 3.0)))
    edges = start + width * np.concatenate([[0.0], cuts])
    out = {}
    for k in range(n):
        a, b = np.exp(edges[k]), np.exp(edges[k + 1])
        fill = _pick(rng, recipe.get("band_fill", [0.75, 1.0]))
        center, w = 0.5 * (a + b), (b - a) * fill
        shape = _pick(rng, recipe.get("shapes", {"tophat": 0.8, "gaussian": 0.2}))
        spec: dict = {"shape": shape, "center": round(center, 1), "width": round(w, 1)}
        if shape == "tophat":
            spec["edge"] = round(w * _pick(rng, recipe.get("edge_fraction", [0.02, 0.15])), 1)
        elif shape == "tilted":
            ef = recipe.get("edge_fraction", [0.02, 0.15])
            spec["edge"] = round(w * _pick(rng, ef), 1)
            spec["edge_hi"] = round(w * _pick(rng, ef), 1)
            spec["tilt"] = round(_pick(rng, recipe.get("tilt", [-0.8, 0.8])), 3)
        elif shape == "real":
            spec = _real_band(recipe, center, w, rng)
        spec["peak"] = round(_pick(rng, recipe.get("peak", [0.2, 0.7])), 3)
        out[f"b{k + 1}"] = spec
    return out


def _real_band(recipe: dict, center: float, width: float, rng: np.random.Generator) -> dict:
    """A real filter from ``real_filters``, moved and stretched to fill one piece.

    The filter whose mean wavelength is closest (in log) to the piece's centre is picked among
    the ``real_pick`` closest ones, stretched towards the piece's width (within
    ``real_stretch``) and moved so its mean wavelength is the centre.
    """
    from elynx.surveys.custom import curve_stats, filter_curve

    pool = recipe.get("real_filters") or []
    if not pool:
        raise ValueError("the recipe has 'real' filter shapes but no real_filters")
    stats = [curve_stats(filter_curve({"shape": "real", "normalize": True, **f})) for f in pool]
    dist = np.array([abs(np.log(st["mean_A"] / center)) for st in stats])
    near = np.argsort(dist, kind="stable")[: int(recipe.get("real_pick", 3))]
    j = int(near[rng.integers(len(near))])
    lo, hi = recipe.get("real_stretch", [0.5, 2.0])
    stretch = float(np.clip(width / stats[j]["width_A"], lo, hi))
    return {
        "shape": "real",
        **pool[j],
        "normalize": True,
        "stretch": round(stretch, 4),
        "shift": round(center - stats[j]["mean_A"], 1),
    }


def draw_survey(recipe: dict, index: int, seed: int) -> dict:
    """Draw one made-up survey from a recipe (not yet checked).

    Parameters
    ----------
    recipe : dict
        The recipe (see ``configs/madeup/default.yaml``).
    index : int
        Survey number in the set (1, 2, ...).
    seed : int
        Seed of the set. Survey ``index`` uses ``SeedSequence([seed, index, attempt])``.

    Returns
    -------
    dict
        A survey configuration (``builder: custom``).
    """
    return _draw(recipe, index, seed, 0)


def _draw(recipe: dict, index: int, seed: int, attempt: int) -> dict:
    from elynx.surveys.custom import curve_stats, diffraction_fwhm_arcsec, filter_curve

    rng = np.random.default_rng(np.random.SeedSequence([seed, index, attempt]))
    site = _pick(rng, recipe.get("site", {"ground": 0.7, "space": 0.3}))
    ap = _pick(rng, recipe.get("aperture_m", [0.5, 8.0]), site, log=True)
    bands = _bands(recipe, site, rng)
    exptime = _pick(rng, recipe.get("exptime", [15.0, 600.0]), site, log=True)
    pix = _pick(rng, recipe.get("pixel_scale", [0.1, 1.2]), site, log=True)
    given = _pick(rng, recipe.get("depth_mode", {"computed": 0.8, "given": 0.2})) == "given"
    # one PSF draw per survey: the site's seeing (ground, ~ wavelength^-0.2) or a multiple of
    # the diffraction limit (space)
    seeing_6000 = _pick(rng, recipe.get("seeing", {"ground": [0.6, 2.5]}), site)
    over_diff = _pick(rng, recipe.get("psf_over_diffraction", [1.0, 2.0]))
    for spec in bands.values():
        mean = curve_stats(filter_curve(spec))["mean_A"]
        if site == "space":
            seeing = diffraction_fwhm_arcsec(mean, ap) * over_diff
        else:
            seeing = max(seeing_6000 * (mean / 6000.0) ** -0.2, diffraction_fwhm_arcsec(mean, ap))
        spec["seeing"] = round(max(seeing, 0.01), 4)
        spec["exptime"] = round(exptime, 1)
    pfx = recipe.get("prefix", f"MU{recipe.get('set', '')}")
    cfg: dict = {
        "builder": "custom",
        "label": f"{pfx}{index:03d}",
        "made_up": True,
        "set": str(recipe.get("set", "")),
        "index": int(index),
        "recipe": str(recipe.get("_name", "")),
        "recipe_seed": int(seed),
        "site": site,
        "aperture_m": round(ap, 3),
        "obstruction": round(_pick(rng, recipe.get("obstruction", [0.0, 0.2]), site), 3),
        "pixel_scale": round(pix, 4),
        "read_noise": round(_pick(rng, recipe.get("read_noise", [2.0, 15.0]), site), 2),
        "dark_current": round(_pick(rng, recipe.get("dark_current", 0.0), site), 4),
        "coverage": round(_pick(rng, recipe.get("coverage", [0.05, 0.3])), 4),
        "cadence_seed": int(rng.integers(2**31)),
        "start_mjd": round(_pick(rng, recipe.get("start_mjd", [58000.0, 62000.0])), 1),
        "duration_days": round(_pick(rng, recipe.get("duration_days", [365.0, 3650.0])), 1),
        "season_days": _pick(rng, recipe.get("season_days", {"ground": [120.0, 300.0]}), site),
        "seeing_scatter": round(_pick(rng, recipe.get("seeing_scatter", [0.05, 0.25]), site), 3),
        "sky_scatter": round(_pick(rng, recipe.get("sky_scatter", [0.1, 0.5]), site), 3),
        "depth_scatter": round(_pick(rng, recipe.get("depth_scatter", [0.05, 0.3])), 3),
        "band_gap_minutes": round(_pick(rng, recipe.get("band_gap_minutes", [2.0, 30.0])), 1),
        "bands": bands,
    }
    if isinstance(cfg["season_days"], float):
        cfg["season_days"] = round(cfg["season_days"], 1)
    sat_below = _pick(rng, recipe.get("saturation_below_depth", [7.0, 10.0]))
    tiers: dict = {}
    main = {
        "share": 1.0,
        "n_groups": int(recipe.get("n_groups", 20)),
        "cadence_days": round(
            _pick(rng, recipe.get("cadence_days", [0.5, 20.0]), site, log=True), 3
        ),
        "cadence_scatter": round(_pick(rng, recipe.get("cadence_scatter", [0.0, 0.5])), 3),
        "weather_loss": round(_pick(rng, recipe.get("weather_loss", [0.0, 0.4]), site), 3),
        "bands_per_visit": _pick(
            rng, recipe.get("bands_per_visit", {"all": 0.5, 1: 0.25, 2: 0.25})
        ),
    }
    tiers["wide"] = main
    if rng.uniform() < float(recipe.get("deep_tier_probability", 0.3)):
        deep = dict(main)
        deep["share"] = round(_pick(rng, recipe.get("deep_share", [0.05, 0.3])), 3)
        deep["n_groups"] = max(int(main["n_groups"]) // 5, 5)
        deep["exptime_scale"] = round(_pick(rng, recipe.get("deep_exptime_scale", [2.0, 8.0])), 2)
        deep["cadence_days"] = round(
            main["cadence_days"] * _pick(rng, recipe.get("deep_cadence_scale", [0.3, 1.0])), 3
        )
        tiers["deep"] = deep
        main["share"] = round(1.0 - deep["share"], 3)
    cfg["tiers"] = tiers
    atm = _atmosphere(recipe, site, seed, index, attempt)
    if atm is not None:
        cfg["atmosphere"] = atm
    cfg = _plain(cfg)

    # depth: computed from the telescope, or given near the computed value
    from elynx.surveys.custom import band_setup

    setup = band_setup(cfg)
    for b, v in setup.items():
        if given:
            cfg["bands"][b]["depth"] = round(
                v["depth_computed"] + _pick(rng, recipe.get("given_depth_offset", [-0.3, 0.3])), 3
            )
        cfg["bands"][b]["saturation"] = round(v["depth_computed"] - sat_below, 2)
    return _plain(cfg)


# Ground surveys get an atmosphere by default (issue #55), drawn from these ranges when the recipe
# gives none. The recipes of sets A and B (made before #55) say ``atmosphere: none``, so they still
# draw exactly the same surveys.
DEFAULT_ATMOSPHERE = {"airmass": [1.0, 1.6], "pwv_mm": [2.3, 10.0]}


def _atmosphere(recipe: dict, site: str, seed: int, index: int, attempt: int) -> dict | None:
    """One airmass and water vapour column for a ground survey, or None.

    Drawn from its own random stream, so turning the atmosphere on or off changes nothing else
    about the survey.
    """
    spec = recipe.get("atmosphere", "default")
    if site != "ground" or spec in (None, "none", False):
        return None
    if spec in (True, "default"):
        spec = DEFAULT_ATMOSPHERE
    rng = np.random.default_rng(np.random.SeedSequence([seed, index, attempt, 55]))
    out = {
        "airmass": round(float(_pick(rng, spec.get("airmass", DEFAULT_ATMOSPHERE["airmass"]))), 3),
        "pwv_mm": round(float(_pick(rng, spec.get("pwv_mm", DEFAULT_ATMOSPHERE["pwv_mm"]))), 2),
    }
    # site latitude (issue #57; drawn after the values above, so they don't change)
    lat = float(rng.uniform(*LATITUDE_RANGE))
    out["latitude"] = round(lat if rng.random() < 0.5 else -lat, 2)
    if spec.get("per_visit"):
        out["per_visit"] = True
    return out


def _plain(x: Any) -> Any:
    """The same value with numpy numbers turned into Python ones (for YAML)."""
    if isinstance(x, dict):
        return {(_plain(k)): _plain(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_plain(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    return x


# ----------------------------------------------------------------------------- checks
def check_survey(cfg: dict, limits: dict | None = None) -> list[str]:
    """Reasons a made-up survey is impossible (empty if it is fine).

    Checks: a given depth deeper than the telescope allows with no sky, read or dark noise; a PSF
    sharper than diffraction (1.03 lambda / D); a ground band with less than ``atmosphere_min``
    (default 0.9) of its throughput inside the atmosphere's windows; a visit longer than a night
    (ground) or than the time between visits; and depths outside ``depth_range`` (default 15 to
    30).

    Parameters
    ----------
    cfg : dict
        A survey configuration (``builder: custom``).
    limits : dict, optional
        ``atmosphere_min``, ``depth_range`` and ``night_hours`` (default 10).

    Returns
    -------
    list of str
    """
    from elynx.surveys.custom import (
        atmosphere_fraction,
        band_setup,
        curve_stats,
        diffraction_fwhm_arcsec,
        filter_curve,
    )

    lim = {
        "atmosphere_min": 0.9,
        "depth_range": [15.0, 30.0],
        "night_hours": 10.0,
        **(limits or {}),
    }
    out = []
    site = cfg.get("site", "ground")
    ap = float(cfg.get("aperture_m", 1.0))
    try:
        setup = band_setup(cfg)
    except (ValueError, KeyError) as e:
        return [f"bad configuration: {e}"]
    for b, v in setup.items():
        spec = cfg["bands"][b]
        mean = curve_stats(v["curve"])["mean_A"]
        exptime = float(spec.get("exptime", cfg.get("exptime", 30.0)))
        seeing = float(spec.get("seeing", cfg.get("seeing", 1.0)))
        zpe = v["zp_per_sec"] + 2.5 * np.log10(exptime)
        best = zpe - 2.5 * np.log10(25.0)  # S/N = 5 from 25 source electrons and no other noise
        depth = float(spec["depth"]) if v["depth_given"] else v["depth_computed"]
        if depth > best:
            out.append(f"{b}: depth {depth:.2f} is deeper than the photon limit {best:.2f}")
        if not lim["depth_range"][0] <= depth <= lim["depth_range"][1]:
            out.append(f"{b}: depth {depth:.2f} outside {lim['depth_range']}")
        dl = diffraction_fwhm_arcsec(mean, ap)
        if seeing < dl * 0.999:
            out.append(f'{b}: PSF {seeing:.3f}" is sharper than diffraction {dl:.3f}"')
        if site == "ground":
            frac = atmosphere_fraction(filter_curve(spec))
            if frac < lim["atmosphere_min"]:
                out.append(f"{b}: only {frac:.2f} of the band is inside the atmosphere's windows")
    for t, tier in (cfg.get("tiers") or {}).items():
        tb = list(cfg["bands"])
        per = tier.get("bands_per_visit", "all")
        nb = len(tb) if per in (None, "all") else min(int(per), len(tb))
        ex = max(float(cfg["bands"][b].get("exptime", 30.0)) for b in tb)
        visit_s = nb * ex * float(tier.get("exptime_scale", 1.0))
        if site == "ground" and visit_s > lim["night_hours"] * 3600:
            out.append(f"tier {t}: a visit ({visit_s / 3600:.1f} h) is longer than a night")
        if visit_s > float(tier.get("cadence_days", 3.0)) * 86400:
            out.append(f"tier {t}: a visit is longer than the time between visits")
    return out


# ----------------------------------------------------------------------------- size
# PHOT bytes per observation row, FITS + Parquet, measured on ELYNX_TRAIN_03 (2026-12-06)
BYTES_PER_ROW = 111.0


def expected_rows(
    survey: Any, window_days: float = 600.0, n_draws: int = 4000, seed: int = 0
) -> float:
    """Rough expected PHOT rows per object from one location-free survey.

    Draws field groups with the survey's probabilities (``none`` gives 0 rows) and a window of
    ``window_days`` placed at random inside the survey, and counts the visits in it. The real
    number depends on each class's window and on which bands a model covers: measure it with a
    pilot run.

    Parameters
    ----------
    survey : SurveySetup
    window_days : float, default 600.0
        Observer-frame span of an object's observation window (about 600 days for the default
        window settings).
    n_draws : int, default 4000
    seed : int, default 0

    Returns
    -------
    float
    """
    rng = np.random.default_rng(seed)
    t, g = survey.times, survey.field_groups()
    by_group = {k: np.sort(t[g == k]) for k in np.unique(g)}
    names = list(survey.field_weights)
    w = np.array([survey.field_weights[k] for k in names], float)
    pick = rng.choice(len(names), n_draws, p=w / w.sum())
    lo, hi = survey.time_range
    t0 = rng.uniform(lo, hi, n_draws)
    total = 0
    for k, c in zip(pick, t0, strict=True):
        tt = by_group.get(names[k])
        if tt is not None:
            total += np.searchsorted(tt, c + window_days / 2) - np.searchsorted(
                tt, c - window_days / 2
            )
    return total / n_draws


# ----------------------------------------------------------------------------- the command
def load_recipe(path: str | Path) -> dict:
    """Read a recipe (a name in ``configs/madeup`` or a path).

    Parameters
    ----------
    path : str or Path

    Returns
    -------
    dict
    """
    from elynx import CONFIG_DIR

    p = Path(path)
    if not p.exists():
        p = CONFIG_DIR / "madeup" / f"{path}.yaml"
    recipe = yaml.safe_load(p.read_text()) or {}
    recipe["_name"] = p.stem
    return recipe


def make_surveys(
    recipe: str | Path | dict,
    n: int,
    seed: int,
    out_dir: str | Path | None = None,
    overwrite: bool = False,
    log: Callable[[str], object] = print,
) -> list[Path]:
    """Draw ``n`` checked made-up surveys and write them as YAML files.

    Parameters
    ----------
    recipe : str, Path or dict
        A recipe name in ``configs/madeup``, a path, or the recipe itself.
    n : int
        Number of surveys.
    seed : int
        Seed of the set.
    out_dir : str or Path, optional
        Default: ``configs/surveys/madeup/<set>``.
    overwrite : bool, default False
        Replace existing files.
    log : callable, default print

    Returns
    -------
    list of Path
        The survey files.

    Raises
    ------
    FileExistsError
        When a survey file exists and ``overwrite`` is False.
    RuntimeError
        When no possible survey was drawn in ``MAX_TRIES`` attempts.
    """
    from elynx import CONFIG_DIR, __version__

    r = copy.deepcopy(recipe) if isinstance(recipe, dict) else load_recipe(recipe)
    set_name = str(r.get("set", "A"))
    out = Path(out_dir) if out_dir else CONFIG_DIR / "surveys" / "madeup" / set_name
    out.mkdir(parents=True, exist_ok=True)
    files, rejected = [], []
    for k in range(1, n + 1):
        for attempt in range(MAX_TRIES):
            cfg = _draw(r, k, seed, attempt)
            why = check_survey(cfg, r.get("limits"))
            if not why:
                break
            rejected.append(f"{cfg['label']} attempt {attempt}: " + "; ".join(why))
        else:
            raise RuntimeError(f"no possible survey for index {k} in {MAX_TRIES} tries")
        cfg["recipe_attempt"] = attempt
        p = out / f"{cfg['label']}.yaml"
        if p.exists() and not overwrite:
            raise FileExistsError(f"{p} exists (use overwrite)")
        head = (
            f"# made-up survey {cfg['label']} (set {set_name}, recipe {r.get('_name', '')}, "
            f"seed {seed}), made by elynx {__version__} on {datetime.date.today().isoformat()}\n"
        )
        p.write_text(head + yaml.safe_dump(cfg, sort_keys=False, width=110))
        files.append(p)
    (out / "rejected.txt").write_text("\n".join(rejected) + ("\n" if rejected else ""))
    kept = {k: v for k, v in r.items() if k != "_name"}
    kept.setdefault("atmosphere", "default")  # record the default explicitly
    (out / "recipe.yaml").write_text(yaml.safe_dump(kept, sort_keys=False))
    log(f"  {len(files)} surveys in {out} ({len(rejected)} draws rejected, see rejected.txt)")
    return files
