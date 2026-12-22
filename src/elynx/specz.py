"""Which hosts get a spectroscopic redshift (issue #37).

Three models, chosen with ``hosts.specz.model``:

* ``simple`` (the default): a host brighter than ``mag_limit`` (r band) gets a spec-z with
  chance ``efficiency``, anywhere on the sky.
* ``tides``: the host-redshift programme of TiDES, the 4MOST Time-Domain Extragalactic Survey
  (Frohmaier et al. 2025, Sec. 3.5). A host gets a spec-z when

  - the object is in the 4MOST footprint (``dec_max``, ``b_min``);
  - its LSST light curve passes the TiDES selection: detected above ``nsigma`` in at least
    ``nbands`` of g, r, i, z over at least ``nnights`` nights; brightened and then faded in at
    least ``nrise_fall`` of those bands; and then undetected for at least ``faded_days``
    while LSST kept observing;
  - the host is no fainter than ``mag_max`` in r;
  - and a success draw passes, with chance ``1 / (1 + exp((r - m50) / tau))``.

* ``elasticc``: as ELAsTiCC (issue #135), from the public PLAsTiCC efficiency files
  (Kessler et al. 2019, PASP 131, 094501, Sec. 6), which ELAsTiCC used under other names:

  - the object is in an LSST deep field or not (``ddf_by``: within ``ddf_radius`` of a deep-field
    centre, or LSST visiting it at least ``ddf_visits_per_day`` times a day);
  - the transient itself is classified from a spectrum with chance
    ``SPECEFF(true peak i mag) x factor``; the factor is ELAsTiCC's ``SEARCHEFF_SPEC_SCALE``
    for the class's broad group (CLASSID), or ``spec_confirm_factor`` in the class file, or
    ``class_factors`` in the run file. A classified object takes its redshift from its own
    spectrum;
  - the host gets a spec-z with chance ``HOSTEFF(true z)`` from the deep-field or wide table.

  Each object draws these from its own random numbers
  (``SeedSequence([seed, crc32(class), crc32("specz:elasticc"), SNID])``), so
  ``elynx add-specz`` on a finished dataset gives what a new run would.

TiDES assumes every host that reaches its signal-to-noise limit gets a redshift and gives no
success curve for hosts; the default ``m50`` and ``tau`` here are elynx's choice (PR #134), from
4MOST reaching r = 22.5 galaxies in one hour and TiDES stacking visits.
"""

from __future__ import annotations

import gzip
import zlib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

#: Defaults of ``hosts.specz`` for ``model: tides``.
TIDES_DEFAULTS: dict = {
    "survey": "LSST",
    "bands": ["g", "r", "i", "z"],
    "nsigma": 5.0,
    "nbands": 3,
    "nnights": 2,
    "nrise_fall": 2,
    "faded_days": 50.0,
    "mag_max": 24.0,
    "m50": 23.5,
    "tau": 0.3,
    "dec_max": 5.0,
    "b_min": 15.0,
}

#: PHOTFLAG bit of a detection (as in ``simulate.PHOTFLAG_DETECT``).
_DETECT = 4096


def tides_settings(cfg: dict | None) -> dict:
    """``hosts.specz`` settings with the TiDES defaults filled in."""
    out = dict(TIDES_DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if k in TIDES_DEFAULTS})
    return out


def galactic_latitude(ra: np.ndarray, dec: np.ndarray) -> np.ndarray:
    """Galactic latitude in degrees of ICRS positions in degrees."""
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra=np.asarray(ra, float), dec=np.asarray(dec, float), unit="deg", frame="icrs")
    return np.asarray(c.galactic.b.deg)


def in_footprint(
    ra: np.ndarray, dec: np.ndarray, dec_max: float = 5.0, b_min: float = 15.0
) -> np.ndarray:
    """True where a position is in the 4MOST extragalactic footprint used here."""
    dec = np.asarray(dec, float)
    return (dec < dec_max) & (np.abs(galactic_latitude(ra, dec)) > b_min)


def host_success(mag_r: np.ndarray, m50: float = 23.5, tau: float = 0.3) -> np.ndarray:
    """Chance that a targeted host yields a redshift.

    The sigmoid of Frohmaier et al. 2025 (Eq. 2) with a maximum efficiency of 1.
    """
    x = np.clip((np.asarray(mag_r, float) - m50) / tau, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(x))


def tides_host_selected(phot: pd.DataFrame, settings: dict | None = None) -> bool:
    """Whether one object's light curve passes the TiDES-Hosts selection.

    Parameters
    ----------
    phot : pandas.DataFrame
        The object's photometry, with ``SURVEY``, ``BAND``, ``MJD``, ``FLUXCAL``, ``FLUXCALERR``
        and ``PHOTFLAG`` columns (any surveys; only ``settings["survey"]`` is used).
    settings : dict, optional
        ``hosts.specz`` settings; missing ones take :data:`TIDES_DEFAULTS`.

    Returns
    -------
    bool
        True when the object was detected well enough, rose and faded in enough bands, and
        then stayed undetected for ``faded_days`` while still observed.
    """
    s = tides_settings(settings)
    p = phot[(phot["SURVEY"] == s["survey"]) & phot["BAND"].isin(s["bands"])]
    if p.empty:
        return False
    mjd = p["MJD"].to_numpy(float)
    flux = p["FLUXCAL"].to_numpy(float)
    err = p["FLUXCALERR"].to_numpy(float)
    band = p["BAND"].to_numpy()
    det = (p["PHOTFLAG"].to_numpy(int) & _DETECT) > 0

    # 1. detected above nsigma in >= nbands bands over >= nnights nights
    sig = (err > 0) & (flux > s["nsigma"] * err)
    if len(set(band[sig])) < s["nbands"] or len(set(np.floor(mjd[sig]))) < s["nnights"]:
        return False

    # 2. brightened then faded: in a band, the brightest detection has a fainter one on each side
    n_rf = 0
    for b in set(band[det]):
        m = det & (band == b)
        order = np.argsort(mjd[m])
        f = flux[m][order]
        k = int(np.argmax(f))
        if 0 < k < len(f) - 1 and f[:k].min() < f[k] and f[k + 1 :].min() < f[k]:
            n_rf += 1
    if n_rf < s["nrise_fall"]:
        return False

    # 3. then undetected (in any of the survey's bands) for faded_days while it kept observing
    q = phot[phot["SURVEY"] == s["survey"]]
    q_mjd = q["MJD"].to_numpy(float)
    q_det = (q["PHOTFLAG"].to_numpy(int) & _DETECT) > 0
    return bool(q_mjd.max() - q_mjd[q_det].max() >= s["faded_days"])


# ----------------------------------------------------------------------------- elasticc (#135)
#: Defaults of ``hosts.specz`` for ``model: elasticc``.
ELASTICC_DEFAULTS: dict = {
    "ddf_by": "position",
    "ddf_radius": 1.75,
    "ddf_visits_per_day": 1.0,
    "spec_confirm": True,
    "class_factors": {},
}

#: Centres [deg] of LSST's deep-drilling fields: the median pointing of the visits labelled
#: ``ddf_<name>`` in the Rubin baseline v5.3.7 cadence (``target_name``).
LSST_DDF_CENTRES: dict[str, tuple[float, float]] = {
    "COSMOS": (150.1095, 2.2317),
    "ECDFS": (52.9855, -28.1136),
    "XMM-LSS": (35.5756, -4.8177),
    "ELAIS-S1": (9.4517, -44.0268),
    "EDFS_a": (59.3896, -49.1420),
    "EDFS_b": (63.1388, -47.7693),
}

#: ELAsTiCC's ``SEARCHEFF_SPEC_SCALE`` by broad class (CLASSID), from its public master run file
#: (LSSTDESC/elasticc ``survey_config/SIMGEN_MASTER_LSST_WFD.INPUT``). ILOT, CART and PISN use
#: ``SEARCHEFF_SPEC_FILE: ZERO`` there: never classified.
ELASTICC_SPEC_SCALE: dict[int, float] = {
    2222: 0.003,  # SN Ia
    2223: 0.008,  # SN Ib/c
    2224: 0.008,  # SN II
    2225: 0.008,  # SN Iax
    2226: 0.008,  # SN Ia-91bg
    2232: 1.0,  # kilonova
    2242: 0.008,  # SLSN
    2243: 0.2,  # TDE
    2244: 0.0,  # ILOT
    2245: 0.0,  # CART
    2246: 0.0,  # PISN
    # elynx-only broad classes (not in ELAsTiCC): elynx's choice, ELAsTiCC's usual value
    2230: 0.008,  # fast transients (FBOTs, GRB afterglows)
    2247: 0.008,  # SLSN-II (as ELAsTiCC's SLSN)
}

#: Factor for a CLASSID not in :data:`ELASTICC_SPEC_SCALE` (ELAsTiCC's most common value).
DEFAULT_SPEC_SCALE = 0.008

#: The PLAsTiCC efficiency files (``scripts/fetch_plasticc_searcheff.py``), in
#: ``$ELYNX_DATA_DIR/plasticc_searcheff``.
EFF_FILES: dict[str, str] = {
    "host_wfd": "LSST+4MOST_zHOST_WFD.TEXT.gz",
    "host_ddf": "LSST+4MOST_zHOST_DDF.TEXT.gz",
    "spec": "LSST_SPECEFF_DES+0.2mag.TEXT.gz",
}


def elasticc_settings(cfg: dict | None) -> dict:
    """``hosts.specz`` settings with the ``elasticc`` defaults filled in."""
    out = dict(ELASTICC_DEFAULTS)
    out.update({k: v for k, v in (cfg or {}).items() if k in ELASTICC_DEFAULTS})
    if out["ddf_by"] not in ("position", "visits"):
        raise ValueError(f"hosts.specz.ddf_by must be position or visits, not {out['ddf_by']!r}")
    return out


def read_eff_table(path: Path | str) -> tuple[np.ndarray, np.ndarray]:
    """Read an SNANA efficiency file with one variable (``HOSTEFF:`` or ``SPECEFF:`` rows).

    Parameters
    ----------
    path : Path or str
        A text file, gzipped or not.

    Returns
    -------
    x, eff : numpy.ndarray
        The variable (sorted, each value once) and the efficiency there.
    """
    path = Path(path)
    opener = gzip.open if path.suffix == ".gz" else open
    rows: dict[float, float] = {}
    with opener(path, "rt") as fh:
        for line in fh:
            line = line.split("#", 1)[0].strip()
            if line.startswith(("HOSTEFF:", "SPECEFF:")):
                xs, es = line.split(":", 1)[1].split()[:2]
                rows[float(xs)] = float(es)
    if not rows:
        raise ValueError(f"{path}: no HOSTEFF or SPECEFF rows")
    keys = sorted(rows)
    return np.array(keys), np.array([rows[k] for k in keys])


@lru_cache(maxsize=4)
def eff_tables(data_dir: str | None = None) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The three PLAsTiCC tables of :data:`EFF_FILES`, read once.

    Parameters
    ----------
    data_dir : str, optional
        Folder with the files (default: ``$ELYNX_DATA_DIR/plasticc_searcheff``).
    """
    if data_dir is None:
        from . import DATA_DIR

        folder = Path(DATA_DIR) / "plasticc_searcheff"
    else:
        folder = Path(data_dir)
    missing = [f for f in EFF_FILES.values() if not (folder / f).exists()]
    if missing:
        raise FileNotFoundError(
            f"hosts.specz.model elasticc needs {missing} in {folder}: run "
            "python scripts/fetch_plasticc_searcheff.py"
        )
    return {k: read_eff_table(folder / f) for k, f in EFF_FILES.items()}


def table_eff(table: tuple[np.ndarray, np.ndarray], x: np.ndarray) -> np.ndarray:
    """Efficiency at ``x``, linear between rows and flat past the ends (0 for NaN)."""
    xs, es = table
    x = np.asarray(x, float)
    out = np.interp(np.where(np.isfinite(x), x, xs[-1]), xs, es)
    out = np.where(np.isnan(x), 0.0, out)
    return np.where(np.isposinf(x), es[-1], np.where(np.isneginf(x), es[0], out))


def in_ddf_position(ra: np.ndarray, dec: np.ndarray, radius: float = 1.75) -> np.ndarray:
    """True within ``radius`` degrees of one of :data:`LSST_DDF_CENTRES`."""
    ra = np.radians(np.asarray(ra, float))
    dec = np.radians(np.asarray(dec, float))
    cos_r = np.cos(np.radians(radius))
    out = np.zeros(np.shape(ra), bool)
    for r0, d0 in LSST_DDF_CENTRES.values():
        r0, d0 = np.radians(r0), np.radians(d0)
        cos_sep = np.sin(dec) * np.sin(d0) + np.cos(dec) * np.cos(d0) * np.cos(ra - r0)
        out |= cos_sep >= cos_r
    return out


def lsst_visits_per_day(mjd: np.ndarray) -> float:
    """LSST visits per day over an object's LSST light curve (span at least one day)."""
    mjd = np.asarray(mjd, float)
    if len(mjd) == 0:
        return 0.0
    return float(len(mjd) / max(float(mjd.max() - mjd.min()), 1.0))


def peak_mag_from_grid(grid: pd.DataFrame | None, survey: str = "LSST", band: str = "i") -> float:
    """True peak AB magnitude in one band from an object's TRUEGRID rows (``inf`` if none).

    ``grid`` has ``SURVEY``, ``BAND`` and ``SIM_FLUXCAL_TRUE`` (an array per row, FLUXCAL with
    zero point 27.5), as in the TRUEGRID tables.
    """
    if grid is None or len(grid) == 0:
        return float("inf")
    g = grid[(grid["SURVEY"] == survey) & (grid["BAND"] == band)]
    if g.empty:
        return float("inf")
    f = np.concatenate([np.asarray(v, float).ravel() for v in g["SIM_FLUXCAL_TRUE"]])
    top = np.nanmax(f) if np.isfinite(f).any() else 0.0
    return float(27.5 - 2.5 * np.log10(top)) if top > 0 else float("inf")


def spec_confirm_factor(name: str, classid: int, class_cfg: dict | None, settings: dict) -> float:
    """A class's spectroscopic-classification factor (ELAsTiCC's ``SEARCHEFF_SPEC_SCALE``).

    First ``class_factors[name]`` in the run file, then ``spec_confirm_factor`` in the class file,
    then the broad group's value in :data:`ELASTICC_SPEC_SCALE`.
    """
    over = (settings.get("class_factors") or {}).get(name)
    if over is not None:
        return float(over)
    if class_cfg and class_cfg.get("spec_confirm_factor") is not None:
        return float(class_cfg["spec_confirm_factor"])
    return float(ELASTICC_SPEC_SCALE.get(int(classid), DEFAULT_SPEC_SCALE))


def elasticc_rng(seed: int, cname: str, snid: int | str) -> np.random.Generator:
    """An object's own random numbers for the ``elasticc`` spec-z draws."""
    return np.random.default_rng(
        np.random.SeedSequence(
            [int(seed), zlib.crc32(cname.encode()), zlib.crc32(b"specz:elasticc"), int(snid)]
        )
    )


def elasticc_draw(
    rng: np.random.Generator,
    z_true: float,
    has_host: bool,
    in_ddf: bool,
    peak_mag_i: float,
    factor: float,
    settings: dict,
    tables: dict,
) -> dict:
    """One object's ``elasticc`` spec-z outcome.

    Always draws, in this order: the classification number, the host number, then (only if
    there is a spectroscopic redshift and ``scatter`` or ``outlier_fraction`` is set) the
    measurement error, as the other models do.

    Returns
    -------
    dict
        ``confirmed`` (bool), ``host_specz`` (bool), ``z`` (the redshift that replaces
        the light-curve one, or None) and ``z_err``.
    """
    u_conf, u_host = rng.uniform(size=2)
    p_conf = float(table_eff(tables["spec"], np.array([peak_mag_i]))[0]) * factor
    confirmed = bool(settings["spec_confirm"]) and bool(u_conf < p_conf)
    p_host = float(table_eff(tables["host_ddf" if in_ddf else "host_wfd"], np.array([z_true]))[0])
    host_specz = bool(has_host) and bool(u_host < p_host)
    if not (confirmed or host_specz):
        return {"confirmed": False, "host_specz": False, "z": None, "z_err": None}
    zspec, zerr = float(z_true), 1e-4
    scat = float(settings.get("scatter") or 0.0)
    fout = float(settings.get("outlier_fraction") or 0.0)
    if scat:
        zerr = scat * (1 + zspec)
        zspec = zspec + rng.normal(0.0, zerr)
    if fout and rng.uniform() < fout:
        zspec = rng.uniform(0.0, 2.0 * zspec + 0.1)
    return {
        "confirmed": confirmed,
        "host_specz": host_specz,
        "z": max(zspec, 1e-4),
        "z_err": zerr,
    }


# ----------------------------------------------------------------------------- add-specz
#: HEAD columns ``elynx add-specz`` writes (the others it may change are the redshift columns).
ADD_SPECZ_COLUMNS = ("SIM_PEAKMAG_LSST_i", "SIM_LSST_DDF", "SIM_SPEC_CONFIRMED")
REDSHIFT_COLUMNS = (
    "REDSHIFT_HELIO",
    "REDSHIFT_HELIO_ERR",
    "REDSHIFT_FINAL",
    "REDSHIFT_FINAL_ERR",
    "HOSTGAL_SPECZ",
    "HOSTGAL_SPECZ_ERR",
    "REDSHIFT_FINAL_SOURCE",
)


def _spectrum_sets_redshift(meta: dict) -> bool:
    """Whether a classifiable 4MOST spectrum set the redshift in this dataset (``SPEC_Z``)."""
    added = meta.get("spectra") or []
    if added:
        return bool(added[-1].get("set_redshift"))
    sp = (meta.get("config") or {}).get("spectra")
    return sp is not None and bool((sp or {}).get("specz", True))


def specz_for_chunk(ctx: dict, model_dir: Path, stem: str) -> dict:
    """Redraw the ``elasticc`` spec-zs of one chunk of an existing dataset and rewrite its HEAD.

    Returns
    -------
    dict
        ``n``, ``confirmed``, ``host_specz``, ``ddf`` and ``head`` (the new HEAD table).
    """
    from .augment import light_redshift
    from .hostsed import _rewrite_head_fits, _rewrite_head_parquet
    from .io import chunk_format, read_chunk

    s, tables = ctx["settings"], ctx["tables"]
    pq_dir = Path(model_dir) / "parquet"
    fmt = chunk_format(model_dir, stem)
    if fmt in ("both", "parquet"):
        head = pd.read_parquet(pq_dir / f"{stem}_HEAD.parquet")
        grid_file = pq_dir / f"{stem}_TRUEGRID.parquet"
        if not grid_file.exists():
            raise FileNotFoundError(f"{grid_file} is missing: elasticc needs the noiseless curves")
        grid = pd.read_parquet(
            grid_file,
            columns=["SNID", "SURVEY", "BAND", "SIM_FLUXCAL_TRUE"],
            filters=[("SURVEY", "==", "LSST"), ("BAND", "==", "i")],
        )
        phot = (
            pd.read_parquet(
                pq_dir / f"{stem}_PHOT.parquet",
                columns=["SNID", "SURVEY", "MJD"],
                filters=[("SURVEY", "==", "LSST")],
            )
            if s["ddf_by"] == "visits"
            else None
        )
    else:
        ch = read_chunk(model_dir, stem)
        if ch.get("grid") is None:
            raise FileNotFoundError(f"{stem}: elasticc needs the noiseless curves (TRUEGRID)")
        head, grid, phot = ch["head"], ch["grid"], ch["phot"]
    grids = dict(tuple(grid.groupby(grid["SNID"].astype(str), sort=False)))
    mjds = (
        {
            str(k): g["MJD"].to_numpy(float)
            for k, g in phot[phot["SURVEY"] == "LSST"].groupby("SNID")
        }
        if phot is not None
        else {}
    )
    z_true = light_redshift(head)
    ddf_pos = in_ddf_position(
        head["RA"].to_numpy(float), head["DEC"].to_numpy(float), float(s["ddf_radius"])
    )
    rows = []
    for i, h in enumerate(head.to_dict("records")):
        snid = str(h["SNID"])
        pk = peak_mag_from_grid(grids.get(snid))
        if s["ddf_by"] == "position":
            in_ddf = bool(ddf_pos[i])
        else:
            m = mjds.get(snid, np.zeros(0))
            in_ddf = lsst_visits_per_day(m) >= float(s["ddf_visits_per_day"])
        mag_r = float(h.get("HOSTGAL_MAG_r", -9))
        out = elasticc_draw(
            elasticc_rng(ctx["seed"], ctx["cname"], snid),
            float(z_true[i]),
            0 < mag_r < 90,
            in_ddf,
            pk,
            ctx["factor"],
            s,
            tables,
        )
        new: dict[str, object] = {"SIM_PEAKMAG_LSST_i": pk, "SIM_LSST_DDF": int(in_ddf)}
        new["SIM_SPEC_CONFIRMED"] = int(out["confirmed"])
        has_sn_spec = ctx["spectrum_z"] and float(h.get("SPEC_Z", -9)) > 0
        if out["z"] is not None:
            z, err = out["z"], out["z_err"]
            source = "specz_confirmed" if out["confirmed"] else "specz"
        elif has_sn_spec:
            z, err, source = float(h["SPEC_Z"]), float(h["SPEC_Z_ERR"]), "specz_sn"
        else:
            z, err = float(h["HOSTGAL_PHOTOZ"]), float(h["HOSTGAL_PHOTOZ_ERR"])
            source = "photoz" if z >= 0 else "none"
        new["REDSHIFT_HELIO"] = new["REDSHIFT_FINAL"] = z
        new["REDSHIFT_HELIO_ERR"] = new["REDSHIFT_FINAL_ERR"] = err
        new["HOSTGAL_SPECZ"] = out["z"] if out["host_specz"] else -9.0
        new["HOSTGAL_SPECZ_ERR"] = out["z_err"] if out["host_specz"] else -9.0
        if "REDSHIFT_FINAL_SOURCE" in head:
            new["REDSHIFT_FINAL_SOURCE"] = source
        rows.append(new)
    out_df = pd.DataFrame(rows)
    for c in out_df.columns:  # keep each column's stored type
        if c in head and c != "REDSHIFT_FINAL_SOURCE":
            out_df[c] = out_df[c].astype(head[c].dtype)
    if fmt in ("both", "parquet"):
        _rewrite_head_parquet(pq_dir / f"{stem}_HEAD.parquet", out_df)
    if fmt in ("both", "fits"):
        _rewrite_head_fits(Path(model_dir) / f"{stem}_HEAD.FITS.gz", out_df)
    full = pd.concat([head.drop(columns=list(out_df.columns), errors="ignore"), out_df], axis=1)
    return {
        "n": len(out_df),
        "confirmed": int(out_df["SIM_SPEC_CONFIRMED"].sum()),
        "host_specz": int((out_df["HOSTGAL_SPECZ"] > 0).sum()),
        "ddf": int(out_df["SIM_LSST_DDF"].sum()),
        "head": full,
    }


def add_specz(
    dataset: Path | str,
    settings: dict | None = None,
    classes: list[str] | None = None,
    log=print,
) -> dict:
    """Give an existing dataset ELAsTiCC-like spectroscopic redshifts (``model: elasticc``).

    Redraws which hosts get a spec-z and which transients are classified from a spectrum, as a
    new run with ``hosts.specz.model: elasticc`` would: the same random numbers (from the
    dataset's run seed), the true i-band peak from the stored noiseless curves. Rewrites the
    redshift columns and adds :data:`ADD_SPECZ_COLUMNS` to every HEAD file and the DUMP. Light
    curves and other values are unchanged. Running it again gives the same values.

    Parameters
    ----------
    dataset : Path or str
        Dataset folder (holds ``A_DATASET.json``).
    settings : dict, optional
        ``hosts.specz`` settings (``model`` is set to elasticc); missing ones come from the
        dataset's own ``hosts.specz`` and then :data:`ELASTICC_DEFAULTS`.
    classes : list of str, optional
        Only these classes.
    log : callable

    Returns
    -------
    dict
        Counts per class and timing.
    """
    import datetime
    import json
    import time

    from . import recipe, runs
    from .config import load_class_config
    from .io import chunk_stems, write_dump

    t0 = time.time()
    ddir = Path(dataset)
    meta_file = ddir / "A_DATASET.json"
    if not meta_file.exists():
        raise FileNotFoundError(f"{ddir} is not an elynx dataset (no A_DATASET.json)")
    meta = json.loads(meta_file.read_text())
    run_cfg = meta.get("config") or meta["fingerprint"]
    own = dict(((run_cfg.get("hosts") or {}).get("specz")) or {})
    if own.get("model", "simple") != "elasticc":  # other models' settings don't apply
        own = {k: v for k, v in own.items() if k in ("scatter", "outlier_fraction")}
    user = dict(settings or {})
    merged = {**own, **user, "model": "elasticc"}
    s = {**merged, **elasticc_settings(merged)}
    tables = eff_tables()
    seed = int(run_cfg.get("seed", 0))
    prefix = meta["genversion"]
    mdirs = [
        p
        for p in sorted(ddir.iterdir())
        if p.is_dir()
        and p.name.startswith(prefix + "_")
        and (not classes or p.name[len(prefix) + 1 :] in classes)
    ]
    done: dict = {}
    totals = {"n": 0, "confirmed": 0, "host_specz": 0, "ddf": 0}
    for i_class, mdir in enumerate(mdirs, 1):
        cname = mdir.name[len(prefix) + 1 :]
        runs.step(cname, i_class, len(mdirs))
        stems = chunk_stems(mdir)
        if not stems:
            continue
        ccfg = load_class_config(cname)
        ctx = {
            "settings": s,
            "tables": tables,
            "seed": seed,
            "cname": cname,
            "factor": spec_confirm_factor(cname, ccfg.get("classid", -9), ccfg, s),
            "spectrum_z": _spectrum_sets_redshift(meta),
        }
        res = [specz_for_chunk(ctx, mdir, st) for st in stems]
        hdf = pd.concat([r["head"] for r in res], ignore_index=True)
        write_dump(
            hdf.drop(columns=["PTROBS_MIN", "PTROBS_MAX"], errors="ignore"), mdir, mdir.name
        )
        c = {k: sum(r[k] for r in res) for k in totals}
        for k in totals:
            totals[k] += c[k]
        done[cname] = c
        log(
            f"  {cname}: {c['n']} objects, {c['confirmed']} classified from a spectrum, "
            f"{c['host_specz']} host spec-z, {c['ddf']} in deep fields"
        )
    made = datetime.datetime.now().isoformat(timespec="seconds")
    summary = {
        "made": made,
        "model": "elasticc",
        "settings": {k: v for k, v in s.items()},
        "seed": seed,
        **totals,
        "classes": done,
        "seconds": round(time.time() - t0, 1),
    }
    meta.setdefault("specz", []).append(summary)
    meta_file.write_text(json.dumps(meta, indent=1, default=str))
    with open(ddir / "A_HISTORY.TXT", "a") as fh:
        fh.write(
            f"{made} add-specz: elasticc spec-z for {totals['n']} objects "
            f"({totals['confirmed']} classified from a spectrum, {totals['host_specz']} host "
            f"spec-z)\n"
        )
    recipe.record_done(
        ddir,
        "specz",
        {"classes": classes, "specz": user},
        made={k: v["n"] for k, v in done.items()},
        log=log,
    )
    return summary
