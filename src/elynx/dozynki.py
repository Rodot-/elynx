"""Export simulated objects to a database that the dozynki vetting tool can open.

`dozynki <https://github.com/jkarcheski/dozynki>`_ shows transients from the LSST and ZTF alert
brokers. It keeps what it fetched about each object in one SQLite file (``dozynki.sqlite``): a
``queue`` row per object and a ``cache`` of each broker's answer. dozynki only asks a broker when
the cache has no entry, so a file with every entry filled lets it show simulated objects
**without contacting any broker**.

What each cache entry holds (written for dozynki commit ``f36c449``, its ``master`` in December
2026; :data:`DOZYNKI_COMMIT`):

- ``antares``: the light curve. LSST detections (S/N >= 5) as LSST alerts, and ZTF detections
  plus ZTF non-detections (upper limits), in dozynki's point format. LSST has no non-detection
  alerts, so LSST points below S/N 5 are left out, as in the real alert stream. Other surveys are
  left out (dozynki only knows LSST and ZTF). Real/bogus scores are 1.0.
- ``thumbs`` (inside ``antares``): cutouts for every LSST detection, made from the simulated LSST
  host image: *template* (the host with sky noise), *science* (template plus the transient as a
  point source with its measured flux, and new sky noise) and *difference*. ZTF points get none.
- ``alerce`` and ``fink``: the **true class** as classifier scores of 1.0: the class's broad
  class (SN-like, Fast or Long, as Fink's CATS names them) and its elynx class name.
- ``xmatch``: the true host galaxy as the single Legacy-Survey-like host candidate (position,
  magnitudes, distance in DLR units, photo-z or spec-z); every other catalog empty.
- ``archival``, ``babamul``, ``skybot``, ``antares_catalogs``: empty, as dozynki shows when
  nothing is there.

Things dozynki looks up only when someone clicks (the "refresh" button, TNS, YSE PZ and Lasair
with a login, the Aladin sky view) still go to the real services, at the simulated position.
"""

from __future__ import annotations

import base64
import io
import json
import math
import sqlite3
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

DOZYNKI_COMMIT = "f36c449"
FLUXCAL_NJY = 10 ** (0.4 * (31.4 - 27.5))  # one FLUXCAL unit in nJy (36.31)
NJY_ZP = 31.4
DETECTED = 4096  # PHOTFLAG bit: S/N >= 5
BROAD = {"222": "SN-like", "223": "Fast", "224": "Long"}

# dozynki's queue and cache tables at DOZYNKI_COMMIT (db.py SCHEMA plus its MIGRATIONS columns);
# dozynki creates its other tables itself when it opens the file.
SCHEMA = """
CREATE TABLE IF NOT EXISTS queue (
    object_id      TEXT PRIMARY KEY,
    antares_locus  TEXT,
    ra             REAL,
    dec            REAL,
    source         TEXT NOT NULL,
    source_params  TEXT,
    added_at       TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'pending',
    n_det          INTEGER,
    first_mjd      REAL,
    last_mjd       REAL,
    screen         TEXT,
    screen_result  TEXT,
    screened_at    TEXT
);
CREATE TABLE IF NOT EXISTS cache (
    object_id   TEXT NOT NULL,
    kind        TEXT NOT NULL,
    fetched_at  TEXT NOT NULL,
    payload     TEXT NOT NULL,
    PRIMARY KEY (object_id, kind)
);
"""


def broad_class(classid: int) -> str:
    """Broad class of an ELAsTiCC-style class id (2222 -> "SN-like"); "Other" if unknown."""
    return BROAD.get(str(int(classid))[:3], "Other")


def _mag(flux_njy: float | None) -> float | None:
    return -2.5 * math.log10(flux_njy) + NJY_ZP if flux_njy and flux_njy > 0 else None


def _num(v: Any) -> Any:
    """Plain Python numbers for JSON (None for NaN and the -9/99 fill values)."""
    if v is None:
        return None
    v = float(v)
    return None if not math.isfinite(v) or v in (-9.0, -99.0, 99.0, 999.0) else v


def _points(head: pd.Series, phot: pd.DataFrame) -> list[dict]:
    """Light-curve points for one object, in the shape dozynki's antares._normalize gives."""
    snid, ra, dec = str(head["SNID"]), float(head["RA"]), float(head["DEC"])
    out = []
    cols = zip(
        phot["MJD"].to_numpy(np.float64),
        phot["FLUXCAL"].to_numpy(np.float64) * FLUXCAL_NJY,
        phot["FLUXCALERR"].to_numpy(np.float64) * FLUXCAL_NJY,
        phot["PHOTFLAG"].to_numpy(np.int64) & DETECTED > 0,
        phot["SURVEY"].astype(str).to_numpy(),
        phot["BAND"].astype(str).to_numpy(),
        strict=True,
    )
    for i, (mjd_, flux_, err_, det, survey, band) in enumerate(cols):
        mjd, flux, err = float(mjd_), float(flux_), float(err_)
        lim = _mag(5 * err)
        if survey == "LSST":
            if not det:
                continue  # LSST alerts exist only for detections
            out.append(
                {
                    "alert_id": f"elynx:{snid}:lsst:{i}",
                    "mjd": mjd,
                    "survey": "lsst",
                    "kind": "detection",
                    "band": band,
                    "diff_flux": flux,
                    "diff_flux_err": err,
                    "mag": _mag(flux),
                    "mag_err": 1.0857 * err / flux if flux > 0 else None,
                    "lim_mag": lim,
                    "sci_mag": None,
                    "sci_mag_err": None,
                    "snr": flux / err if err else None,
                    "ra": ra,
                    "dec": dec,
                    "pos_err_arcsec": None,
                    "is_negative": flux < 0,
                    "pixel_flags": [],
                    "ss_object_id": None,
                    "dipole_chi2": None,
                    "trail_length": None,
                    "reliability": 1.0,
                }
            )
        elif survey == "ZTF":
            if not det:
                out.append(
                    {
                        "alert_id": None,
                        "mjd": mjd,
                        "survey": "ztf",
                        "kind": "upper_limit",
                        "band": band,
                        "lim_mag": lim,
                    }
                )
                continue
            out.append(
                {
                    "alert_id": f"elynx:{snid}:ztf:{i}",
                    "mjd": mjd,
                    "survey": "ztf",
                    "kind": "detection",
                    "band": band,
                    "diff_flux": flux,
                    "diff_flux_err": err,
                    "mag": _mag(flux) if flux > 0 else None,
                    "mag_err": 1.0857 * err / abs(flux) if flux else None,
                    "lim_mag": lim,
                    "sci_mag": None,
                    "is_negative": flux < 0,
                    "ra": ra,
                    "dec": dec,
                    "ss_name": None,
                    "ss_dist_arcsec": None,
                    # the host as ZTF's nearest reference-image source, so that dozynki
                    # can add host and difference flux
                    "distnr": _num(head.get("HOSTGAL_SNSEP")),
                    "magnr": _num(head.get(f"HOSTGAL_MAG_{band}")),
                    "rb": 1.0,
                    "drb": 1.0,
                    "sgscore1": None,
                    "distpsnr1": None,
                }
            )
    return out


def _host_candidate(head: pd.Series) -> list[dict]:
    """The true host as one Legacy-Survey-like row (crossmatch.legacy_survey's shape)."""
    hra, hdec = _num(head.get("HOSTGAL_RA")), _num(head.get("HOSTGAL_DEC"))
    if hra is None or hdec is None:
        return []
    ra0, dec0 = float(head["RA"]), float(head["DEC"])
    d_east = (hra - ra0) * math.cos(math.radians(dec0)) * 3600
    d_north = (hdec - dec0) * 3600
    sep = math.hypot(d_east, d_north)
    ddlr = _num(head.get("HOSTGAL_DDLR"))
    dlr = sep / ddlr if ddlr else None
    specz = _num(head.get("HOSTGAL_SPECZ"))
    photz, photz_err = _num(head.get("HOSTGAL_PHOTOZ")), _num(head.get("HOSTGAL_PHOTOZ_ERR"))
    row = {
        "ls_id": int(_num(head.get("HOSTGAL_OBJID")) or 0),
        "ra": hra,
        "dec": hdec,
        "type": "EXP",
        **{f"mag_{b}": _num(head.get(f"HOSTGAL_MAG_{b}")) for b in "grz"},
        "shape_r": dlr,
        "shape_e1": 0.0,
        "shape_e2": 0.0,
        "z_phot_median": photz,
        "z_phot_l68": photz - photz_err if photz is not None and photz_err else None,
        "z_phot_u68": photz + photz_err if photz is not None and photz_err else None,
        "z_spec": specz if specz is not None and specz > 0 else None,
        "sep": sep,
        "d_east": d_east,
        "d_north": d_north,
        # round galaxy with the half-light radius set so that the stored DDLR comes out
        "a": dlr,
        "b": dlr,
        "pa_deg": 0.0,
        "dlr": dlr,
        "d_dlr": ddlr,
    }
    return [row]


def _galactic(ra: float, dec: float) -> dict:
    from astropy import units as u
    from astropy.coordinates import SkyCoord

    c = SkyCoord(ra * u.deg, dec * u.deg)
    return {
        "gal_l": float(c.galactic.l.deg),
        "gal_b": float(c.galactic.b.deg),
        "ecl_lat": float(c.barycentrictrueecliptic.lat.deg),
    }


def _png(img: np.ndarray, lo: float, hi: float) -> str:
    """A grey PNG data URI (asinh stretch between lo and hi)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scale = max(hi - lo, 1e-9)
    x = np.arcsinh(np.clip((img - lo) / scale, 0, None) * 10) / np.arcsinh(10)
    buf = io.BytesIO()
    plt.imsave(buf, np.clip(x, 0, 1), cmap="gray", vmin=0, vmax=1, format="png", origin="upper")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


class _Cutouts:
    """Cutouts from the simulated LSST host images (elynx_data.HostImages)."""

    def __init__(self, dataset: Path, pixels: int, seed: int):
        from elynx_data.host_images import HostImages
        from elynx_data.surveycard import SurveyCard

        self.images = HostImages(dataset)
        self.card = SurveyCard.load("LSST")
        self.pixels = pixels
        self.rng = np.random.default_rng(seed)

    def for_object(self, snid: str, points: list[dict]) -> dict:
        lsst = [p for p in points if p["survey"] == "lsst" and p["kind"] == "detection"]
        if not lsst:
            return {}
        rows = self.images.rows([snid])
        if rows[0] < 0:
            return {}
        out = self.images.draw(rows, self.card, pixels=self.pixels, noise=False)
        bands = list(out["bands"])
        clean = out["noiseless"][0].numpy().astype(np.float64)
        sigma = out["noise_sigma"].numpy().astype(np.float64)
        cx, cy = (float(v) for v in out["object_pixel"][0])
        yy, xx = np.mgrid[: self.pixels, : self.pixels]
        thumbs = {}
        templates = {
            b: clean[k] + self.rng.normal(0, sigma[k], clean[k].shape) for k, b in enumerate(bands)
        }
        for p in lsst:
            k = bands.index(p["band"])
            fwhm = self.card.band_value(p["band"], "psf_fwhm_arcsec") or 0.8
            pix = self.card.band_value(p["band"], "pixel_scale_arcsec") or 0.2
            s = fwhm / 2.3548 / pix
            psf = np.exp(-((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * s * s))
            psf /= psf.sum()
            sci = clean[k] + p["diff_flux"] * psf + self.rng.normal(0, sigma[k], clean[k].shape)
            tmpl = templates[p["band"]]
            lo = float(np.percentile(tmpl, 5))
            hi = float(max(np.percentile(sci, 99.8), lo + 5 * sigma[k]))
            diff = sci - tmpl
            dlo = -5 * sigma[k] * math.sqrt(2)
            dhi = float(max(diff.max(), 5 * sigma[k]))
            thumbs[p["alert_id"]] = {
                "science": _png(sci, lo, hi),
                "template": _png(tmpl, lo, hi),
                "difference": _png(diff, dlo, dhi),
            }
        for p in points:  # no cutouts for ZTF: an empty entry stops dozynki asking ANTARES
            if p["survey"] == "ztf" and p.get("alert_id"):
                thumbs[p["alert_id"]] = {}
        return thumbs


def _genversion(dataset: Path) -> str:
    meta = dataset / "A_DATASET.json"
    return json.loads(meta.read_text())["genversion"] if meta.exists() else dataset.name


def _model_dirs(dataset: Path) -> dict[str, Path]:
    gen = _genversion(dataset)
    return {
        d.name[len(gen) + 1 :]: d
        for d in sorted(dataset.glob(f"{gen}_*"))
        if (d / "parquet").is_dir()
    }


def _read(folder: Path, table: str, snids: list[str] | None = None, columns=None) -> pd.DataFrame:
    filters = [("SNID", "in", snids)] if snids is not None else None
    parts = [
        pq.read_table(f, columns=columns, filters=filters).to_pandas()
        for f in sorted((folder / "parquet").glob(f"*_{table}.parquet"))
    ]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def export_dozynki(
    dataset: str | Path,
    out: str | Path,
    n_per_class: int = 5,
    classes: Iterable[str] | None = None,
    seed: int = 0,
    min_lsst_detections: int = 1,
    cutouts: bool = True,
    pixels: int = 63,
    overwrite: bool = False,
    log: Callable[[str], None] = print,
) -> dict:
    """Write a dozynki database (``OUT/dozynki.sqlite``) with some simulated objects.

    Parameters
    ----------
    dataset : str or Path
        Dataset folder (Parquet files are read).
    out : str or Path
        Folder for ``dozynki.sqlite``; point dozynki at it with ``DOZYNKI_DATA_DIR=OUT``.
    n_per_class : int, default 5
        Objects per class, chosen at random with ``seed`` among those LSST detected.
    classes : list of str, optional
        Classes to include (default: all).
    seed : int, default 0
    min_lsst_detections : int, default 1
        Leave out objects with fewer LSST detections (dozynki is built around LSST alerts).
    cutouts : bool, default True
        Make cutouts from the simulated LSST host images (needs elynx_data and the dataset's
        ``HOSTIMG``); without them dozynki shows "No cutouts available".
    pixels : int, default 63
        Cutout size (ANTARES's are 63 pixels).
    overwrite : bool, default False
        Replace an existing ``dozynki.sqlite``. An existing file is never changed otherwise.
    log : callable

    Returns
    -------
    dict
        ``path`` of the file, and ``n_objects`` per class.
    """
    from elynx import __version__

    dataset, out = Path(dataset), Path(out)
    path = out / "dozynki.sqlite"
    if path.exists() and not overwrite:
        raise FileExistsError(f"{path} exists; use --overwrite (overwrite=True) to replace it")
    dirs = _model_dirs(dataset) if dataset.is_dir() else {}
    if not dirs:
        raise ValueError(f"{dataset} is not a dataset folder with Parquet files")
    wanted = list(classes) if classes else list(dirs)
    missing = [c for c in wanted if c not in dirs]
    if missing:
        raise ValueError(f"classes not in {dataset.name}: {missing}")
    has_images = (dataset / "HOSTIMG").is_dir()
    cut = _Cutouts(dataset, pixels, seed) if cutouts and has_images else None
    if cutouts and not has_images:
        log("no HOSTIMG folder: writing no cutouts")

    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "dozynki.sqlite.tmp"
    tmp.unlink(missing_ok=True)
    conn = sqlite3.connect(tmp)
    conn.executescript(SCHEMA)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    name = _genversion(dataset)
    counts: dict[str, int] = {}
    for k, model in enumerate(wanted):
        heads = _read(dirs[model], "HEAD")
        if "NDET_LSST" in heads:
            heads = heads[heads["NDET_LSST"] >= min_lsst_detections]
        if heads.empty:
            counts[model] = 0
            continue
        rng = np.random.default_rng([seed, k])
        pick = np.sort(rng.choice(len(heads), min(n_per_class, len(heads)), replace=False))
        heads = heads.iloc[pick]
        snids = heads["SNID"].astype(str).tolist()
        phot = _read(
            dirs[model],
            "PHOT",
            snids,
            ["SNID", "MJD", "BAND", "SURVEY", "PHOTFLAG", "FLUXCAL", "FLUXCALERR"],
        )
        phot = phot[phot["SURVEY"].isin(["LSST", "ZTF"])]
        for _, h in heads.iterrows():
            snid = str(h["SNID"])
            points = _points(h, phot[phot["SNID"].astype(str) == snid].sort_values("MJD"))
            dets = [p for p in points if p["kind"] == "detection"]
            ra, dec = float(h["RA"]), float(h["DEC"])
            broad = broad_class(int(h["SIM_CLASSID"]))
            lsst_ids = [p["alert_id"] for p in dets if p["survey"] == "lsst"]
            antares = {
                "locus_id": f"elynx_{snid}",
                "ra": ra,
                "dec": dec,
                "survey": {"lsst": {"dia_object_id": [snid]}},
                "ztf_object_id": None,
                "tags": [],
                "catalogs": [],
                "catalog_matches": [],
                "num_alerts": len(dets),
                "points": points,
                "lsst_details": {
                    a: {
                        "extendedness": 0.0,
                        "is_dipole": False,
                        "glint_trail": False,
                        "psf_chi2_red": 1.0,
                        "size_ratio": 1.0,
                        "measurement_flagged": False,
                        "template_flux": None,
                        "template_flux_err": None,
                    }
                    for a in lsst_ids
                },
                "thumbs": cut.for_object(snid, points) if cut else {},
                "from": f"elynx {__version__} ({name})",
            }
            truth: dict[str, Any] = {"version": __version__, "top": None, "probs": {}}
            alerce = {
                "lsst": {
                    "elynx_broad_class": truth | {"top": broad, "probs": {broad: 1.0}},
                    "elynx_class": truth | {"top": model, "probs": {model: 1.0}},
                },
                "ztf": None,
                "errors": {},
            }
            fink_alerts = [
                {
                    "mjd": p["mjd"],
                    "cats_class": broad,
                    "cats_score": 1.0,
                    "snn_sn_vs_others": 1.0 if broad == "SN-like" else 0.0,
                    "early_snia": 1.0 if int(h["SIM_CLASSID"]) == 2222 else 0.0,
                    "hostless_science": None,
                    "hostless_template": None,
                }
                for p in dets
                if p["survey"] == "lsst"
            ]
            fink = {
                "lsst": {"alerts": fink_alerts, "latest": fink_alerts[-1]}
                if fink_alerts
                else None,
                "errors": {} if fink_alerts else {"lsst": "not in Fink"},
            }
            hosts = _host_candidate(h)
            xmatch = {
                "ra": ra,
                "dec": dec,
                "radius_arcsec": 10.0,
                "context": _galactic(ra, dec),
                "errors": {},
                "legacy_survey": hosts,
                "gaia": [],
                "ps1": [],
                "milliquas": [],
                "simbad": [],
                "ned": [],
                "ztf": [],
                "host_candidates": hosts,
            }
            mjds = [p["mjd"] for p in dets]
            entries = {
                "antares": antares,
                "alerce": alerce,
                "fink": fink,
                "xmatch": xmatch,
                "archival": {"points": [], "errors": {}},
                "babamul": {"enabled": False},
                "antares_catalogs": {},
                "skybot": {
                    "epochs": {"first": min(mjds, default=None), "last": max(mjds, default=None)},
                    "errors": {},
                    "first": [],
                    "last": [],
                },
            }
            params = {
                "dataset": name,
                "class": model,
                "classid": int(h["SIM_CLASSID"]),
                "seed": seed,
                "elynx": __version__,
                "dozynki_commit": DOZYNKI_COMMIT,
            }
            conn.execute(
                "INSERT INTO queue (object_id, antares_locus, ra, dec, source, source_params, "
                "added_at, status, n_det, first_mjd, last_mjd) "
                "VALUES (?, ?, ?, ?, 'elynx', ?, ?, 'pending', ?, ?, ?)",
                (
                    snid,
                    antares["locus_id"],
                    ra,
                    dec,
                    json.dumps(params),
                    now,
                    len(dets),
                    min(mjds, default=None),
                    max(mjds, default=None),
                ),
            )
            conn.executemany(
                "INSERT INTO cache (object_id, kind, fetched_at, payload) VALUES (?, ?, ?, ?)",
                [(snid, kind, now, json.dumps(data)) for kind, data in entries.items()],
            )
        counts[model] = len(heads)
        log(f"  {model}: {len(heads)} objects")
    conn.commit()
    conn.close()
    tmp.replace(path)
    log(f"wrote {sum(counts.values())} objects to {path}")
    return {"path": path, "n_objects": counts}
