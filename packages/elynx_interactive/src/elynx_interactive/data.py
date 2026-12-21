"""Data-access layer: the only code in the dashboard that reads datasets.

Everything is read on demand: HEAD columns when a plot needs them, one object's light curves,
spectra and images when its panel opens. Nothing reads a whole dataset into memory. Classes,
surveys, bands and columns all come from the dataset itself (nothing is hard-coded), so new
classes, surveys and output columns appear without changes here.
"""

from __future__ import annotations

import json
import math
import os
import threading
from collections import OrderedDict
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from .bench import is_benchmark_folder
from .viewdata import View, column_fillers

#: Optional parts a dataset may have, and the command that adds each.
PARTS = {
    "spectra": ("*/parquet/*_SPEC.parquet", "elynx add-spectra -d {path}"),
    "host_spectra": ("*/parquet/*_HOSTSED.parquet", "elynx add-host-seds -d {path}"),
    "truth_grid": ("*/parquet/*_TRUEGRID.parquet", "set `truegrid` in the run file"),
    "host_images": ("HOSTIMG/objects.parquet", "elynx add-host-images -d {path}"),
    "made_up_surveys": (
        "A_SURVEYS/*.yaml",
        "elynx make-surveys --n 40 --seed 1, then "
        "elynx add-survey -d {path} -s madeup/A/MUA001 ...",
    ),
    "recipe": ("A_RECIPE.yaml", "made by elynx 0.4 or later"),
}

#: Labels and units of well-known HEAD columns (others are shown with their own name).
COLUMN_INFO: dict[str, tuple[str, str]] = {
    "RA": ("Right ascension", "deg"),
    "DEC": ("Declination", "deg"),
    "REDSHIFT_FINAL": ("Redshift (as reported)", ""),
    "REDSHIFT_HELIO": ("Redshift (heliocentric)", ""),
    "SIM_REDSHIFT_CMB": ("True redshift (CMB frame)", ""),
    "SIM_PEAKMJD": ("Peak date", "MJD"),
    "SIM_MWEBV": ("Milky Way E(B-V)", "mag"),
    "MWEBV": ("Milky Way E(B-V)", "mag"),
    "SIM_DLMU": ("Distance modulus", "mag"),
    "NOBS": ("Observations", ""),
    "HOSTGAL_LOGMASS": ("Host stellar mass", "log10 Msun"),
    "HOSTGAL_LOGSFR": ("Host star-formation rate", "log10 Msun/yr"),
    "HOSTGAL_PHOTOZ": ("Host photo-z", ""),
    "HOSTGAL_SPECZ": ("Host spec-z", ""),
    "HOSTGAL_SNSEP": ("Separation from host", "arcsec"),
    "SIM_peak_absmag_B": ("Peak absolute magnitude (B)", "mag"),
}

FLUX_ZP = 27.5  # FLUXCAL zero point
#: Text columns get at most this many colours (the rest is "Other"), in a fixed order by count.
MAX_CATEGORIES = 8


def broad_groups() -> dict[str, str]:
    """Model -> broad class, from elynx_data's class map (empty if it can't be read)."""
    try:
        from elynx_data.benchmarks.classes import BenchClassMap

        return dict(BenchClassMap.load(None).group_of("elynx"))
    except Exception:  # the map is optional; without it GROUP is the model name
        return {}


def is_dataset(path: Path) -> bool:
    """Whether a folder looks like an elynx dataset (``A_DATASET.json`` or model folders)."""
    if not path.is_dir():
        return False
    if (path / "A_DATASET.json").exists():
        return True
    try:
        return any((d / "parquet").is_dir() for d in path.iterdir() if d.is_dir())
    except OSError:
        return False


def browse(path: str | None) -> dict:
    """The sub-folders of a folder, for the folder picker.

    Parameters
    ----------
    path : str, optional
        Default: ``$ELYNX_OUTPUT_DIR``, else the home folder.

    Returns
    -------
    dict
        ``path``, ``parent``, ``is_dataset``, ``is_benchmark`` and ``folders`` (name, path,
        is_dataset, is_benchmark), sorted with datasets and benchmark folders first.
    """
    start = path or os.environ.get("ELYNX_OUTPUT_DIR") or str(Path.home())
    p = Path(start).expanduser().resolve()
    if not p.is_dir():
        raise FileNotFoundError(f"{p} is not a folder")
    out: list[dict[str, Any]] = []
    try:
        entries = sorted(p.iterdir(), key=lambda d: d.name.lower())
    except PermissionError:
        entries = []
    for d in entries:
        if d.name.startswith(".") or not d.is_dir():
            continue
        out.append(
            {
                "name": d.name,
                "path": str(d),
                "is_dataset": is_dataset(d),
                "is_benchmark": is_benchmark_folder(d),
            }
        )
    out.sort(key=lambda f: (not (f["is_dataset"] or f["is_benchmark"]), f["name"].lower()))
    return {
        "path": str(p),
        "parent": str(p.parent) if p.parent != p else None,
        "is_dataset": is_dataset(p),
        "is_benchmark": is_benchmark_folder(p),
        "folders": out,
    }


def _jsonable(v: Any) -> Any:
    if isinstance(v, (np.floating, float)):
        return None if not math.isfinite(float(v)) else float(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    return v


def mollweide(ra: np.ndarray, dec: np.ndarray, centre: float = 180.0) -> tuple:
    """Mollweide projection of sky positions (RA increasing to the left, as on the sky).

    Parameters
    ----------
    ra, dec : numpy.ndarray
        Degrees.
    centre : float, optional
        RA at the middle of the map [deg].

    Returns
    -------
    tuple of numpy.ndarray
        x in [-2 sqrt 2, 2 sqrt 2], y in [-sqrt 2, sqrt 2].
    """
    lam = -np.radians(((np.asarray(ra, float) - centre + 180.0) % 360.0) - 180.0)
    phi = np.radians(np.asarray(dec, float))
    theta = phi.copy()
    for _ in range(30):  # Newton's method for 2t + sin 2t = pi sin phi
        f = 2 * theta + np.sin(2 * theta) - np.pi * np.sin(phi)
        d = 2 + 2 * np.cos(2 * theta)
        step = np.where(np.abs(d) > 1e-12, f / np.where(d == 0, 1, d), 0.0)
        theta = theta - step
        if np.nanmax(np.abs(step), initial=0) < 1e-10:
            break
    x = 2 * np.sqrt(2) / np.pi * lam * np.cos(theta)
    y = np.sqrt(2) * np.sin(theta)
    return x, y


def graticule(centre: float = 180.0) -> list[dict]:
    """Lines of constant RA and Dec for the sky map, with labels."""
    lines = []
    for dec0 in range(-60, 61, 30):
        ra = np.linspace(centre - 179.999, centre + 179.999, 181)
        x, y = mollweide(ra, np.full_like(ra, dec0), centre)
        lines.append({"x": x.tolist(), "y": y.tolist(), "label": f"{dec0:+d}°"})
    for ra0 in range(0, 360, 60):
        if ra0 == (centre + 180) % 360:
            continue  # the map's edge: drawn as the outline below
        dec = np.linspace(-89.999, 89.999, 91)
        x, y = mollweide(np.full_like(dec, ra0), dec, centre)
        lines.append({"x": x.tolist(), "y": y.tolist(), "label": f"{ra0}°"})
    t = np.linspace(0, 2 * np.pi, 241)  # the outline: an ellipse 2 sqrt 2 by sqrt 2
    lines.append(
        {
            "x": (2 * np.sqrt(2) * np.cos(t)).tolist(),
            "y": (np.sqrt(2) * np.sin(t)).tolist(),
            "label": "edge",
        }
    )
    return lines


class Dataset:
    """One dataset folder, read on demand.

    Parameters
    ----------
    path : str or Path
        The dataset folder.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).expanduser().resolve()
        if not is_dataset(self.path):
            raise FileNotFoundError(f"{self.path} is not an elynx dataset")
        meta = self.path / "A_DATASET.json"
        self.meta: dict = json.loads(meta.read_text()) if meta.exists() else {}
        self.name: str = self.meta.get("genversion") or self.path.name
        self.models: dict[str, Path] = {}
        for d in sorted(self.path.iterdir()):
            if d.is_dir() and d.name.startswith(self.name + "_") and (d / "parquet").is_dir():
                self.models[d.name[len(self.name) + 1 :]] = d
        self._cache: OrderedDict[str, Any] = OrderedDict()
        self._cache_bytes = 0
        self.cache_limit = int(float(os.environ.get("ELYNX_UI_CACHE_MB", "1024")) * 1e6)
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ files
    def files(self, model: str, kind: str) -> list[Path]:
        """A model's ``*_<KIND>.parquet`` files (chunks), in order."""
        return sorted((self.models[model] / "parquet").glob(f"*_{kind}.parquet"))

    @cached_property
    def head_schema(self) -> dict[str, str]:
        """Every HEAD column (over all models) and its type: ``number``, ``text`` or ``bool``."""
        cols: dict[str, str] = {}
        for m in self.models:
            for f in self.files(m, "HEAD"):
                for field in pq.read_schema(f):
                    if field.name in cols:
                        continue
                    t = field.type
                    if pa.types.is_boolean(t):
                        cols[field.name] = "bool"
                    elif pa.types.is_integer(t) or pa.types.is_floating(t):
                        cols[field.name] = "number"
                    else:
                        cols[field.name] = "text"
        return cols

    def columns(self) -> list[dict]:
        """HEAD columns with type, label and unit (known ones labelled; others by name)."""
        out: list[dict[str, Any]] = [
            {"name": "GROUP", "type": "text", "label": "Broad class", "unit": ""},
            {"name": "MODEL", "type": "text", "label": "Class (model)", "unit": ""},
        ]
        for c, t in self.head_schema.items():
            label, unit = COLUMN_INFO.get(c, (c, ""))
            out.append({"name": c, "type": t, "label": label, "unit": unit,
                        "missing": column_fillers(c) if t == "number" else []})  # fmt: skip
        return out

    def _cached(self, key: str, make: Any) -> Any:
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]
        value = make()
        size = getattr(value, "nbytes", 0) or 0
        with self._lock:
            self._cache[key] = value
            self._cache_bytes += size
            while self._cache_bytes > self.cache_limit and len(self._cache) > 1:
                _, old = self._cache.popitem(last=False)
                self._cache_bytes -= getattr(old, "nbytes", 0) or 0
        return value

    def column(self, name: str) -> np.ndarray:
        """One HEAD column for every object, in a fixed order (all models, chunk by chunk).

        ``MODEL`` is the model (class) name and ``GROUP`` its broad class; a column a model
        lacks is NaN (or "") there.
        """
        if name == "GROUP":
            groups = broad_groups()
            models = self.column("MODEL")
            return self._cached(
                "col:GROUP", lambda: np.array([groups.get(m, m) for m in models], dtype=object)
            )

        def make() -> np.ndarray:
            parts = []
            numeric = self.head_schema.get(name) in ("number", "bool")
            for m in self.models:
                for f in self.files(m, "HEAD"):
                    n = pq.ParquetFile(f).metadata.num_rows
                    if name == "MODEL":
                        parts.append(np.full(n, m, dtype=object))
                        continue
                    if name in pq.read_schema(f).names:
                        a = (
                            pq.read_table(f, columns=[name])
                            .column(0)
                            .to_numpy(zero_copy_only=False)
                        )
                        parts.append(a.astype(float) if numeric else a.astype(str).astype(object))
                    else:
                        parts.append(
                            np.full(n, np.nan) if numeric else np.full(n, "", dtype=object)
                        )
            if not parts:
                return np.array([])
            return np.concatenate(parts)

        if name not in ("MODEL", "GROUP") and name not in self.head_schema:
            raise KeyError(f"no column {name!r} in {self.name}")
        return self._cached(f"col:{name}", make)

    @cached_property
    def _chunk_of(self) -> dict[str, tuple[str, int]]:
        """SNID -> (model, chunk index), from the SNID columns."""
        out = {}
        for m in self.models:
            for i, f in enumerate(self.files(m, "HEAD")):
                for s in pq.read_table(f, columns=["SNID"]).column(0).to_pylist():
                    out[str(s)] = (m, i)
        return out

    # ------------------------------------------------------------------ summary
    def parts(self) -> dict[str, dict]:
        """Which optional parts the dataset has, and the command that adds a missing one."""
        out = {}
        for name, (pattern, cmd) in PARTS.items():
            have = next(iter(self.path.glob(pattern)), None) is not None
            out[name] = {"present": have, "add": None if have else cmd.format(path=self.path)}
        return out

    def summary(self) -> dict:
        """Name, folder, objects per model, surveys, parts, version and recipe facts."""
        counts = {
            m: sum(pq.ParquetFile(f).metadata.num_rows for f in self.files(m, "HEAD"))
            for m in self.models
        }
        surveys = sorted({c[len("NOBS_") :] for c in self.head_schema if c.startswith("NOBS_")})
        made_up = {p.stem.upper() for p in (self.path / "A_SURVEYS").glob("*.yaml")}
        sub = self.meta.get("subset_of")
        if isinstance(sub, dict):
            how = (
                f"the objects in {sub['ids_file']}"
                if sub.get("ids_file")
                else f"up to {sub.get('per_class')} per class, seed {sub.get('seed')}"
            )
            sub = f"{sub.get('source')} ({how}; {str(sub.get('date', ''))[:10]})"
        fp = self.meta.get("fingerprint")
        size = sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file())
        recipe = self.path / "A_RECIPE.yaml"
        return {
            "name": self.name,
            "path": str(self.path),
            "objects": int(sum(counts.values())),
            "models": counts,
            "surveys": [s for s in surveys if s.upper() not in made_up],
            "made_up_surveys": [s for s in surveys if s.upper() in made_up],
            "parts": self.parts(),
            "elynx_version": self.meta.get("elynx_version"),
            "created": self.meta.get("created"),
            "git": self.meta.get("created_git"),
            "formats": self.meta.get("formats"),
            "subset_of": sub,
            "size_bytes": size,
            "fingerprint": fp if isinstance(fp, (str, dict)) else None,
            "rebuild": f"elynx rebuild {self.path} -o NEW_FOLDER" if recipe.exists() else None,
        }

    # ------------------------------------------------------------------ plot points
    def points(
        self,
        x: str,
        y: str | None = None,
        color: str | None = "MODEL",
        filters: list[dict] | None = None,
        max_points: int = 200_000,
        seed: int = 0,
        computed: list[dict] | None = None,
        max_faded: int = 50_000,
    ) -> dict:
        """Points for the explorer's scatter plot (sampled per model if there are too many).

        Parameters
        ----------
        x, y : str
            HEAD columns; ``x="SKY"`` gives the Mollweide sky map (y is ignored).
        color : str, optional
            Column to colour by.
        filters : list of dict, optional
            ``{"column", "min", "max"}`` for numbers, ``{"column", "values"}`` for text, and the
            missing-value and region filters of :mod:`.viewdata`; each with a ``state``
            (``on``, ``faded`` or ``off``).
        max_points : int, optional
            At most this many points are sent; above that a random sample keeps each model's
            share, and ``density`` holds a 2D histogram of all of them.
        seed : int, optional
        computed : list of dict, optional
            Computed columns (see :mod:`.viewdata`), usable as ``x``, ``y``, ``color`` and in
            filters.
        max_faded : int, optional
            At most this many faded points (objects failing a faded filter) are sent.

        Returns
        -------
        dict
            ``x``, ``y``, ``color``, ``model``, ``snid`` lists, ``n_total`` (after filters),
            ``n_shown``, ``density`` (or None), ``faded`` (``x``, ``y``, ``snid``, ``n_total``)
            and, for the sky, ``graticule``.
        """
        view = View(self, {"filters": filters, "computed": computed})
        xs, ys = view.plotted(x, y)
        keep = view.mask("on") & np.isfinite(xs) & np.isfinite(ys)
        bright = view.mask("faded")
        dim = np.flatnonzero(keep & ~bright)
        keep &= bright
        n_dim = len(dim)
        if n_dim > max_faded:
            dim = np.sort(np.random.default_rng(seed + 1).choice(dim, max_faded, replace=False))
        faded = {
            "x": [_jsonable(v) for v in xs[dim]],
            "y": [_jsonable(v) for v in ys[dim]],
            "snid": self.column("SNID")[dim].astype(str).tolist(),
            "n_total": int(n_dim),
        }
        idx = np.flatnonzero(keep)
        total = len(idx)
        density = None
        if total > max_points:
            rng = np.random.default_rng(seed)
            models = self.column("MODEL")[idx]
            frac = max_points / total
            chosen = []
            for m in np.unique(models):
                sel = idx[models == m]
                k = max(1, int(round(len(sel) * frac)))
                chosen.append(rng.choice(sel, size=min(k, len(sel)), replace=False))
            all_idx = idx
            idx = np.sort(np.concatenate(chosen))
            h, ex, ey = np.histogram2d(xs[all_idx], ys[all_idx], bins=120)
            density = {
                "z": h.T.tolist(),
                "x": ((ex[1:] + ex[:-1]) / 2).tolist(),
                "y": ((ey[1:] + ey[:-1]) / 2).tolist(),
            }
        out = {
            "x": [_jsonable(v) for v in xs[idx]],
            "y": [_jsonable(v) for v in ys[idx]],
            "model": self.column("MODEL")[idx].tolist(),
            "snid": self.column("SNID")[idx].astype(str).tolist(),
            "n_total": int(total),
            "n_shown": int(len(idx)),
            "density": density,
            "faded": faded,
        }
        if color:
            full = view.column(color)
            c = full[idx]
            text = color in ("MODEL", "GROUP") or full.dtype == object
            out["color_type"] = "text" if text else "number"
            if text:
                # colours follow the category, never its rank in the current view: the order is
                # fixed by counts over the whole dataset, and only the top ones get colours
                vals, counts = np.unique(full.astype(str), return_counts=True)
                order = [str(v) for v in vals[np.argsort(-counts, kind="stable")]]
                top = order[:MAX_CATEGORIES]
                out["categories"] = top
                out["color"] = [v if v in top else "Other" for v in c.astype(str)]
            else:
                out["color"] = [_jsonable(v) for v in c]
        if x == "SKY":
            out["graticule"] = graticule()
            out["ra"] = [_jsonable(v) for v in self.column("RA")[idx]]
            out["dec"] = [_jsonable(v) for v in self.column("DEC")[idx]]
        return out

    def ids(self, view: dict) -> list[str]:
        """Ids of the objects a view shows: on the plot and passing its on and faded filters."""
        v = View(self, view)
        xs, ys = v.plotted(view.get("x", "SKY"), view.get("y"))
        keep = v.mask("on") & v.mask("faded") & np.isfinite(xs) & np.isfinite(ys)
        return self.column("SNID")[keep].astype(str).tolist()

    # ------------------------------------------------------------------ one object
    def _object_rows(
        self, kind: str, model: str, chunk: int, snid: str, columns: list[str] | None = None
    ) -> pa.Table | None:
        files = self.files(model, kind)
        stem = self.files(model, "HEAD")[chunk].name.replace("_HEAD.parquet", "")
        match = [f for f in files if f.name.startswith(stem + "_")]
        if not match:
            return None
        import pyarrow.dataset as pds

        d = pds.dataset(match[0], format="parquet")
        t = d.to_table(filter=pc.field("SNID") == snid, columns=columns)
        meta = pq.read_schema(match[0]).metadata or {}
        return t.replace_schema_metadata(meta)

    def locate(self, snid: str) -> tuple[str, int]:
        """(model, chunk) of an object.

        Raises
        ------
        KeyError
            If there is no such object.
        """
        try:
            return self._chunk_of[str(snid)]
        except KeyError:
            raise KeyError(f"no object {snid!r} in {self.name}") from None

    def object(self, snid: str) -> dict:
        """Everything about one object: HEAD values, light curves, truth, spectra, host spectrum.

        Returns
        -------
        dict
            ``head`` (column -> value), ``model``, ``light_curves`` (per survey and band:
            observations, with detections flagged), ``truth`` (noiseless curves on the half-day
            grid, when stored), ``spectra`` (list), ``host_spectrum`` (or None), ``products``
            (what can be shown: a typed list), and ``bands`` (pivot wavelength per survey and
            band, for colours).
        """
        model, chunk = self.locate(snid)
        head_t = self._object_rows("HEAD", model, chunk, snid)
        assert head_t is not None
        head = {k: _jsonable(v[0]) for k, v in head_t.to_pydict().items()}
        out: dict[str, Any] = {"snid": snid, "model": model, "head": head, "products": []}
        phot = self._object_rows("PHOT", model, chunk, snid)
        lcs: dict[str, dict[str, dict]] = {}
        if phot is not None and len(phot):
            p = phot.to_pydict()
            for i in range(len(phot)):
                s, b = str(p["SURVEY"][i]), str(p["BAND"][i])
                d = lcs.setdefault(s, {}).setdefault(
                    b, {"mjd": [], "flux": [], "err": [], "true": [], "detected": []}
                )
                d["mjd"].append(_jsonable(p["MJD"][i]))
                d["flux"].append(_jsonable(p["FLUXCAL"][i]))
                d["err"].append(_jsonable(p["FLUXCALERR"][i]))
                d["true"].append(_jsonable(p.get("SIM_FLUXCAL_TRUE", [None] * len(phot))[i]))
                d["detected"].append(bool(int(p.get("PHOTFLAG", [0] * len(phot))[i]) & 4096))
            out["products"].append({"type": "light_curves", "surveys": sorted(lcs)})
        out["light_curves"] = lcs
        truth: dict[str, dict[str, dict]] = {}
        tg = self._object_rows("TRUEGRID", model, chunk, snid)
        if tg is not None and len(tg):
            t = tg.to_pydict()
            for i in range(len(tg)):
                start, step = float(t["MJD_START"][i]), float(t["MJD_STEP"][i])
                f = [_jsonable(v) for v in t["SIM_FLUXCAL_TRUE"][i]]
                truth.setdefault(str(t["SURVEY"][i]), {})[str(t["BAND"][i])] = {
                    "mjd": [start + k * step for k in range(len(f))],
                    "flux": f,
                }
        out["truth"] = truth
        spectra = []
        sp = self._object_rows("SPEC", model, chunk, snid)
        if sp is not None and len(sp):
            meta = json.loads((sp.schema.metadata or {}).get(b"elynx_spectra", b"{}"))
            lo, hi = np.asarray(meta.get("wave_min", [])), np.asarray(meta.get("wave_max", []))
            wave = ((lo + hi) / 2).tolist() if len(lo) else None
            s = sp.to_pydict()
            for i in range(len(sp)):
                spectra.append(
                    {
                        "instrument": "4MOST",
                        "mjd": _jsonable(s["MJD"][i]),
                        "wave": wave,
                        "flux": [_jsonable(v) for v in s["FLUX"][i]],
                        "err": [_jsonable(v) for v in s["FLUXERR"][i]],
                        "true": [_jsonable(v) for v in s.get("SIM_FLUX_TRUE", [[]] * len(sp))[i]],
                        "host": [_jsonable(v) for v in s.get("SIM_FLUX_HOST", [[]] * len(sp))[i]],
                    }
                )
            out["products"].append({"type": "spectra", "count": len(spectra)})
        out["spectra"] = spectra
        out["host_spectrum"] = None
        hs = self._object_rows("HOSTSED", model, chunk, snid)
        if hs is not None and len(hs):
            meta = json.loads((hs.schema.metadata or {}).get(b"elynx_hostsed", b"{}"))
            fnu = [_jsonable(v) for v in hs.column("FNU_UJY")[0].as_py()]
            if any(v is not None for v in fnu):
                out["host_spectrum"] = {"wave": meta.get("wave_angstrom"), "fnu_ujy": fnu}
                out["products"].append({"type": "host_spectrum"})
        if (self.path / "HOSTIMG" / "objects.parquet").exists():
            out["products"].append({"type": "host_images", "surveys": sorted(lcs)})
        out["bands"] = self.band_wavelengths(sorted(lcs))
        made_up = {p.stem.upper() for p in (self.path / "A_SURVEYS").glob("*.yaml")}
        out["made_up_surveys"] = sorted(s for s in lcs if s.upper() in made_up)
        return out

    def band_wavelengths(self, surveys: list[str]) -> dict[str, dict[str, float]]:
        """Pivot wavelength [Angstrom] of each band of some surveys (from their survey cards)."""
        try:
            from elynx_data.surveycard import load_cards
        except ImportError:
            return {}
        extra: dict[str, Any] = {p.stem.upper(): p for p in (self.path / "A_CARDS").glob("*.yaml")}
        out: dict[str, dict[str, float]] = {}
        for s, card in load_cards(surveys, extra=extra).items():
            out[s] = {}
            for b in card.bands:
                with_curve = b in card.curves
                out[s][b] = card.curve_summary(b)["pivot_A"] if with_curve else float("nan")
        return {s: {b: _jsonable(v) for b, v in d.items()} for s, d in out.items()}

    def host_images(self, snid: str, survey: str, source: str = "hst", pixels: int = 48) -> dict:
        """The host as a survey would see it (reference images), one per band.

        Returns
        -------
        dict
            ``bands``, ``images`` (band -> 2D list, nJy per pixel, noiseless), ``object_pixel``,
            ``pixel_scale`` (arcsec) and ``has_host``.
        """
        from elynx_data.host_images import HostImages
        from elynx_data.surveycard import load_cards

        hi = self._cached("hostimages", lambda: HostImages(self.path))
        extra: dict[str, Any] = {p.stem.upper(): p for p in (self.path / "A_CARDS").glob("*.yaml")}
        cards = load_cards([survey], extra=extra)
        if survey.upper() not in cards:
            raise KeyError(f"no survey card for {survey}")
        card = cards[survey.upper()]
        rows = hi.rows([snid])
        res = hi.draw(rows, card, pixels=pixels, source=source, noise=False)
        img = res["noiseless"][0].numpy()
        return {
            "survey": survey,
            "source": source,
            "bands": list(res["bands"]),
            "images": {b: np.round(img[i], 4).tolist() for i, b in enumerate(res["bands"])},
            "object_pixel": [float(v) for v in res["object_pixel"][0]],
            "pixel_scale": _jsonable(card.info.get("pixel_scale_arcsec")),
            "has_host": bool(res["has_host"][0]),
        }

    def recipe(self) -> dict:
        """How the dataset was made: the recipe file (text) and the rebuild command."""
        r = self.path / "A_RECIPE.yaml"
        h = self.path / "A_HISTORY.TXT"
        return {
            "recipe": r.read_text() if r.exists() else None,
            "history": h.read_text()[-20000:] if h.exists() else None,
            "rebuild": f"elynx rebuild {self.path} -o NEW_FOLDER" if r.exists() else None,
        }
