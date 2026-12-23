"""Writers for ELAsTiCC-style data products.

Layout (mirrors the ELAsTiCC2 training sample)::

    <OUTPUT_ROOT>/<GENVERSION>/
        A_FORMAT.TXT  A_MODEL_SUMMARY.TXT  classid_gentype_map.csv
        <GENVERSION>_<MODEL>/
            <GENVERSION>_<MODEL>-0001_HEAD.FITS.gz      one row per object
            <GENVERSION>_<MODEL>-0001_PHOT.FITS.gz      one row per observation, -777 separators
            <GENVERSION>_<MODEL>-0001_TRUEGRID.FITS.gz  half-day noiseless model fluxes
            <GENVERSION>_<MODEL>.DUMP / .LIST / .README
            parquet/<GENVERSION>_<MODEL>-0001_{HEAD,PHOT,TRUEGRID}.parquet
"""

from __future__ import annotations

import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd
from astropy.io import fits
from astropy.table import Table

from elynx import __version__

PHOT_COLS = [
    "MJD",
    "BAND",
    "SURVEY",
    "PHOTFLAG",
    "FLUXCAL",
    "FLUXCALERR",
    "SIM_FLUXCAL_TRUE",
    "SIM_MAGOBS",
    "PSF_SIG1",
    "SKY_SIG",
    "ZEROPT",
    "MJD_NATIVE",
]
# Optional PHOT columns: written only if the dataset has them (EXPTIME: datasets made with elynx >=
# 0.3.0; SIM_FLUXCALERR_UNCORR: only when a survey uses the uncle-val noise model with
# ``store_uncorrected``, NaN for the other surveys' rows; SIM_DETECT_PROB: only when a survey has a
# detection efficiency, issue #38, NaN for surveys with the hard S/N cut; SIM_HOSTGAL_PSFFLUXCAL:
# host light inside the PSF, only in datasets made with ``host_noise``, issue #31; SIM_SEDEXT:
# share of the band past the model's red edge, only in datasets made with ``sed_extension``, #32;
# SIM_AIRMASS, SIM_PWV_MM, SIM_ATM_DMAG: per-visit atmosphere of made-up ground surveys, #57, NaN
# for other rows; SIM_BOGUS: 1 for a false detection, #90; SIM_RB: real/bogus score of each
# detection, #176, NaN for other points and surveys).
OPTIONAL_PHOT_COLS = [
    "EXPTIME",
    "SIM_FLUXCALERR_UNCORR",
    "SIM_DETECT_PROB",
    "SIM_HOSTGAL_PSFFLUXCAL",
    "SIM_SEDEXT",
    "SIM_AIRMASS",
    "SIM_PWV_MM",
    "SIM_ATM_DMAG",
    "SIM_BOGUS",
    "SIM_RB",
]


def _to_table(df: pd.DataFrame) -> Table:
    t = Table()
    for col in df.columns:
        v = df[col].to_numpy()
        if v.dtype == object or v.dtype.kind in "US":
            v = np.array([str(x) for x in v]).astype("S")
        elif v.dtype.kind == "b":
            v = v.astype(np.int16)
        t[col] = v
    return t


GRID_COLS = ["SNID", "SURVEY", "BAND", "MJD_START", "MJD_STEP", "NGRID", "SIM_FLUXCAL_TRUE"]


def _grid_hdu(grid: pd.DataFrame) -> fits.BinTableHDU:
    """TRUEGRID table with a variable-length float32 array column."""
    cols = [
        fits.Column(
            "SNID",
            format=f"{max(len(x) for x in grid['SNID'])}A",
            array=grid["SNID"].astype(str).to_numpy().astype("S"),
        ),
        fits.Column(
            "SURVEY", format="8A", array=grid["SURVEY"].astype(str).to_numpy().astype("S")
        ),
        fits.Column("BAND", format="8A", array=grid["BAND"].astype(str).to_numpy().astype("S")),
        fits.Column("MJD_START", format="D", array=grid["MJD_START"].to_numpy()),
        fits.Column("MJD_STEP", format="E", array=grid["MJD_STEP"].to_numpy()),
        fits.Column("NGRID", format="J", array=grid["NGRID"].to_numpy()),
        fits.Column(
            "SIM_FLUXCAL_TRUE",
            format="PE()",
            array=np.array(list(grid["SIM_FLUXCAL_TRUE"]), dtype=object),
        ),
    ]
    return fits.BinTableHDU.from_columns(cols, name="TRUEGRID")


def expand_grid(grid: pd.DataFrame) -> pd.DataFrame:
    """Convert the compact TRUEGRID table to long format.

    Parameters
    ----------
    grid : pandas.DataFrame
        One row per object and band, with MJD_START, MJD_STEP, NGRID and an array of fluxes.

    Returns
    -------
    pandas.DataFrame
        One row per grid time: SNID, SURVEY, BAND, MJD, SIM_FLUXCAL_TRUE.
    """
    out = []
    for _, r in grid.iterrows():
        n = int(r["NGRID"])
        out.append(
            pd.DataFrame(
                {
                    "SNID": r.get("SNID", ""),
                    "SURVEY": r["SURVEY"],
                    "BAND": r["BAND"],
                    "MJD": r["MJD_START"] + r["MJD_STEP"] * np.arange(n),
                    "SIM_FLUXCAL_TRUE": np.asarray(r["SIM_FLUXCAL_TRUE"], dtype=float)[:n],
                }
            )
        )
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def head_dataframe(records: list[dict]) -> pd.DataFrame:
    """The HEAD table of some simulated objects.

    Parameters
    ----------
    records : list of dict
        Simulated objects (each with a ``head`` dict).

    Returns
    -------
    pandas.DataFrame
        One row per object; SNID as text.
    """
    head = pd.DataFrame([r["head"] for r in records])
    head["SNID"] = head["SNID"].astype(str)
    return head


def _fits_provenance(header, prov: dict | None):
    header["ELYNXVER"] = __version__
    if not prov:
        return
    header["RUN_ID"] = (int(prov.get("RUN_ID", 1)), "elynx run that wrote this file")
    header["RUN_DATE"] = (str(prov.get("RUN_DATE", "")), "run start time")
    header["ELYNXGIT"] = (str(prov.get("ELYNXGIT", "unknown")), "elynx git commit")
    header["DSCREATE"] = (str(prov.get("DATASET_CREATED", "")), "dataset creation time")
    header["APPENDED"] = (
        bool(prov.get("APPENDED", False)),
        "T = appended to an existing dataset later",
    )
    if prov.get("APPENDED"):
        header["APPNDATE"] = (str(prov.get("APPEND_DATE", "")), "date the data were appended")
        header["HIERARCH APPEND_DATE"] = str(prov.get("APPEND_DATE", ""))
    if prov.get("ADDED_SURVEYS"):
        header["ADDSURV"] = (str(prov["ADDED_SURVEYS"]), "surveys added later (LABEL@run_id, ...)")
        header["ADDSDATE"] = (
            str(prov.get("ADDED_SURVEYS_DATE", "")),
            "date of the last added survey",
        )


def _write_parquet(df: pd.DataFrame, path: Path, prov: dict | None):
    import pyarrow as pa
    import pyarrow.parquet as pq

    table = pa.Table.from_pandas(df, preserve_index=False)
    md = dict(table.schema.metadata or {})
    md[b"ELYNXVER"] = __version__.encode()
    for k, v in (prov or {}).items():
        md[k.encode()] = str(v).encode()
    pq.write_table(table.replace_schema_metadata(md), path)


def read_provenance(path: Path) -> dict:
    """Provenance keys and values of an elynx FITS or Parquet file.

    Parameters
    ----------
    path : Path

    Returns
    -------
    dict
    """
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        md = pq.read_schema(path).metadata or {}
        return {k.decode(): v.decode() for k, v in md.items() if k != b"pandas"}
    with fits.open(path) as hdul:
        h = hdul[1].header
        out = {
            k: h[k]
            for k in (
                "ELYNXVER",
                "RUN_ID",
                "RUN_DATE",
                "ELYNXGIT",
                "DSCREATE",
                "APPENDED",
                "APPNDATE",
            )
            if k in h
        }
        if "ADDSURV" in h:
            out["ADDED_SURVEYS"], out["ADDED_SURVEYS_DATE"] = h["ADDSURV"], h.get("ADDSDATE", "")
        return out


def write_chunk(
    records: list[dict],
    out_dir: Path,
    stem: str,
    fmt: str = "both",
    provenance: dict | None = None,
    phot_extra: tuple | list = (),
) -> dict:
    """Write one HEAD/PHOT/TRUEGRID chunk from simulated objects.

    Parameters
    ----------
    records : list of dict
        Simulated objects.
    out_dir : Path
        The model folder.
    stem : str
        File name start, ``<prefix>-NNNN``.
    fmt : {"both", "fits", "parquet"}, default "both"
    provenance : dict, optional
        Keys written into every file.
    phot_extra : list of str, default ()
        Optional PHOT columns (``OPTIONAL_PHOT_COLS``) this dataset stores.

    Returns
    -------
    dict
        File names written, by kind.
    """
    cols = PHOT_COLS + [c for c in OPTIONAL_PHOT_COLS if c in phot_extra]
    head = head_dataframe(records)
    if provenance:
        head["SIM_RUN_ID"] = int(provenance.get("RUN_ID", 1))
    phot = pd.concat(
        [r["phot"].reindex(columns=cols).assign(SNID=str(r["head"]["SNID"])) for r in records],
        ignore_index=True,
    )
    grid_rows = [
        r["grid"].assign(SNID=str(r["head"]["SNID"])) for r in records if r.get("grid") is not None
    ]
    grid = pd.concat(grid_rows, ignore_index=True) if grid_rows else None
    written = write_frames(head, phot, grid, out_dir, stem, fmt, provenance)
    if any("spectrum" in r for r in records):  # 4MOST spectra (issue #37), Parquet only
        from .spectra import get_maker, spectra_frame, write_spectra

        sp = spectra_frame(records)
        if sp is not None:
            maker = get_maker(next(r["spectra_cfg"] for r in records if "spectrum" in r))
            write_spectra(sp, out_dir / "parquet" / f"{stem}_SPEC.parquet", maker, provenance)
    return written


def write_frames(
    head: pd.DataFrame,
    phot: pd.DataFrame,
    grid: pd.DataFrame | None,
    out_dir: Path,
    stem: str,
    fmt: str = "both",
    provenance: dict | None = None,
) -> dict:
    """Write the HEAD/PHOT/TRUEGRID tables of one chunk.

    PHOT rows are grouped in HEAD order, keeping their relative order. SNANA pointers and -777
    separator rows are (re)built here, replacing any ``PTROBS_*`` columns already in ``head``.

    Parameters
    ----------
    head : pandas.DataFrame
    phot : pandas.DataFrame
        PHOT_COLS plus ``SNID`` (and any ``OPTIONAL_PHOT_COLS`` it has, which are kept).
    grid : pandas.DataFrame or None
        TRUEGRID rows.
    out_dir : Path
    stem : str
    fmt : {"both", "fits", "parquet"}, default "both"
    provenance : dict, optional

    Returns
    -------
    dict
        FITS file names written, by kind.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    head = head.drop(columns=["PTROBS_MIN", "PTROBS_MAX"], errors="ignore").copy()
    head["SNID"] = head["SNID"].astype(str)
    cols = PHOT_COLS + [c for c in OPTIONAL_PHOT_COLS if c in phot.columns]
    phot = phot.reindex(columns=cols + ["SNID"]).copy()
    phot["SNID"] = phot["SNID"].astype(str)
    groups = dict(tuple(phot.groupby("SNID", sort=False)))
    phot_rows, ptr_min, ptr_max = [], [], []
    row = 1  # SNANA pointers are 1-indexed
    for snid in head["SNID"]:
        p = groups.get(snid, phot.iloc[:0])
        n = len(p)
        ptr_min.append(row)
        ptr_max.append(row + n - 1)
        phot_rows.append(p)
        sep: dict[str, object] = {
            c: (-777.0 if c == "MJD" else (0 if c == "PHOTFLAG" else np.nan)) for c in cols
        }
        sep.update({"BAND": "-", "SURVEY": "-", "SNID": snid})
        phot_rows.append(pd.DataFrame([sep]))
        row += n + 1
    head.insert(3, "PTROBS_MIN", ptr_min)
    head.insert(4, "PTROBS_MAX", ptr_max)
    phot = pd.concat(phot_rows, ignore_index=True)
    phot["PHOTFLAG"] = phot["PHOTFLAG"].fillna(0).astype(np.int32)
    phot["SNID"] = phot["SNID"].astype(str)
    if grid is not None:
        grid = grid[GRID_COLS]

    written = {}
    if fmt in ("fits", "both"):
        for kind, df in (
            ("HEAD", head),
            ("PHOT", phot.drop(columns=["SNID"])),
            ("TRUEGRID", grid),
        ):
            if df is None:
                continue
            path = out_dir / f"{stem}_{kind}.FITS.gz"
            hdu = (
                _grid_hdu(df) if kind == "TRUEGRID" else fits.BinTableHDU(_to_table(df), name=kind)
            )
            _fits_provenance(hdu.header, provenance)
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
            written[kind] = path.name
    if fmt in ("parquet", "both"):
        pdir = out_dir / "parquet"
        pdir.mkdir(exist_ok=True)
        _write_parquet(head, pdir / f"{stem}_HEAD.parquet", provenance)
        _write_parquet(phot[phot["MJD"] > -700], pdir / f"{stem}_PHOT.parquet", provenance)
        if grid is not None:
            _write_parquet(grid, pdir / f"{stem}_TRUEGRID.parquet", provenance)
    if "SIM_HOSTSED_C00" in head:  # host spectra (hosts.sed / add-host-seds), Parquet only
        from .hostsed import write_spectra

        write_spectra(head, out_dir / "parquet" / f"{stem}_HOSTSED.parquet")
    return written


def chunk_stems(model_dir: Path) -> list[str]:
    """Chunk stems (``<prefix>-NNNN``) in a model folder (FITS or Parquet).

    Parameters
    ----------
    model_dir : Path

    Returns
    -------
    list of str
    """
    model_dir = Path(model_dir)
    stems = {p.name[: -len("_HEAD.FITS.gz")] for p in model_dir.glob("*_HEAD.FITS.gz")}
    stems |= {
        p.name[: -len("_HEAD.parquet")] for p in (model_dir / "parquet").glob("*_HEAD.parquet")
    }
    return sorted(stems)


def chunk_format(model_dir: Path, stem: str) -> str:
    """The formats a chunk was written in.

    Parameters
    ----------
    model_dir : Path
    stem : str

    Returns
    -------
    str
        ``both``, ``fits`` or ``parquet``.
    """
    model_dir = Path(model_dir)
    f = (model_dir / f"{stem}_HEAD.FITS.gz").exists()
    q = (model_dir / "parquet" / f"{stem}_HEAD.parquet").exists()
    return "both" if f and q else ("fits" if f else "parquet")


def _decode(df: pd.DataFrame) -> pd.DataFrame:
    for c in df.columns:
        if df[c].dtype == object and len(df) and isinstance(df[c].iloc[0], bytes):
            df[c] = df[c].str.decode("utf-8").str.strip()
    return df


def read_chunk(model_dir: Path, stem: str) -> dict:
    """Read one chunk back. Parquet is preferred (exact dtypes); FITS otherwise.

    Parameters
    ----------
    model_dir : Path
    stem : str

    Returns
    -------
    dict
        ``head``, ``phot`` (PHOT_COLS + SNID, no separator rows), ``grid`` (or None),
        ``provenance`` and ``format``.
    """
    model_dir = Path(model_dir)
    fmt = chunk_format(model_dir, stem)
    pq_dir = model_dir / "parquet"
    if fmt in ("both", "parquet"):
        head = pd.read_parquet(pq_dir / f"{stem}_HEAD.parquet")
        phot = pd.read_parquet(pq_dir / f"{stem}_PHOT.parquet")
        gpath = pq_dir / f"{stem}_TRUEGRID.parquet"
        grid = pd.read_parquet(gpath) if gpath.exists() else None
        prov = read_provenance(pq_dir / f"{stem}_HEAD.parquet")
    else:
        head = _decode(Table.read(model_dir / f"{stem}_HEAD.FITS.gz", hdu=1).to_pandas())
        ph = _decode(Table.read(model_dir / f"{stem}_PHOT.FITS.gz", hdu=1).to_pandas())
        snid = np.empty(len(ph), dtype=object)
        for s, a, b in zip(
            head["SNID"].astype(str), head["PTROBS_MIN"], head["PTROBS_MAX"], strict=True
        ):
            snid[a - 1 : b] = s
        phot = ph.assign(SNID=snid)
        phot = phot[phot["MJD"] > -700].reset_index(drop=True)
        gpath = model_dir / f"{stem}_TRUEGRID.FITS.gz"
        grid = None
        if gpath.exists():
            with fits.open(gpath) as hd:
                d = hd[1].data
                grid = _decode(
                    pd.DataFrame(
                        {
                            c: (
                                [np.asarray(v, dtype=np.float32) for v in d[c]]
                                if c == "SIM_FLUXCAL_TRUE"
                                else np.asarray(d[c])
                            )
                            for c in GRID_COLS
                        }
                    )
                )
        raw = read_provenance(model_dir / f"{stem}_HEAD.FITS.gz")
        prov = {
            "RUN_ID": raw.get("RUN_ID", 1),
            "RUN_DATE": raw.get("RUN_DATE", ""),
            "ELYNXGIT": raw.get("ELYNXGIT", ""),
            "DATASET_CREATED": raw.get("DSCREATE", ""),
            "APPENDED": raw.get("APPENDED", False),
        }
        if raw.get("APPNDATE"):
            prov["APPEND_DATE"] = raw["APPNDATE"]
        for k in ("ADDED_SURVEYS", "ADDED_SURVEYS_DATE"):
            if k in raw:
                prov[k] = raw[k]
    head["SNID"] = head["SNID"].astype(str)
    phot["SNID"] = phot["SNID"].astype(str)
    prov.pop("ELYNXVER", None)
    # Parquet metadata are strings: restore the types _fits_provenance expects
    if "RUN_ID" in prov:
        prov["RUN_ID"] = int(prov["RUN_ID"])
    if "APPENDED" in prov:
        prov["APPENDED"] = str(prov["APPENDED"]).strip().lower() in ("true", "1", "t")
    return {"head": head, "phot": phot, "grid": grid, "provenance": prov, "format": fmt}


DUMP_COLS = [
    "SNID",
    "SIM_TYPE_INDEX",
    "SIM_REDSHIFT_CMB",
    "REDSHIFT_HELIO",
    "RA",
    "DEC",
    "MWEBV",
    "SIM_PEAKMJD",
    "SIM_T0",
    "SIM_DLMU",
    "MJD_TRIGGER",
    "MJD_DETECT_FIRST",
    "MJD_DETECT_LAST",
    "NOBS",
]


class ModelWriter:
    """Stream simulated objects to chunk files, keeping only their HEAD rows in memory.

    Parameters
    ----------
    model_dir : Path
    prefix : str
        File name start (``<GENVERSION>_<class>``).
    fmt : {"both", "fits", "parquet"}, default "both"
    per_file : int, default 1000
        Objects per chunk.
    provenance : dict, optional
        Keys written into every file.
    phot_extra : list of str, default ()
        Optional PHOT columns this dataset stores.
    """

    def __init__(
        self,
        model_dir: Path,
        prefix: str,
        fmt: str = "both",
        per_file: int = 1000,
        provenance: dict | None = None,
        phot_extra: tuple | list = (),
    ):
        self.model_dir, self.prefix, self.fmt, self.per_file = (
            Path(model_dir),
            prefix,
            fmt,
            per_file,
        )
        self.provenance, self.phot_extra = provenance, tuple(phot_extra)
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.buffer: list[dict] = []
        self.heads: list[dict] = []
        self.files: list[str] = []
        self.n_written = 0

    def add(self, records: list[dict]) -> None:
        """Add simulated objects; full chunks are written right away.

        Parameters
        ----------
        records : list of dict
        """
        self.buffer.extend(records)
        while len(self.buffer) >= self.per_file:
            self._flush(self.buffer[: self.per_file])
            self.buffer = self.buffer[self.per_file :]

    def _flush(self, chunk):
        chunk = sorted(chunk, key=lambda r: r["head"]["SNID"])
        stem = f"{self.prefix}-{len(self.files) + 1:04d}"
        w = write_chunk(chunk, self.model_dir, stem, self.fmt, self.provenance, self.phot_extra)
        self.files.append(w.get("HEAD", f"{stem}_HEAD.parquet"))
        self.heads.extend(r["head"] for r in chunk)
        self.n_written += len(chunk)

    def close(self, readme: dict) -> None:
        """Write the last chunk and the DUMP, LIST and README files.

        Parameters
        ----------
        readme : dict
            Keys and values for the README.
        """
        if self.buffer:
            self._flush(self.buffer)
            self.buffer = []
        write_dump_list_readme(self.heads, self.files, self.model_dir, self.prefix, readme)


def write_dump(hdf: pd.DataFrame, model_dir: Path, prefix: str) -> None:
    """Write the SNANA-style DUMP truth table (one line per object).

    Parameters
    ----------
    hdf : pandas.DataFrame
        HEAD rows.
    model_dir : Path
    prefix : str
    """
    extra = [
        c
        for c in hdf.columns
        if c.startswith(("SIM_", "NOBS_", "NDET_", "TRIGGER_", "FOLLOWUP_")) and c not in DUMP_COLS
    ]
    cols = [c for c in DUMP_COLS if c in hdf.columns] + extra
    with open(Path(model_dir) / f"{prefix}.DUMP", "w") as fh:
        fh.write(f"# DUMP truth table for {prefix} (elynx {__version__})\n")
        fh.write("VARNAMES: " + " ".join(cols) + "\n")
        for row in hdf[cols].itertuples(index=False):
            fh.write("SN: " + " ".join(_fmt(v) for v in row) + "\n")


def annotate_readme(model_dir: Path, prefix: str, entry: dict, data_changed: bool = True) -> None:
    """Record an added survey in a model README (a comment line and the ``added_surveys`` list).

    A resumed run replaces its earlier entry (same label and run_id); the earlier git hash is
    kept when no chunk was rewritten.

    Parameters
    ----------
    model_dir : Path
    prefix : str
    entry : dict
        The survey label, run ID, date, git hash and settings.
    data_changed : bool, default True
        False if no chunk was rewritten.
    """
    path = Path(model_dir) / f"{prefix}.README"
    lines = path.read_text().splitlines() if path.exists() else []
    k = next((i for i, ln in enumerate(lines) if ln.startswith("{")), len(lines))
    comments, body = lines[:k], "\n".join(lines[k:])
    readme = json.loads(body) if body.strip() else {}
    entries = readme.get("added_surveys", [])
    same = [e for e in entries if (e["label"], e["run_id"]) == (entry["label"], entry["run_id"])]
    if same and not data_changed:
        entry = {**entry, "git": same[-1]["git"]}
    readme["added_surveys"] = [e for e in entries if e not in same] + [entry]
    comments = [
        c
        for c in comments
        if not (
            c.startswith(f"# ADDED SURVEY {entry['label']} ")
            and f"(run {entry['run_id']}, git " in c
        )
    ]
    comments.append(
        f"# ADDED SURVEY {entry['label']} {entry['date']} (run {entry['run_id']}, git "
        f"{entry['git']}): "
        f"{entry['n_objects']} objects, {entry['n_obs']} new observations"
    )
    path.write_text("\n".join(comments) + "\n" + json.dumps(readme, indent=2, default=str) + "\n")


def write_dump_list_readme(
    heads: list[dict], files: list[str], model_dir: Path, prefix: str, readme: dict
) -> None:
    """Write a model's DUMP, LIST and README files.

    Parameters
    ----------
    heads : list of dict
        HEAD rows of every object.
    files : list of str
        Chunk files written.
    model_dir : Path
    prefix : str
    readme : dict
        Keys and values for the README.
    """
    hdf = pd.DataFrame(heads) if heads else pd.DataFrame(columns=DUMP_COLS)
    write_dump(hdf, model_dir, prefix)
    (model_dir / f"{prefix}.LIST").write_text("\n".join(files) + "\n")
    with open(model_dir / f"{prefix}.README", "w") as fh:
        fh.write(
            f"# {prefix}\n"
            f"# generated {datetime.datetime.now().isoformat(timespec='seconds')} "
            f"by elynx {__version__}\n"
        )
        app = readme.get("APPEND")
        if app:
            fh.write(
                f"# APPENDED {app['append_date']} (run {app['run_id']}, git {app['git']}) "
                f"to the dataset created "
                f"{app['dataset_created']}\n"
            )
        fh.write(json.dumps(readme, indent=2, default=str) + "\n")


def write_model_dir(
    records: list[dict], model_dir: Path, prefix: str, fmt: str, per_file: int, readme: dict
) -> list[str]:
    """Write all chunks of one model plus its DUMP, LIST and README files, in one go.

    Parameters
    ----------
    records : list of dict
    model_dir : Path
    prefix : str
    fmt : {"both", "fits", "parquet"}
    per_file : int
        Objects per chunk.
    readme : dict

    Returns
    -------
    list of str
        Chunk files written.
    """
    w = ModelWriter(model_dir, prefix, fmt, per_file)
    w.add(records)
    w.close(readme)
    return w.files


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    return str(v).replace(" ", "_")


# Column reference (single source shared with the docs)
FORMAT_TEXT = (Path(__file__).parent / "output_format.txt").read_text()


def write_top_level(dataset_dir: Path, genversion: str, summary: list[dict], cfg: dict) -> None:
    """Write the dataset-level files.

    ``A_MODEL_SUMMARY.json`` / ``.TXT`` (merged with models written by earlier runs),
    ``A_FORMAT.TXT`` and ``classid_gentype_map.csv``.

    Parameters
    ----------
    dataset_dir : Path
    genversion : str
    summary : list of dict
        From :func:`elynx.pipeline.generate`.
    cfg : dict
        Run configuration.
    """
    d = Path(dataset_dir)
    d.mkdir(parents=True, exist_ok=True)
    # merge with models written by earlier runs into the same GENVERSION
    jfile = d / "A_MODEL_SUMMARY.json"
    merged = {s["model"]: s for s in (json.loads(jfile.read_text()) if jfile.exists() else [])}
    merged.update({s["model"]: s for s in summary})
    summary = sorted(merged.values(), key=lambda s: s["gentype"])
    jfile.write_text(json.dumps(summary, indent=1, default=float))
    (d / "A_FORMAT.TXT").write_text(FORMAT_TEXT)
    lines = [
        f"# elynx {__version__}  GENVERSION {genversion}",
        f"# surveys: {cfg.get('surveys')}   seed: {cfg.get('seed')}",
        "# RUN_ID/RUN_DATE: run that wrote the model (see A_HISTORY.TXT); APPENDED = 1 if "
        "added to the dataset later",
        f"# {'MODEL':<28}{'GENTYPE':>8}{'CLASSID':>8}{'NLC_GEN':>10}{'NLC_WRITE':>10}"
        f"{'EFF':>9}{'ZMIN':>7}{'ZMAX':>7}"
        f"{'MINUTES':>9}{'RUN_ID':>7}  {'RUN_DATE':<20}{'APPENDED':>8}",
    ]
    for s in summary:
        eff = s["n_write"] / max(s["n_gen"], 1)
        lines.append(
            f"  {s['model']:<28}{s['gentype']:>8}{s['classid']:>8}"
            f"{s['n_gen']:>10}{s['n_write']:>10}{eff:>9.4f}"
            f"{s['zmin']:>7.3f}{s['zmax']:>7.3f}{s['seconds'] / 60:>9.1f}{s.get('run_id', 1):>7}  "
            f"{str(s.get('run_date', '-')):<20}{int(bool(s.get('appended', False))):>8}"
        )
    lines.append(
        f"  {'TOTAL':<44}{sum(s['n_gen'] for s in summary):>10}"
        f"{sum(s['n_write'] for s in summary):>10}"
    )
    (d / "A_MODEL_SUMMARY.TXT").write_text("\n".join(lines) + "\n")
    pd.DataFrame(
        [{"model": s["model"], "gentype": s["gentype"], "classid": s["classid"]} for s in summary]
    ).to_csv(d / "classid_gentype_map.csv", index=False)
