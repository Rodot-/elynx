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
        fits.Column("SNID", format=f"{max(len(x) for x in grid['SNID'])}A", array=grid["SNID"].astype(str).to_numpy().astype("S")),
        fits.Column("SURVEY", format="8A", array=grid["SURVEY"].astype(str).to_numpy().astype("S")),
        fits.Column("BAND", format="8A", array=grid["BAND"].astype(str).to_numpy().astype("S")),
        fits.Column("MJD_START", format="D", array=grid["MJD_START"].to_numpy()),
        fits.Column("MJD_STEP", format="E", array=grid["MJD_STEP"].to_numpy()),
        fits.Column("NGRID", format="J", array=grid["NGRID"].to_numpy()),
        fits.Column("SIM_FLUXCAL_TRUE", format="PE()", array=np.array(list(grid["SIM_FLUXCAL_TRUE"]), dtype=object)),
    ]
    return fits.BinTableHDU.from_columns(cols, name="TRUEGRID")


def expand_grid(grid: pd.DataFrame) -> pd.DataFrame:
    """Convert the compact TRUEGRID table to long format (one row per grid time)."""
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
    header["APPENDED"] = (bool(prov.get("APPENDED", False)), "T = appended to an existing dataset later")
    if prov.get("APPENDED"):
        header["APPNDATE"] = (str(prov.get("APPEND_DATE", "")), "date the data were appended")
        header["HIERARCH APPEND_DATE"] = str(prov.get("APPEND_DATE", ""))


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
    """Provenance key/values of an elynx FITS or Parquet file."""
    path = Path(path)
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        md = pq.read_schema(path).metadata or {}
        return {k.decode(): v.decode() for k, v in md.items() if k != b"pandas"}
    with fits.open(path) as hdul:
        h = hdul[1].header
        return {k: h[k] for k in ("ELYNXVER", "RUN_ID", "RUN_DATE", "ELYNXGIT", "DSCREATE", "APPENDED", "APPNDATE") if k in h}


def write_chunk(records: list[dict], out_dir: Path, stem: str, fmt: str = "both", provenance: dict | None = None) -> dict:
    """Write one HEAD/PHOT/TRUEGRID chunk.  Returns file names written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    head = head_dataframe(records)
    if provenance:
        head["SIM_RUN_ID"] = int(provenance.get("RUN_ID", 1))
    phot_rows, grid_rows = [], []
    ptr_min, ptr_max = [], []
    row = 1  # SNANA pointers are 1-indexed
    for r in records:
        p = r["phot"].reindex(columns=PHOT_COLS)
        n = len(p)
        ptr_min.append(row)
        ptr_max.append(row + n - 1)
        phot_rows.append(p.assign(SNID=r["head"]["SNID"]))
        sep = {c: (-777.0 if c == "MJD" else (0 if c == "PHOTFLAG" else np.nan)) for c in PHOT_COLS}
        sep.update({"BAND": "-", "SURVEY": "-", "SNID": r["head"]["SNID"]})
        phot_rows.append(pd.DataFrame([sep]))
        row += n + 1
        if r.get("grid") is not None:
            grid_rows.append(r["grid"].assign(SNID=str(r["head"]["SNID"])))
    head.insert(3, "PTROBS_MIN", ptr_min)
    head.insert(4, "PTROBS_MAX", ptr_max)
    phot = pd.concat(phot_rows, ignore_index=True)
    phot["PHOTFLAG"] = phot["PHOTFLAG"].fillna(0).astype(np.int32)
    phot["SNID"] = phot["SNID"].astype(str)
    grid = pd.concat(grid_rows, ignore_index=True) if grid_rows else None
    if grid is not None:
        grid = grid[GRID_COLS]

    written = {}
    if fmt in ("fits", "both"):
        for kind, df in (("HEAD", head), ("PHOT", phot.drop(columns=["SNID"])), ("TRUEGRID", grid)):
            if df is None:
                continue
            path = out_dir / f"{stem}_{kind}.FITS.gz"
            hdu = _grid_hdu(df) if kind == "TRUEGRID" else fits.BinTableHDU(_to_table(df), name=kind)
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
    return written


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
    """Streams accepted records to chunk files (``per_file`` objects each) and keeps only HEAD rows."""

    def __init__(self, model_dir: Path, prefix: str, fmt: str = "both", per_file: int = 1000, provenance: dict | None = None):
        self.model_dir, self.prefix, self.fmt, self.per_file = Path(model_dir), prefix, fmt, per_file
        self.provenance = provenance
        self.model_dir.mkdir(parents=True, exist_ok=True)
        self.buffer, self.heads, self.files = [], [], []
        self.n_written = 0

    def add(self, records):
        self.buffer.extend(records)
        while len(self.buffer) >= self.per_file:
            self._flush(self.buffer[: self.per_file])
            self.buffer = self.buffer[self.per_file :]

    def _flush(self, chunk):
        chunk = sorted(chunk, key=lambda r: r["head"]["SNID"])
        stem = f"{self.prefix}-{len(self.files) + 1:04d}"
        w = write_chunk(chunk, self.model_dir, stem, self.fmt, self.provenance)
        self.files.append(w.get("HEAD", f"{stem}_HEAD.parquet"))
        self.heads.extend(r["head"] for r in chunk)
        self.n_written += len(chunk)

    def close(self, readme: dict):
        if self.buffer:
            self._flush(self.buffer)
            self.buffer = []
        write_dump_list_readme(self.heads, self.files, self.model_dir, self.prefix, readme)


def write_dump_list_readme(heads, files, model_dir: Path, prefix: str, readme: dict):
    hdf = pd.DataFrame(heads) if heads else pd.DataFrame(columns=DUMP_COLS)
    extra = [c for c in hdf.columns if c.startswith(("SIM_", "NOBS_", "NDET_", "TRIGGER_")) and c not in DUMP_COLS]
    cols = [c for c in DUMP_COLS if c in hdf.columns] + extra
    with open(model_dir / f"{prefix}.DUMP", "w") as fh:
        fh.write(f"# DUMP truth table for {prefix} (elynx {__version__})\n")
        fh.write("VARNAMES: " + " ".join(cols) + "\n")
        for row in hdf[cols].itertuples(index=False):
            fh.write("SN: " + " ".join(_fmt(v) for v in row) + "\n")
    (model_dir / f"{prefix}.LIST").write_text("\n".join(files) + "\n")
    with open(model_dir / f"{prefix}.README", "w") as fh:
        fh.write(f"# {prefix}\n# generated {datetime.datetime.now().isoformat(timespec='seconds')} by elynx {__version__}\n")
        app = readme.get("APPEND")
        if app:
            fh.write(f"# APPENDED {app['append_date']} (run {app['run_id']}, git {app['git']}) to the dataset created "
                     f"{app['dataset_created']}\n")
        fh.write(json.dumps(readme, indent=2, default=str) + "\n")


def write_model_dir(records, model_dir: Path, prefix: str, fmt: str, per_file: int, readme: dict) -> list[str]:
    """Write all chunks for one model plus the DUMP/LIST/README files (non-streaming helper)."""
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
        "# RUN_ID/RUN_DATE: run that wrote the model (see A_HISTORY.TXT); APPENDED = 1 if added to the dataset later",
        f"# {'MODEL':<28}{'GENTYPE':>8}{'CLASSID':>8}{'NLC_GEN':>10}{'NLC_WRITE':>10}{'EFF':>9}{'ZMIN':>7}{'ZMAX':>7}"
        f"{'MINUTES':>9}{'RUN_ID':>7}  {'RUN_DATE':<20}{'APPENDED':>8}",
    ]
    for s in summary:
        eff = s["n_write"] / max(s["n_gen"], 1)
        lines.append(
            f"  {s['model']:<28}{s['gentype']:>8}{s['classid']:>8}{s['n_gen']:>10}{s['n_write']:>10}{eff:>9.4f}"
            f"{s['zmin']:>7.3f}{s['zmax']:>7.3f}{s['seconds'] / 60:>9.1f}{s.get('run_id', 1):>7}  "
            f"{str(s.get('run_date', '-')):<20}{int(bool(s.get('appended', False))):>8}"
        )
    lines.append(f"  {'TOTAL':<44}{sum(s['n_gen'] for s in summary):>10}{sum(s['n_write'] for s in summary):>10}")
    (d / "A_MODEL_SUMMARY.TXT").write_text("\n".join(lines) + "\n")
    pd.DataFrame(
        [{"model": s["model"], "gentype": s["gentype"], "classid": s["classid"]} for s in summary]
    ).to_csv(d / "classid_gentype_map.csv", index=False)
