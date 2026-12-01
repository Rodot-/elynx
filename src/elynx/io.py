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


def head_dataframe(records: list[dict]) -> pd.DataFrame:
    head = pd.DataFrame([r["head"] for r in records])
    head["SNID"] = head["SNID"].astype(str)
    return head


def write_chunk(records: list[dict], out_dir: Path, stem: str, fmt: str = "both") -> dict:
    """Write one HEAD/PHOT/TRUEGRID chunk.  Returns file names written."""
    out_dir.mkdir(parents=True, exist_ok=True)
    head = head_dataframe(records)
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
            grid_rows.append(r["grid"].assign(SNID=r["head"]["SNID"]))
    head.insert(3, "PTROBS_MIN", ptr_min)
    head.insert(4, "PTROBS_MAX", ptr_max)
    phot = pd.concat(phot_rows, ignore_index=True)
    phot["PHOTFLAG"] = phot["PHOTFLAG"].fillna(0).astype(np.int32)
    phot["SNID"] = phot["SNID"].astype(str)
    grid = pd.concat(grid_rows, ignore_index=True) if grid_rows else None
    if grid is not None:
        grid["SNID"] = grid["SNID"].astype(str)
        grid = grid[["SNID", "SURVEY", "BAND", "MJD", "SIM_FLUXCAL_TRUE"]]

    written = {}
    if fmt in ("fits", "both"):
        for kind, df in (("HEAD", head), ("PHOT", phot.drop(columns=["SNID"])), ("TRUEGRID", grid)):
            if df is None:
                continue
            path = out_dir / f"{stem}_{kind}.FITS.gz"
            hdu = fits.BinTableHDU(_to_table(df), name=kind)
            hdu.header["ELYNXVER"] = __version__
            fits.HDUList([fits.PrimaryHDU(), hdu]).writeto(path, overwrite=True)
            written[kind] = path.name
    if fmt in ("parquet", "both"):
        pdir = out_dir / "parquet"
        pdir.mkdir(exist_ok=True)
        head.to_parquet(pdir / f"{stem}_HEAD.parquet", index=False)
        phot[phot["MJD"] > -700].to_parquet(pdir / f"{stem}_PHOT.parquet", index=False)
        if grid is not None:
            grid.to_parquet(pdir / f"{stem}_TRUEGRID.parquet", index=False)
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


def write_model_dir(records, model_dir: Path, prefix: str, fmt: str, per_file: int, readme: dict) -> list[str]:
    """Write all chunks for one model plus the DUMP/LIST/README files."""
    model_dir.mkdir(parents=True, exist_ok=True)
    heads = []
    for k in range(0, max(len(records), 1), per_file):
        chunk = records[k : k + per_file]
        if not chunk:
            break
        stem = f"{prefix}-{k // per_file + 1:04d}"
        w = write_chunk(chunk, model_dir, stem, fmt)
        heads.append(w.get("HEAD", f"{stem}_HEAD.parquet"))
    hdf = head_dataframe(records) if records else pd.DataFrame(columns=DUMP_COLS)
    extra = [c for c in hdf.columns if c.startswith(("SIM_", "NOBS_", "NDET_", "TRIGGER_")) and c not in DUMP_COLS]
    cols = [c for c in DUMP_COLS if c in hdf.columns] + extra
    with open(model_dir / f"{prefix}.DUMP", "w") as fh:
        fh.write(f"# DUMP truth table for {prefix} (elynx {__version__})\n")
        fh.write("VARNAMES: " + " ".join(cols) + "\n")
        for _, r in hdf[cols].iterrows():
            fh.write("SN: " + " ".join(_fmt(v) for v in r.to_numpy()) + "\n")
    (model_dir / f"{prefix}.LIST").write_text("\n".join(heads) + "\n")
    with open(model_dir / f"{prefix}.README", "w") as fh:
        fh.write(f"# {prefix}\n# generated {datetime.datetime.now().isoformat(timespec='seconds')} by elynx {__version__}\n")
        fh.write(json.dumps(readme, indent=2, default=str) + "\n")
    return heads


def _fmt(v):
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}"
    return str(v).replace(" ", "_")


# Column reference (single source shared with the docs)
FORMAT_TEXT = (Path(__file__).parent / "output_format.txt").read_text()


def write_top_level(out_root: Path, genversion: str, summary: list[dict], cfg: dict) -> None:
    d = out_root / genversion
    d.mkdir(parents=True, exist_ok=True)
    (d / "A_FORMAT.TXT").write_text(FORMAT_TEXT)
    lines = [
        f"# elynx {__version__}  GENVERSION {genversion}",
        f"# surveys: {cfg.get('surveys')}   seed: {cfg.get('seed')}",
        f"# {'MODEL':<28}{'GENTYPE':>8}{'CLASSID':>8}{'NLC_GEN':>10}{'NLC_WRITE':>10}{'EFF':>9}{'ZMIN':>7}{'ZMAX':>7}{'MINUTES':>9}",
    ]
    for s in summary:
        eff = s["n_write"] / max(s["n_gen"], 1)
        lines.append(
            f"  {s['model']:<28}{s['gentype']:>8}{s['classid']:>8}{s['n_gen']:>10}{s['n_write']:>10}{eff:>9.4f}"
            f"{s['zmin']:>7.3f}{s['zmax']:>7.3f}{s['seconds'] / 60:>9.1f}"
        )
    lines.append(f"  {'TOTAL':<44}{sum(s['n_gen'] for s in summary):>10}{sum(s['n_write'] for s in summary):>10}")
    (d / "A_MODEL_SUMMARY.TXT").write_text("\n".join(lines) + "\n")
    pd.DataFrame(
        [{"model": s["model"], "gentype": s["gentype"], "classid": s["classid"]} for s in summary]
    ).to_csv(d / "classid_gentype_map.csv", index=False)
